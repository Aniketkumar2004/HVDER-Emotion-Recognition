"""
HVDER — Hierarchical VAE-Diffusion for Emotion Reconstruction
Full model implementation exactly following the paper:

  Section III-B : Per-modality VAE latent modeling
  Section III-B2: Discrete-time conditional diffusion in latent space
  Section III-C : Multiscale (coarse + fine) diffusion completion
  Section III-D : DDPM ancestral sampler
  Section III-E : Shared denoiser + cross-modal latent alignment
  Section III-F : Multimodal fusion (self-attn + cross-modal attn)
  Section III-G : Multi-objective loss
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── feature dimensions (paper Section IV-A) ───────────────────
TEXT_DIM   = 300
VISUAL_DIM = 35
AUDIO_DIM  = 74
MODALITY_DIMS = [TEXT_DIM, VISUAL_DIM, AUDIO_DIM]   # idx: 0=text, 1=visual, 2=audio


# ══════════════════════════════════════════════════════════════
# 1.  Per-modality VAE  (Section III-B)
# ══════════════════════════════════════════════════════════════
class ModalityVAE(nn.Module):
    """
    Independent VAE for one modality.
    Encoder: x_k → (μ_k, σ_k) in R^d
    Decoder: z_k → x̂_k
    KL regularization enforces q(z|x) ≈ N(0,I).
    """

    def __init__(self, input_dim: int, latent_dim: int = 64):
        super().__init__()
        hidden = max(128, input_dim)

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.fc_mu  = nn.Linear(hidden, latent_dim)
        self.fc_logvar = nn.Linear(hidden, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, input_dim),
        )

    def encode(self, x):
        """Returns (mu, logvar)."""
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        """Reparameterization trick: z = μ + σ·ε, ε~N(0,I)."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + std * eps
        return mu   # deterministic at inference

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return z, x_hat, mu, logvar

    @staticmethod
    def kl_loss(mu, logvar):
        """KL(q(z|x) || N(0,I)) — equation (21) in paper."""
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


# ══════════════════════════════════════════════════════════════
# 2.  Noise schedule  (Section III-B2, eq. 3)
# ══════════════════════════════════════════════════════════════
def linear_beta_schedule(T: int, beta_min=1e-4, beta_max=2e-2):
    """β_t = β_min + (t-1)/(T-1)·(β_max − β_min)  for t=1..T."""
    return torch.linspace(beta_min, beta_max, T)    # shape (T,)


# ══════════════════════════════════════════════════════════════
# 3.  Shared Denoising Network  (Section III-E)
# ══════════════════════════════════════════════════════════════
class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal diffusion timestep embedding."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, t):
        """t: (B,) integer timestep → (B, dim)."""
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args  = t[:, None].float() * freqs[None]
        emb   = torch.cat([args.sin(), args.cos()], dim=-1)  # (B, dim)
        return self.proj(emb)


class SharedDenoiser(nn.Module):
    """
    Shared denoising backbone for all modalities and both stages.
    Modality identity and stage identity injected via learned embeddings (Section III-E-1).
    Input : (noisy_latent, timestep, condition, modality_id, stage_id)
    Output: predicted noise ε̂
    """

    def __init__(self, latent_dim: int = 64, cond_dim: int = 64,
                 n_modalities: int = 3, n_stages: int = 2, hidden: int = 256):
        super().__init__()
        self.time_emb     = SinusoidalTimeEmbedding(hidden)
        self.modality_emb = nn.Embedding(n_modalities, hidden)   # e_m
        self.stage_emb    = nn.Embedding(n_stages, hidden)       # e_s

        # Project condition to hidden dim
        self.cond_proj = nn.Linear(cond_dim, hidden)

        # Core MLP with adaptive layer-norm-style conditioning
        self.net = nn.Sequential(
            nn.Linear(latent_dim + hidden * 4, hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.GELU(),
            nn.Linear(hidden * 2, hidden * 2),
            nn.GELU(),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
        )
        self.out = nn.Linear(hidden, latent_dim)

    def forward(self, z_t, t, cond, modality_id, stage_id):
        """
        z_t       : (B, latent_dim) — noisy latent at timestep t
        t         : (B,) — integer timestep
        cond      : (B, cond_dim) — observed-modality condition embedding
        modality_id: (B,) or int — which modality is being denoised
        stage_id   : (B,) or int — 0=coarse, 1=fine
        """
        B = z_t.shape[0]
        device = z_t.device

        t_emb = self.time_emb(t)                                     # (B, H)
        m_emb = self.modality_emb(torch.full((B,), modality_id, device=device, dtype=torch.long))
        s_emb = self.stage_emb(torch.full((B,), stage_id, device=device, dtype=torch.long))
        c_emb = self.cond_proj(cond)                                  # (B, H)

        inp = torch.cat([z_t, t_emb, m_emb, s_emb, c_emb], dim=-1)
        h   = self.net(inp)
        return self.out(h)


# ══════════════════════════════════════════════════════════════
# 4.  Condition Encoder — CondEnc(z_obs)  (Section III-B2, eq. 5)
# ══════════════════════════════════════════════════════════════
class ConditionEncoder(nn.Module):
    """
    Self-attention over available modality latents → single condition vector.
    Permutation-invariant (order of available modalities doesn't matter).
    """

    def __init__(self, latent_dim: int = 64, out_dim: int = 64, n_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(latent_dim, n_heads, batch_first=True)
        self.pool_proj = nn.Linear(latent_dim, out_dim)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, latents_stack, mask_k):
        """
        latents_stack : (B, 3, latent_dim) — all modality latents (zeros for missing)
        mask_k        : (B, 3) — 1=available, 0=missing
        Returns       : (B, out_dim)
        """
        # Key-padding mask for attention: True = ignore
        key_pad = (mask_k == 0)  # (B, 3)
        # Avoid all-masked batches (shouldn't happen but safety net)
        key_pad[mask_k.sum(1) == 0] = False

        out, _ = self.attn(latents_stack, latents_stack, latents_stack,
                           key_padding_mask=key_pad)
        out = self.norm(out)

        # Weighted mean-pool over available positions
        w = mask_k.unsqueeze(-1).float()          # (B, 3, 1)
        pooled = (out * w).sum(1) / w.sum(1).clamp(min=1)  # (B, latent_dim)
        return self.pool_proj(pooled)             # (B, out_dim)


# ══════════════════════════════════════════════════════════════
# 5.  Diffusion Completion Stage  (Section III-C)
# ══════════════════════════════════════════════════════════════
class DiffusionStage(nn.Module):
    """
    One diffusion stage (coarse or fine).
    Manages the noise schedule, training loss, and DDPM sampling.
    Paper: equations 2-13.
    """

    def __init__(self, T: int = 100, latent_dim: int = 64):
        super().__init__()
        self.T          = T
        self.latent_dim = latent_dim

        # Register noise schedule buffers (non-trainable)
        betas   = linear_beta_schedule(T)
        alphas  = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, 0)

        self.register_buffer("betas",     betas)
        self.register_buffer("alphas",    alphas)
        self.register_buffer("alpha_bar", alpha_bar)

    def q_sample(self, z0, t):
        """
        Forward diffusion — eq. 4:  z_t = √ᾱ_t·z₀ + √(1−ᾱ_t)·ε
        t: (B,) integer indices [0, T-1]
        Returns (z_t, eps)
        """
        ab = self.alpha_bar[t].view(-1, 1)           # (B, 1)
        eps = torch.randn_like(z0)
        z_t = ab.sqrt() * z0 + (1 - ab).sqrt() * eps
        return z_t, eps

    def training_loss(self, denoiser, z0, cond, modality_id, stage_id, coarse_z=None):
        """
        Eq. 10 (coarse) or 12 (fine): MSE loss between predicted and actual noise.
        coarse_z: (B, d_c) — only needed for fine stage conditioning
        """
        B      = z0.shape[0]
        device = z0.device
        t      = torch.randint(0, self.T, (B,), device=device)

        z_t, eps = self.q_sample(z0, t)

        # For fine stage: concatenate coarse latent into condition
        if coarse_z is not None:
            # Expand cond to include coarse info
            fine_cond = cond + self._project_coarse(coarse_z, cond)
        else:
            fine_cond = cond

        eps_pred = denoiser(z_t, t, fine_cond, modality_id, stage_id)
        return F.mse_loss(eps_pred, eps)

    def _project_coarse(self, coarse_z, cond):
        """Simple additive projection of coarse latent into condition space."""
        # coarse_z: (B, d_c), cond: (B, cond_dim)
        # Pad or truncate coarse_z to match cond_dim
        if coarse_z.shape[1] < cond.shape[1]:
            pad = torch.zeros(coarse_z.shape[0], cond.shape[1] - coarse_z.shape[1], device=coarse_z.device)
            return torch.cat([coarse_z, pad], dim=1)
        return coarse_z[:, :cond.shape[1]]

    @torch.no_grad()
    def ddpm_sample(self, denoiser, cond, latent_dim, modality_id, stage_id,
                    coarse_z=None, device="cpu"):
        """
        Ancestral DDPM sampling — eq. 13.
        z_{t-1} = 1/√α_t · [z_t − (1−α_t)/√(1−ᾱ_t) · ε_θ] + σ_t·η
        """
        B = cond.shape[0]
        z = torch.randn(B, latent_dim, device=device)

        if coarse_z is not None:
            fine_cond = cond + self._project_coarse(coarse_z, cond)
        else:
            fine_cond = cond

        for step in reversed(range(self.T)):
            t_vec  = torch.full((B,), step, device=device, dtype=torch.long)
            eps_   = denoiser(z, t_vec, fine_cond, modality_id, stage_id)

            alpha   = self.alphas[step]
            alpha_b = self.alpha_bar[step]
            beta    = self.betas[step]

            # Deterministic part
            z = (1.0 / alpha.sqrt()) * (z - (1 - alpha) / (1 - alpha_b).sqrt() * eps_)

            # Stochastic part (skip at t=0)
            if step > 0:
                sigma = beta.sqrt()
                z = z + sigma * torch.randn_like(z)

        return z


# ══════════════════════════════════════════════════════════════
# 6.  Cross-modal Attention Fusion  (Section III-F)
# ══════════════════════════════════════════════════════════════
class CrossModalFusion(nn.Module):
    """
    Self-attention within each modality then cross-modal attention,
    followed by feed-forward fusion. Eq. 18.
    """

    def __init__(self, input_dim: int, n_heads: int = 4):
        super().__init__()
        # Unify all modalities to same dim first
        self.proj_text   = nn.Linear(TEXT_DIM,   input_dim)
        self.proj_visual = nn.Linear(VISUAL_DIM, input_dim)
        self.proj_audio  = nn.Linear(AUDIO_DIM,  input_dim)

        # Self-attention per modality
        self.self_attn_t = nn.MultiheadAttention(input_dim, n_heads, batch_first=True)
        self.self_attn_v = nn.MultiheadAttention(input_dim, n_heads, batch_first=True)
        self.self_attn_a = nn.MultiheadAttention(input_dim, n_heads, batch_first=True)

        # Cross-modal attention (each modality queries others)
        self.cross_tv = nn.MultiheadAttention(input_dim, n_heads, batch_first=True)
        self.cross_ta = nn.MultiheadAttention(input_dim, n_heads, batch_first=True)
        self.cross_vt = nn.MultiheadAttention(input_dim, n_heads, batch_first=True)

        # Feed-forward fusion
        self.ffn = nn.Sequential(
            nn.Linear(input_dim * 3, input_dim * 2),
            nn.GELU(),
            nn.Linear(input_dim * 2, input_dim),
        )
        self.norm = nn.LayerNorm(input_dim)

    def forward(self, text, visual, audio):
        """
        text, visual, audio: (B, D) — decoded features
        Returns: (B, input_dim) fused representation F_fusion
        """
        t = self.proj_text(text).unsqueeze(1)     # (B, 1, D)
        v = self.proj_visual(visual).unsqueeze(1)
        a = self.proj_audio(audio).unsqueeze(1)

        # Self-attention (intra-modal)
        t, _ = self.self_attn_t(t, t, t)
        v, _ = self.self_attn_v(v, v, v)
        a, _ = self.self_attn_a(a, a, a)

        # Cross-modal attention
        t_fused, _ = self.cross_tv(t, v, v)
        t_fused2, _ = self.cross_ta(t, a, a)
        v_fused, _  = self.cross_vt(v, t, t)

        # Aggregate and feed-forward
        combined = torch.cat([t_fused.squeeze(1),
                              t_fused2.squeeze(1),
                              v_fused.squeeze(1)], dim=-1)   # (B, D*3)
        fused = self.ffn(combined)
        return self.norm(fused)   # (B, D)


# ══════════════════════════════════════════════════════════════
# 7.  Full HVDER Model
# ══════════════════════════════════════════════════════════════
class HVDER(nn.Module):
    """
    Hierarchical VAE-Diffusion for Emotion Reconstruction.

    Architecture (Section III-A):
      1. Per-modality VAE encoders → latent space z_k ∈ R^d
      2. CondEnc over observed latents → c_obs
      3. Coarse diffusion stage → z^c_m  (global emotion semantics)
      4. Fine diffusion stage   → z^f_m  (local discriminative details)
      5. VAE decoders → x̃_k
      6. Cross-modal attention fusion → F_fusion
      7. Binary classifier → ŷ
    """

    def __init__(
        self,
        latent_dim: int = 64,   # d — paper sets this to 64
        dc: int = 32,           # coarse latent split size
        T: int = 100,           # diffusion steps per stage
        fusion_dim: int = 128,  # internal fusion dimension
        n_heads: int = 4,
        lambda_kl: float = 0.5,
        alpha_diff: float = 0.1,
        beta_cls: float = 0.1,
        gamma_align: float = 0.1,
    ):
        super().__init__()
        assert dc < latent_dim, "dc (coarse dim) must be < latent_dim"
        self.latent_dim  = latent_dim
        self.dc          = dc          # coarse partition size
        self.df          = latent_dim - dc  # fine partition size
        self.T           = T

        # Loss weights (Section III-G)
        self.lambda_kl   = lambda_kl
        self.alpha_diff  = alpha_diff
        self.beta_cls    = beta_cls
        self.gamma_align = gamma_align

        # ── Per-modality VAEs (Section III-B) ──────────────────
        self.vae_text   = ModalityVAE(TEXT_DIM,   latent_dim)
        self.vae_visual = ModalityVAE(VISUAL_DIM, latent_dim)
        self.vae_audio  = ModalityVAE(AUDIO_DIM,  latent_dim)
        self.vaes = [self.vae_text, self.vae_visual, self.vae_audio]  # convenience list

        # ── Condition encoder — CondEnc  (Section III-E-2) ─────
        self.cond_enc = ConditionEncoder(latent_dim, latent_dim, n_heads)

        # ── Shared denoiser (Section III-E-1) ──────────────────
        self.denoiser = SharedDenoiser(latent_dim=latent_dim, cond_dim=latent_dim,
                                       n_modalities=3, n_stages=2, hidden=256)

        # Separate denoisers for coarse (uses full latent_dim) and fine (uses df)
        self.coarse_denoiser = SharedDenoiser(latent_dim=dc, cond_dim=latent_dim,
                                              n_modalities=3, n_stages=2, hidden=256)
        self.fine_denoiser   = SharedDenoiser(latent_dim=self.df, cond_dim=latent_dim,
                                              n_modalities=3, n_stages=2, hidden=256)

        # ── Diffusion stages (Section III-C) ───────────────────
        self.coarse_stage = DiffusionStage(T=T, latent_dim=dc)
        self.fine_stage   = DiffusionStage(T=T, latent_dim=self.df)

        # ── Lightweight latent calibration (Section III-E-3) ───
        self.calibration = nn.ModuleList([
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.LayerNorm(latent_dim))
            for _ in range(3)
        ])

        # ── Projection head for alignment loss (Section III-E-4) ──
        proj_dim = latent_dim // 2
        self.proj_head = nn.Sequential(
            nn.Linear(latent_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )

        # ── Cross-modal fusion (Section III-F) ─────────────────
        self.fusion = CrossModalFusion(fusion_dim, n_heads)

        # ── Binary classifier ───────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    # ──────────────────────────────────────────────────────────
    # Helper: encode all modalities
    # ──────────────────────────────────────────────────────────
    def _encode_all(self, batch):
        """Returns list of (z, x_hat, mu, logvar) for [text, visual, audio]."""
        x_list = [batch["text"], batch["visual"], batch["audio"]]
        results = []
        for i, (vae, x) in enumerate(zip(self.vaes, x_list)):
            z, x_hat, mu, logvar = vae(x)
            results.append((z, x_hat, mu, logvar))
        return results   # list of 3 tuples

    # ──────────────────────────────────────────────────────────
    # Forward pass (training)
    # ──────────────────────────────────────────────────────────
    def forward(self, batch):
        """
        batch keys: text (B,300), visual (B,35), audio (B,74),
                    mask (B,3) [1=available], label (B,)
        Returns: dict of losses and predictions
        """
        mask  = batch["mask"]    # (B, 3)
        label = batch["label"]   # (B,)
        device = mask.device
        B = mask.shape[0]

        # ── Step 1: Encode all modalities ─────────────────────
        enc_results = self._encode_all(batch)
        z_list    = [r[0] for r in enc_results]   # [(B,d), (B,d), (B,d)]
        xhat_list = [r[1] for r in enc_results]
        mu_list   = [r[2] for r in enc_results]
        logvar_list = [r[3] for r in enc_results]

        # ── Step 2: VAE losses ─────────────────────────────────
        x_list = [batch["text"], batch["visual"], batch["audio"]]
        L_rec = sum(F.mse_loss(xhat_list[i], x_list[i]) for i in range(3))
        L_kl  = sum(ModalityVAE.kl_loss(mu_list[i], logvar_list[i]) for i in range(3))

        # ── Step 3: Build latent stack + condition embedding ───
        z_stack = torch.stack(z_list, dim=1)   # (B, 3, d)
        masked_stack = z_stack * mask.unsqueeze(-1)  # zero out missing
        c_obs = self.cond_enc(masked_stack, mask)    # (B, d)

        # ── Step 4: Diffusion completion losses ───────────────
        L_coarse = torch.tensor(0.0, device=device)
        L_fine   = torch.tensor(0.0, device=device)
        n_missing = 0

        z_completed = list(z_list)  # will fill in completed latents

        for mod_idx in range(3):
            missing = (mask[:, mod_idx] == 0)   # (B,)
            if missing.sum() == 0:
                continue
            n_missing += 1

            z0      = z_list[mod_idx]            # (B, d) ground truth
            z0_c    = z0[:, :self.dc]            # (B, dc) — coarse partition
            z0_f    = z0[:, self.dc:]            # (B, df) — fine partition

            # Only compute loss on missing samples
            zm_c = z0_c[missing]
            zm_f = z0_f[missing]
            c_m  = c_obs[missing]

            # Coarse stage loss (eq. 10)
            lc = self.coarse_stage.training_loss(
                self.coarse_denoiser, zm_c, c_m, mod_idx, stage_id=0)

            # Fine stage loss (eq. 12) — conditioned on coarse z
            coarse_gt = zm_c   # use ground truth coarse in training
            lf = self.fine_stage.training_loss(
                self.fine_denoiser, zm_f, c_m, mod_idx, stage_id=1, coarse_z=coarse_gt)

            L_coarse = L_coarse + lc
            L_fine   = L_fine + lf

        # ── Step 5: Cross-modal alignment loss (eq. 17) ───────
        u_list = [self.proj_head(self.calibration[i](z_list[i])) for i in range(3)]
        u_stack = torch.stack(u_list, dim=1)   # (B, 3, proj_dim)

        # Anchor: mean of observed modality projections
        w = mask.unsqueeze(-1)
        u_anchor = (u_stack * w).sum(1) / w.sum(1).clamp(min=1)   # (B, proj_dim)

        L_align = torch.tensor(0.0, device=device)
        for i in range(3):
            L_align = L_align + (u_list[i] - u_anchor).pow(2).mean()

        # ── Step 6: Decode → fuse → classify ──────────────────
        # At training time, use calibrated ground-truth latents (not sampled)
        z_cal = [self.calibration[i](z_list[i]) for i in range(3)]
        x_dec = [self.vaes[i].decode(z_cal[i]) for i in range(3)]

        F_fusion = self.fusion(x_dec[0], x_dec[1], x_dec[2])
        logit    = self.classifier(F_fusion).squeeze(-1)   # (B,)
        y_pred   = torch.sigmoid(logit)

        # BCE loss (eq. 22)
        L_cls = F.binary_cross_entropy(y_pred.clamp(1e-7, 1 - 1e-7), label)

        # ── Total loss (eq. 19) ────────────────────────────────
        L_diff = L_coarse + L_fine
        L_total = (L_rec + self.lambda_kl * L_kl
                   + self.alpha_diff * L_diff
                   + self.gamma_align * L_align
                   + self.beta_cls * L_cls)

        return {
            "loss":       L_total,
            "L_rec":      L_rec.item(),
            "L_kl":       L_kl.item(),
            "L_coarse":   L_coarse.item(),
            "L_fine":     L_fine.item(),
            "L_align":    L_align.item(),
            "L_cls":      L_cls.item(),
            "y_pred":     y_pred.detach(),
            "label":      label,
        }

    # ──────────────────────────────────────────────────────────
    # Inference with missing-modality completion
    # ──────────────────────────────────────────────────────────
    @torch.no_grad()
    def predict(self, batch, device="cpu"):
        """
        Full inference pipeline with diffusion completion for missing modalities.
        """
        self.eval()
        mask = batch["mask"].to(device)   # (B, 3)
        B    = mask.shape[0]

        # Encode available modalities; use zeros for missing
        x_list = [batch["text"].to(device), batch["visual"].to(device), batch["audio"].to(device)]
        z_list = []
        for i, (vae, x) in enumerate(zip(self.vaes, x_list)):
            mu, logvar = vae.encode(x)
            z = mu   # use mean at inference (deterministic)
            z_list.append(z)

        # Build condition from observed modalities only
        z_stack_obs = torch.stack(z_list, dim=1) * mask.unsqueeze(-1)   # (B,3,d)
        c_obs = self.cond_enc(z_stack_obs, mask)   # (B, d)

        # Complete missing modalities with diffusion (Section III-D)
        z_completed = list(z_list)
        for mod_idx in range(3):
            missing_mask = (mask[:, mod_idx] == 0)  # (B,)
            if missing_mask.sum() == 0:
                continue
            B_m   = missing_mask.sum().item()
            c_m   = c_obs[missing_mask]

            # Coarse stage: sample z^c_m
            z_c = self.coarse_stage.ddpm_sample(
                self.coarse_denoiser, c_m, self.dc, mod_idx, stage_id=0, device=device)

            # Fine stage: sample z^f_m conditioned on z^c_m
            z_f = self.fine_stage.ddpm_sample(
                self.fine_denoiser, c_m, self.df, mod_idx, stage_id=1,
                coarse_z=z_c, device=device)

            # Concatenate coarse + fine → completed latent
            z_completed_m = torch.cat([z_c, z_f], dim=-1)   # (B_m, d)
            z_completed[mod_idx] = z_list[mod_idx].clone()
            z_completed[mod_idx][missing_mask] = z_completed_m

        # Calibrate + decode
        z_cal = [self.calibration[i](z_completed[i]) for i in range(3)]
        x_dec = [self.vaes[i].decode(z_cal[i]) for i in range(3)]

        # Fuse and classify
        F_fusion = self.fusion(x_dec[0], x_dec[1], x_dec[2])
        logit    = self.classifier(F_fusion).squeeze(-1)
        y_pred   = torch.sigmoid(logit)
        y_class  = (y_pred >= 0.5).long()

        return y_class, y_pred
