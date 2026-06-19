import torch
import torch.nn as nn
import torch.nn.functional as F


class GlyphReconstructionLoss(nn.Module):
    """
    Composite loss for glyph image reconstruction.

    All three terms are weighted by a grey-pixel mask (4p(1-p)) so that the
    loss concentrates on the anti-aliased transition zone where typographic
    detail lives, and ignores the large homogeneous black/white interior.

    Terms
    -----
    pixel     : grey-weighted L2 on raw pixel values
    gradient  : decomposed into magnitude (edge softness) and direction
                (serif angle, terminal shape) — direction weighted higher
    spectral  : patch-level FFT with radial frequency upweighting, so
                high-frequency content (roughness, sharp corners) is not
                allowed to blur away silently

    Parameters
    ----------
    weight_epsilon  : floor weight for pure black/white pixels (keeps some
                      gradient signal even outside the grey zone)
    lambda_pixel    : weight for pixel loss term
    lambda_mag      : weight for gradient magnitude term
    lambda_dir      : weight for gradient direction term (cosine loss);
                      recommend lambda_dir > lambda_mag since direction
                      errors are more typographically significant
    lambda_spectral : weight for spectral loss term
    patch_size      : spatial size of patches for spectral loss;
                      8 gives 4×5 rfft bins, 16 gives 8×9 — more resolution
    patch_stride    : stride for patch extraction (< patch_size → overlapping)
    dir_eps         : numerical floor in cosine denominator
    """

    def __init__(
        self,
        weight_epsilon: float = 0.2,
        lambda_pixel: float = 1.0,
        lambda_mag: float = 0.5,
        lambda_dir: float = 1.0,
        lambda_spectral: float = 1.5,
        patch_size: int = 8,
        patch_stride: int = 4,
        dir_eps: float = 1e-6,
        mag_eps: float = 1e-8,
    ):
        super().__init__()
        self.weight_epsilon = weight_epsilon
        self.lambda_pixel = lambda_pixel
        self.lambda_mag = lambda_mag
        self.lambda_dir = lambda_dir
        self.lambda_spectral = lambda_spectral
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.dir_eps = dir_eps
        self.mag_eps = mag_eps

    def _grey_weights(self, target: torch.Tensor) -> torch.Tensor:
        """
        Peaks at 1.0 for p=0.5 (pure grey), falls to ε at p=0 or p=1.
        The ε floor keeps a small gradient signal everywhere.
        """
        return 2.0 * target * (1.0 - target) + self.weight_epsilon

    def _pixel_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        return (weights * (pred - target).pow(2)).mean()

    def _gradient_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        # ── Forward-difference gradients ──────────────────────────────────
        # dx[b,c,i,j] = pixel[i, j+1] − pixel[i, j]   shape (B,C,H,  W-1)
        # dy[b,c,i,j] = pixel[i+1, j] − pixel[i, j]   shape (B,C,H-1,W  )
        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]

        # Crop both to the common (H-1, W-1) interior so dx and dy are
        # co-located and we can combine them into a gradient vector.
        pred_dx = pred_dx[:, :, :-1, :]  # (B, C, H-1, W-1)
        pred_dy = pred_dy[:, :, :, :-1]
        target_dx = target_dx[:, :, :-1, :]
        target_dy = target_dy[:, :, :, :-1]

        # ── Weight interpolation ──────────────────────────────────────────
        # dx[i,j] bridges columns j→j+1, so interpolate weights horizontally.
        # dy[i,j] bridges rows    i→i+1, so interpolate weights vertically.
        # Both are then averaged into a single per-position weight w used
        # for the combined gradient vector magnitude and direction.
        w_dx = (weights[:, :, :-1, :-1] + weights[:, :, :-1, 1:]) / 2.0
        w_dy = (weights[:, :, :-1, :-1] + weights[:, :, 1:, :-1]) / 2.0
        w = (w_dx + w_dy) / 2.0  # (B, C, H-1, W-1)

        # ── Magnitude loss ────────────────────────────────────────────────
        # Penalises edges that are too soft or too sharp (wrong anti-aliasing
        # density), independent of which direction they point.
        pred_mag = (pred_dx.pow(2) + pred_dy.pow(2) + self.mag_eps).sqrt()
        target_mag = (target_dx.pow(2) + target_dy.pow(2) + self.mag_eps).sqrt()
        mag_loss = (w * (pred_mag - target_mag).pow(2)).mean()

        # ── Direction (cosine) loss ───────────────────────────────────────
        # Penalises wrong edge orientation: rounded vs sharp corners,
        # wrong serif angle, flared vs pointed terminals, etc.
        #
        # Gated by target_mag so direction loss only accumulates where the
        # ground-truth has a well-defined gradient (i.e. near an edge).
        # This also gives larger weight to sharper, more typographically
        # significant edges.
        dot = pred_dx * target_dx + pred_dy * target_dy
        cos_theta = dot / (pred_mag * target_mag + self.dir_eps)
        cos_theta = cos_theta.clamp(-1.0, 1.0)
        # (1 − cosθ) ∈ [0, 2]: 0 when directions match, 2 when opposite
        dir_loss = (w * target_mag * (1.0 - cos_theta)).mean()

        return self.lambda_mag * mag_loss + self.lambda_dir * dir_loss

    def _spectral_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        B, C, H, W = pred.shape
        p, s = self.patch_size, self.patch_stride

        # F.unfold → (B, C·p², L)  where L = number of patch positions
        pred_patches = F.unfold(pred, kernel_size=p, stride=s)
        target_patches = F.unfold(target, kernel_size=p, stride=s)
        weight_patches = F.unfold(weights, kernel_size=p, stride=s)
        L = pred_patches.shape[-1]

        # Reshape to (B·L, C, p, p) for batched 2-D FFT.
        # unfold orders the second dim as (C, kH, kW) per patch, so the
        # reshape correctly recovers spatial structure within each patch.
        pred_patches = pred_patches.permute(0, 2, 1).reshape(B * L, C, p, p)
        target_patches = target_patches.permute(0, 2, 1).reshape(B * L, C, p, p)

        # Per-patch grey weight: mean of pixel weights over the patch area.
        # weight_patches: (B, C·p², L) → mean over dim 1 → (B, L) → (B·L,)
        patch_w = weight_patches.mean(dim=1).reshape(B * L)

        # rfft2 exploits real-valued input: output is (B·L, C, p, p//2+1)
        pred_fft = torch.fft.rfft2(pred_patches)
        target_fft = torch.fft.rfft2(target_patches)

        # rfft2 output axes:
        #   dim -2: full DFT frequencies  → use fftfreq (includes negatives)
        #   dim -1: one-sided frequencies → use rfftfreq (non-negative only)
        # Taking abs() of fftfreq gives the radial component for dim -2.
        fy = torch.fft.fftfreq(p, device=pred.device).abs()  # (p,)
        fx = torch.fft.rfftfreq(p, device=pred.device)  # (p//2+1,)
        # Normalised radial frequency ∈ [0, 1]; DC bin → 0, Nyquist → 1.
        freq_w = (fy[:, None].pow(2) + fx[None, :].pow(2)).sqrt()  # (p, p//2+1)
        freq_w = freq_w / (freq_w.max() + 1e-8)

        # Weighted spectral difference
        diff = (pred_fft - target_fft).abs().pow(2)  # (B·L, C, p, p//2+1)
        diff = diff * freq_w  # upweight high-freq
        diff = diff * patch_w.view(B * L, 1, 1, 1)  # grey-zone weighting

        return diff.mean()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        pred, target : (B, C, H, W) float tensors, values in [0, 1].
                       C=1 for greyscale glyphs.
        """
        weights = self._grey_weights(target)

        pixel_loss = self._pixel_loss(pred, target, weights)
        gradient_loss = self._gradient_loss(pred, target, weights)
        spectral_loss = self._spectral_loss(pred, target, weights)

        return (
            self.lambda_pixel * pixel_loss
            + gradient_loss  # already carries lambda_mag / lambda_dir internally
            + self.lambda_spectral * spectral_loss
        )


singleton = GlyphReconstructionLoss()
