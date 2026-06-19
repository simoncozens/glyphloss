"""Training harness for glyph reconstruction loss research.

Provides a denoising convolutional autoencoder that learns to reconstruct
glyph images rendered from font files, with configurable loss functions
and TensorBoard logging.

Usage (from the project root):
    python -m glyphloss.train --data-dir data --epochs 50
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Optional, Sequence
import datetime

import numpy as np
import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from .render import number_of_glyphs_in_font, render_gid
from .loss import singleton as glyph_reconstruction_loss


# ═══════════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════════


class GlyphDataset(Dataset):
    """Dataset that renders glyphs on-the-fly from font files.

    Each item is a float32 tensor of shape (3, size, size) with values in
    [0, 1] representing a white-background glyph rendering.
    """

    def __init__(
        self,
        data_dir: str | Path,
        size: int = 128,
        max_glyphs_per_font: Optional[int] = None,
        font_pattern: str = "*.ttf",
        axis_positions: Optional[Sequence[Sequence[float]]] = None,
    ):
        """
        Args:
            data_dir: Directory containing .ttf (or other) font files.
            size: Square output size for each rendered glyph.
            max_glyphs_per_font: Cap on glyphs to use per font (None = all).
            font_pattern: Glob pattern to find font files.
            axis_positions: Optional list of variable-font axis coordinate
                tuples.  When provided, each glyph is rendered at *every*
                axis position, multiplying the dataset size.
        """
        self.data_dir = Path(data_dir)
        self.size = size
        self.axis_positions = axis_positions

        self.font_paths = sorted(self.data_dir.glob(font_pattern))
        if not self.font_paths:
            raise FileNotFoundError(
                f"No fonts matching '{font_pattern}' in {self.data_dir}"
            )

        # Build flat index: (font_path, gid, axis_position_or_None)
        self._index: list[tuple[Path, int, Optional[tuple[float, ...]]]] = []
        positions = self.axis_positions if self.axis_positions else [None]

        for font_path in self.font_paths:
            num_glyphs = number_of_glyphs_in_font(font_path)
            glyphs_to_use = min(num_glyphs, max_glyphs_per_font or num_glyphs)
            for gid in range(glyphs_to_use):
                for pos in positions:
                    self._index.append((font_path, gid, pos))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> torch.Tensor:
        font_path, gid, axis_pos = self._index[idx]
        img = render_gid(
            str(font_path),
            gid,
            self.size,
            axis_position=axis_pos,
        )
        # render_gid returns (3, H, W) with identical channels; keep only one
        return torch.from_numpy(img[0:1].copy()).float()


# ═══════════════════════════════════════════════════════════════════════════
# Model
# ═══════════════════════════════════════════════════════════════════════════


class GlyphAutoencoder(nn.Module):
    """Convolutional autoencoder for glyph images.

    Encoder:  (3, H, W) → bottleneck features → latent vector
    Decoder:  latent vector → bottleneck features → (3, H, W)

    Suitable for denoising: feed noisy glyphs, reconstruct clean ones.
    """

    def __init__(
        self,
        input_channels: int = 1,
        base_channels: int = 32,
        latent_dim: int = 256,
        image_size: int = 128,
    ):
        super().__init__()
        self.image_size = image_size
        c = base_channels

        # ── Encoder ──
        # 128 → 64 → 32 → 16 → 8 → 4
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, c, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c * 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 4, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 4, c * 8, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 8, c * 8, 4, 2, 1),
            nn.ReLU(inplace=True),
        )

        self.enc_out_channels = c * 8
        self.enc_out_spatial = image_size // 32  # 128 → 4
        flat_size = self.enc_out_channels * self.enc_out_spatial**2

        self.fc_enc = nn.Linear(flat_size, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, flat_size)

        # ── Decoder ──
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c * 8, c * 8, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 8, c * 4, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 4, c * 2, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 2, c, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, input_channels, 4, 2, 1),
            nn.Sigmoid(),  # output in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = self.encoder(x)
        h = h.view(b, -1)
        h = self.fc_enc(h)
        h = self.fc_dec(h)
        h = h.view(b, self.enc_out_channels, self.enc_out_spatial, self.enc_out_spatial)
        return self.decoder(h)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.fc_enc(h.view(x.shape[0], -1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        h = self.fc_dec(z)
        h = h.view(b, self.enc_out_channels, self.enc_out_spatial, self.enc_out_spatial)
        return self.decoder(h)


# ═══════════════════════════════════════════════════════════════════════════
# Noise
# ═══════════════════════════════════════════════════════════════════════════


def add_gaussian_noise(x: torch.Tensor, std: float = 0.2) -> torch.Tensor:
    """Add zero-mean Gaussian noise and clamp to [0, 1]."""
    return torch.clamp(x + torch.randn_like(x) * std, 0.0, 1.0)


# ═══════════════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════════════


def _auto_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(
    data_dir: str | Path = "data",
    log_dir: str | Path = "./runs/glyphloss",
    image_size: int = 128,
    batch_size: int = 32,
    epochs: int = 50,
    lr: float = 1e-3,
    noise_std: float = 0.2,
    latent_dim: int = 256,
    base_channels: int = 32,
    max_glyphs_per_font: Optional[int] = None,
    device: Optional[str] = None,
    log_interval: int = 100,
    save_interval: int = 5,
    seed: int = 42,
) -> None:
    """Run the glyph reconstruction training loop.

    Parameters
    ----------
    data_dir:
        Directory containing ``.ttf`` font files.
    log_dir:
        Directory for TensorBoard event files and checkpoints.
    image_size:
        Square size (pixels) for rendered glyph images.
    batch_size:
        Mini-batch size.
    epochs:
        Number of passes over the full dataset.
    lr:
        Adam learning rate.
    noise_std:
        Standard deviation of Gaussian noise added to inputs for denoising.
        Set to 0 to disable denoising (pure autoencoder).
    latent_dim:
        Size of the bottleneck latent vector.
    base_channels:
        Multiplier for conv channel counts (larger = more capacity).
    max_glyphs_per_font:
        If set, only use the first *N* glyphs of each font.  Useful for
        quick experiments.
    device:
        Torch device string.  Auto-detected when ``None``.
    log_interval:
        Log scalar loss every *N* training steps.
    save_interval:
        Save a checkpoint and image grid every *N* epochs.
    seed:
        Random seed for reproducibility.
    """
    # ── Setup ──────────────────────────────────────────────────────────
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device_obj = _auto_device(device)
    print(f"Device: {device_obj}")

    data_dir = Path(data_dir)
    log_dir = Path(log_dir) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ───────────────────────────────────────────────────────────
    dataset = GlyphDataset(
        data_dir,
        size=image_size,
        max_glyphs_per_font=max_glyphs_per_font,
    )
    print(
        f"Dataset: {len(dataset):,} glyphs across " f"{len(dataset.font_paths)} font(s)"
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # rendering touches FreeType; keep in main process
        pin_memory=(device_obj.type == "cuda"),
    )

    # ── Model ──────────────────────────────────────────────────────────
    model = GlyphAutoencoder(
        input_channels=1,
        base_channels=base_channels,
        latent_dim=latent_dim,
        image_size=image_size,
    ).to(device_obj)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {param_count:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    writer = SummaryWriter(log_dir=str(log_dir))

    # Fixed glyphs for qualitative monitoring across epochs
    vis_count = min(8, len(dataset))
    vis_indices = random.sample(range(len(dataset)), vis_count)
    vis_glyphs = torch.stack([dataset[i] for i in vis_indices]).to(device_obj)

    # ── Training ───────────────────────────────────────────────────────
    global_step = 0
    print(f"Training {epochs} epoch(s) …\n")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for glyphs in tqdm.tqdm(loader):
            glyphs = glyphs.to(device_obj, non_blocking=True)

            noisy = (
                add_gaussian_noise(glyphs, std=noise_std) if noise_std > 0 else glyphs
            )
            reconstructed = model(noisy)

            loss = glyph_reconstruction_loss(
                reconstructed,
                glyphs,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if global_step % log_interval == 0:
                writer.add_scalar("Loss/step", loss.item(), global_step)
                # ── Visualization & checkpointing ──────────────────────────
                model.eval()
                with torch.no_grad():
                    noisy_vis = (
                        add_gaussian_noise(vis_glyphs, std=noise_std)
                        if noise_std > 0
                        else vis_glyphs
                    )
                    recon_vis = model(noisy_vis)

                    # Layout: [noisy_0..noisy_7, recon_0..recon_7, orig_0..orig_7]
                    grid = torch.cat([noisy_vis, recon_vis, vis_glyphs], dim=0)
                    writer.add_images("Glyphs/noisy_recon_original", grid, global_step)
                model.train()
                writer.flush()

            global_step += 1

        avg_loss = epoch_loss / len(loader)
        writer.add_scalar("Loss/epoch", avg_loss, epoch)
        print(f"Epoch {epoch:3d}/{epochs}  │  loss = {avg_loss:.6f}")

    writer.close()
    print("\nDone.")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train a denoising glyph autoencoder for loss-function research.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory with .ttf font files (default: data)",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("./runs/glyphloss"),
        help="TensorBoard log directory (default: ./runs/glyphloss)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Glyph rendering size (default: 128)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size (default: 32)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate (default: 1e-3)",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.05,
        help="Gaussian noise std for denoising; 0 = pure autoencoder (default: 0.2)",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=256,
        help="Bottleneck latent dimension (default: 256)",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=32,
        help="Base conv channel count (default: 32)",
    )
    parser.add_argument(
        "--max-glyphs",
        type=int,
        default=None,
        help="Limit glyphs per font for quick experiments",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device, e.g. 'cuda' or 'cpu' (default: auto)",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="Steps between scalar loss logging (default: 100)",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=5,
        help="Epochs between checkpoint saves (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )

    args = parser.parse_args(argv)

    train(
        data_dir=args.data_dir,
        log_dir=args.log_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        noise_std=args.noise_std,
        latent_dim=args.latent_dim,
        base_channels=args.base_channels,
        max_glyphs_per_font=args.max_glyphs,
        device=args.device,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
