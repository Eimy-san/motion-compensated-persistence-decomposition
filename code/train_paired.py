"""Paired clean/noise training arms on the predeclared BeltCrack pilot split.

Shared-channel (grayscale-correlated) Gaussian noise; see PROTOCOL.md.
Derived from code/research_noise_train.py; run directories are exclusive and
resume is unsupported, matching the original pilot discipline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import init_seeds


class SharedGaussianNoise:
    """Per-image clean/noisy mixture; noise shared across channels."""

    def __init__(self, seed: int, probability: float = 0.5, sigma_max: float = 5.0):
        if not 0 <= probability <= 1 or not 0 < sigma_max <= 255:
            raise ValueError("Invalid noise distribution")
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.probability = probability
        self.sigma_max = sigma_max

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or not images.is_floating_point():
            raise ValueError("Expected normalized BCHW floating-point images")
        count = images.shape[0]
        selected = torch.rand(count, generator=self.generator) < self.probability
        indices = selected.nonzero().flatten()
        if indices.numel() == 0:
            return images
        sigmas = torch.rand(indices.numel(), generator=self.generator) * (
            self.sigma_max / 255.0
        )
        # One (n,1,H,W) field, broadcast across channels by the addition below.
        noise = torch.randn(
            (indices.numel(), 1, *images.shape[2:]), generator=self.generator
        )
        noise = noise * sigmas[:, None, None, None]
        indices = indices.to(images.device)
        result = images.clone()
        result[indices] = (images[indices] + noise.to(images.device)).clamp(0, 1)
        return result


class PerImageBlur:
    """Matched-budget control: per-image Gaussian blur instead of noise."""

    def __init__(self, seed: int, probability: float = 0.5, sigma_max: float = 1.5):
        if not 0 <= probability <= 1 or not 0 < sigma_max:
            raise ValueError("Invalid blur distribution")
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.probability = probability
        self.sigma_max = sigma_max

    def _kernel(self, sigma: float, device: torch.device) -> torch.Tensor:
        radius = 3
        xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
        kernel = torch.exp(-(xs**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        return kernel

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or not images.is_floating_point():
            raise ValueError("Expected normalized BCHW floating-point images")
        count = images.shape[0]
        selected = torch.rand(count, generator=self.generator) < self.probability
        indices = selected.nonzero().flatten()
        if indices.numel() == 0:
            return images
        sigmas = 0.5 + torch.rand(indices.numel(), generator=self.generator) * (
            self.sigma_max - 0.5
        )
        result = images.clone()
        channel = images.shape[1]
        for pos, idx in enumerate(indices.tolist()):
            sigma = float(sigmas[pos])
            kernel = self._kernel(sigma, images.device)
            horizontal = kernel.view(1, 1, 1, -1).expand(channel, 1, 1, -1)
            vertical = kernel.view(1, 1, -1, 1).expand(channel, 1, -1, 1)
            image = images[idx : idx + 1]
            blurred = torch.nn.functional.conv2d(
                image, horizontal, padding=(0, 3), groups=channel
            )
            blurred = torch.nn.functional.conv2d(
                blurred, vertical, padding=(3, 0), groups=channel
            )
            result[idx : idx + 1] = blurred.clamp(0, 1)
        return result


class PilotTrainer(DetectionTrainer):
    condition = "clean"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pilot_noise = (
            SharedGaussianNoise(self.args.seed) if self.condition == "noise" else None
        )
        self.pilot_blur = (
            PerImageBlur(self.args.seed) if self.condition == "blur" else None
        )

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if self.pilot_noise is not None:
            batch["img"] = self.pilot_noise(batch["img"])
        if self.pilot_blur is not None:
            batch["img"] = self.pilot_blur(batch["img"])
        return batch


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--condition", choices=("clean", "noise", "blur"), required=True
    )
    parser.add_argument("--data", required=True, help="split data.yaml")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    runs = Path(args.runs)
    runs.mkdir(parents=True, exist_ok=True)
    run_dir = runs / f"belt_pilot_{args.condition}_s{args.seed}"
    if run_dir.exists():
        raise SystemExit(f"refusing to reuse existing run dir {run_dir}")

    settings = {
        "condition": args.condition,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch": args.batch,
        "noise": {
            "probability": 0.5,
            "sigma_uniform_8bit": [0, 5],
            "sharing": "single (1,H,W) field broadcast to all channels",
        }
        if args.condition == "noise"
        else None,
        "blur": {
            "probability": 0.5,
            "sigma_uniform": [0.5, 1.5],
            "kernel": "separable 7-tap gaussian on normalized tensor",
        }
        if args.condition == "blur"
        else None,
        "checkpoint_policy": "last.pt (final epoch), predeclared",
        "weights_sha256": sha256(Path(args.weights)),
        "data_sha256": sha256(Path(args.data)),
        "script_sha256": sha256(Path(__file__)),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "resume_supported": False,
    }
    run_dir.mkdir()
    (run_dir / "pilot_config.json").write_text(json.dumps(settings, indent=2) + "\n")

    init_seeds(args.seed, deterministic=True)
    model = YOLO(args.weights)
    PilotTrainer.condition = args.condition
    model.train(
        trainer=PilotTrainer,
        data=args.data,
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        seed=args.seed,
        device=device,
        workers=8,
        patience=20,
        project=str(runs),
        name=run_dir.name,
        save_dir=str(run_dir),
        exist_ok=True,
        plots=False,
        verbose=True,
        optimizer="auto",
        val=True,
        resume=False,
    )


if __name__ == "__main__":
    main()
