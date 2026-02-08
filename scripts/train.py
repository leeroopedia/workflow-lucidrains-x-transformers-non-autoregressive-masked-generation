#!/usr/bin/env python3
"""Train a non-autoregressive masked generation model.

Uses x-transformers' NonAutoregressiveWrapper with a bidirectional Encoder
for MaskGIT / Mask-Predict style training. The model learns to predict
randomly masked tokens and generates sequences through iterative refinement.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --override model.dim=256 training.batch_size=32
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, apply_overrides
from src.data.dataset import build_dataloaders
from src.models.model import build_encoder_model, build_nar_wrapper
from src.training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Config overrides in dot notation, e.g. model.dim=256 training.batch_size=32",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (default: cuda if available, else cpu)",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    if args.override:
        config = apply_overrides(config, args.override)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    logger.info("Using device: %s", device)

    # Step 1: Build dataloaders
    logger.info("Preparing training data...")
    train_loader, val_loader = build_dataloaders(
        data_config=config["data"],
        wrapper_config=config["wrapper"],
        training_config=config["training"],
    )

    # Step 2: Configure Encoder model
    logger.info("Building Encoder model...")
    encoder = build_encoder_model(config["model"])

    # Step 3: Wrap with NonAutoregressiveWrapper
    logger.info("Wrapping with NonAutoregressiveWrapper...")
    model = build_nar_wrapper(encoder, config["wrapper"])

    # Step 4: Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config["training"],
        device=device,
    )
    trainer.train()

    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
