#!/usr/bin/env python3
"""Generate sequences using a trained non-autoregressive masked generation model.

Loads a checkpoint and generates token sequences through iterative refinement
(MaskGIT / Mask-Predict style). Starting from a fully masked sequence, the model
predicts all positions in parallel, then re-masks the least confident predictions,
repeating for a configured number of steps.

Usage:
    python scripts/generate.py --config config/default.yaml --checkpoint checkpoints/checkpoint_step_5000.pt
    python scripts/generate.py --config config/default.yaml --checkpoint checkpoints/checkpoint_step_5000.pt --num-samples 8
    python scripts/generate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, apply_overrides
from src.models.model import build_encoder_model, build_nar_wrapper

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
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of sequences to generate (overrides config)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Start temperature for sampling (overrides config)",
    )
    parser.add_argument(
        "--filter-thres",
        type=float,
        default=None,
        help="Top-k filtering threshold (overrides config)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Override number of demasking steps",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path to save generated tokens (optional)",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Config overrides in dot notation",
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

    gen_config = config["generation"]
    num_samples = args.num_samples or gen_config.get("batch_size", 4)
    temperature = args.temperature or gen_config.get("start_temperature", 1.0)
    filter_thres = args.filter_thres or gen_config.get("filter_thres", 0.7)

    # Build model
    logger.info("Building model...")
    encoder = build_encoder_model(config["model"])
    model = build_nar_wrapper(encoder, config["wrapper"])

    # Override steps if specified
    if args.steps is not None:
        model.steps = args.steps
        logger.info("Overriding demasking steps to %d", args.steps)

    # Load checkpoint
    logger.info("Loading checkpoint: %s", args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    logger.info("Loaded checkpoint from step %d", checkpoint.get("step", -1))

    # Generate
    logger.info(
        "Generating %d sequences (temperature=%.2f, filter_thres=%.2f, steps=%d)...",
        num_samples, temperature, filter_thres, model.steps,
    )
    model.eval()
    with torch.no_grad():
        generated = model.generate(
            batch_size=num_samples,
            start_temperature=temperature,
            filter_thres=filter_thres,
            noise_level_scale=gen_config.get("noise_level_scale", 1.0),
        )

    logger.info("Generated sequences shape: %s", tuple(generated.shape))

    # Display results
    for i, seq in enumerate(generated):
        tokens = seq.tolist()
        logger.info("Sequence %d: %s", i, tokens[:50])
        if len(tokens) > 50:
            logger.info("  ... (%d total tokens)", len(tokens))

    # Save if requested
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(generated.cpu(), output_path)
        logger.info("Saved generated tokens to: %s", output_path)

    logger.info("Generation completed successfully!")


if __name__ == "__main__":
    main()
