"""Training loop for non-autoregressive masked generation.

Implements a standard training loop with validation, periodic generation,
and checkpoint saving. The NonAutoregressiveWrapper handles masking internally.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from x_transformers.nonautoregressive_wrapper import NonAutoregressiveWrapper

logger = logging.getLogger(__name__)


def cycle(loader: DataLoader):
    """Infinite iterator over a DataLoader."""
    while True:
        for batch in loader:
            yield batch


class Trainer:
    """Training loop for NonAutoregressiveWrapper models.

    Args:
        model: The NonAutoregressiveWrapper model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        config: Training configuration dictionary.
        device: Device to train on.
    """

    def __init__(
        self,
        model: NonAutoregressiveWrapper,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict[str, Any],
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.config = config

        self.train_iter = cycle(train_loader)
        self.val_iter = cycle(val_loader)

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.get("learning_rate", 3e-4),
        )

        self.num_steps = config.get("num_steps", 5000)
        self.grad_clip = config.get("grad_clip", 1.0)
        self.grad_accum = config.get("gradient_accumulate_every", 1)
        self.validate_every = config.get("validate_every", 200)
        self.generate_every = config.get("generate_every", 500)
        self.save_every = config.get("save_every", 1000)
        self.checkpoint_dir = Path(config.get("checkpoint_dir", "checkpoints"))

    def train(self) -> None:
        """Run the full training loop."""
        logger.info("Starting training for %d steps", self.num_steps)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for step in range(1, self.num_steps + 1):
            self.model.train()
            total_loss = 0.0

            for _ in range(self.grad_accum):
                batch = next(self.train_iter).to(self.device)
                losses = self.model(batch)
                loss = losses.loss / self.grad_accum
                loss.backward()
                total_loss += losses.loss.item() / self.grad_accum

            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()
            self.optimizer.zero_grad()

            if step % 50 == 0 or step == 1:
                gen_loss = losses.generator_loss.item() if losses.generator_loss is not None else 0.0
                critic_loss = losses.critic_loss.item() if losses.critic_loss is not None else 0.0
                logger.info(
                    "Step %d/%d | loss=%.4f | gen_loss=%.4f | critic_loss=%.4f",
                    step, self.num_steps, total_loss, gen_loss, critic_loss,
                )

            if step % self.validate_every == 0:
                self._validate(step)

            if step % self.generate_every == 0:
                self._generate_samples(step)

            if step % self.save_every == 0:
                self._save_checkpoint(step)

        logger.info("Training complete.")
        self._save_checkpoint(self.num_steps)

    @torch.no_grad()
    def _validate(self, step: int) -> None:
        """Run a validation step."""
        self.model.eval()
        batch = next(self.val_iter).to(self.device)
        losses = self.model(batch)
        logger.info(
            "Step %d | val_loss=%.4f | val_gen_loss=%.4f",
            step,
            losses.loss.item(),
            losses.generator_loss.item() if losses.generator_loss is not None else 0.0,
        )

    @torch.no_grad()
    def _generate_samples(self, step: int, num_samples: int = 4) -> None:
        """Generate sample sequences using iterative demasking."""
        self.model.eval()
        generated = self.model.generate(batch_size=num_samples)
        logger.info(
            "Step %d | Generated %d sequences of shape %s",
            step, num_samples, tuple(generated.shape),
        )
        # Log first few tokens of each generated sequence
        for i, seq in enumerate(generated[:2]):
            tokens = seq[:20].tolist()
            logger.info("  Sample %d (first 20 tokens): %s", i, tokens)

    def _save_checkpoint(self, step: int) -> None:
        """Save a training checkpoint."""
        path = self.checkpoint_dir / f"checkpoint_step_{step}.pt"
        torch.save(
            {
                "step": step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )
        logger.info("Saved checkpoint: %s", path)
