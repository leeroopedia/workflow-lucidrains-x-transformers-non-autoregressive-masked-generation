"""Model construction for non-autoregressive masked generation.

Builds a TransformerWrapper with bidirectional Encoder layers and wraps it
with NonAutoregressiveWrapper for MaskGIT-style training and generation.
"""

from __future__ import annotations

import logging
from typing import Any

from x_transformers import TransformerWrapper, Encoder
from x_transformers.nonautoregressive_wrapper import NonAutoregressiveWrapper

logger = logging.getLogger(__name__)


def build_encoder_model(model_config: dict[str, Any]) -> TransformerWrapper:
    """Build a TransformerWrapper with Encoder (bidirectional) attention layers.

    Args:
        model_config: Model architecture configuration with keys:
            - num_tokens: Vocabulary size (must include the mask token).
            - max_seq_len: Fixed sequence length.
            - dim: Model dimension.
            - depth: Number of encoder layers.
            - heads: Number of attention heads.
            - rotary_pos_emb: Whether to use rotary positional embeddings.

    Returns:
        A TransformerWrapper instance with non-causal Encoder layers.
    """
    num_tokens = model_config["num_tokens"]
    max_seq_len = model_config["max_seq_len"]
    dim = model_config["dim"]
    depth = model_config["depth"]
    heads = model_config.get("heads", 8)
    rotary_pos_emb = model_config.get("rotary_pos_emb", True)

    model = TransformerWrapper(
        num_tokens=num_tokens,
        max_seq_len=max_seq_len,
        attn_layers=Encoder(
            dim=dim,
            depth=depth,
            heads=heads,
            rotary_pos_emb=rotary_pos_emb,
        ),
    )

    num_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Built Encoder model: dim=%d, depth=%d, heads=%d, params=%.2fM",
        dim, depth, heads, num_params / 1e6,
    )
    return model


def build_nar_wrapper(
    model: TransformerWrapper,
    wrapper_config: dict[str, Any],
) -> NonAutoregressiveWrapper:
    """Wrap a TransformerWrapper with NonAutoregressiveWrapper.

    Args:
        model: The TransformerWrapper (Encoder) to wrap.
        wrapper_config: Wrapper configuration with keys:
            - mask_id: Token ID for [MASK].
            - steps: Number of iterative demasking steps.
            - schedule: Masking schedule ("linear" or "cosine").
            - self_cond: Enable self-conditioning.
            - self_token_critic: Use self-token critic.
            - no_replace_prob: Fraction of masked tokens kept as-is (BERT-style).
            - random_token_prob: Fraction of masked tokens replaced randomly.
            - critic_loss_weight: Weight for critic loss.
            - use_simple_mdlm_loss_weight: Apply MDLM loss weighting.

    Returns:
        A NonAutoregressiveWrapper instance.
    """
    wrapper = NonAutoregressiveWrapper(
        model,
        mask_id=wrapper_config["mask_id"],
        steps=wrapper_config.get("steps", 18),
        schedule=wrapper_config.get("schedule", "linear"),
        self_cond=wrapper_config.get("self_cond", False),
        self_cond_train_prob=wrapper_config.get("self_cond_train_prob", 0.75),
        no_replace_prob=wrapper_config.get("no_replace_prob", 0.15),
        random_token_prob=wrapper_config.get("random_token_prob", 0.1),
        self_token_critic=wrapper_config.get("self_token_critic", False),
        critic_loss_weight=wrapper_config.get("critic_loss_weight", 1.0),
        use_simple_mdlm_loss_weight=wrapper_config.get("use_simple_mdlm_loss_weight", True),
    )

    logger.info(
        "Built NonAutoregressiveWrapper: mask_id=%d, steps=%d, schedule=%s",
        wrapper_config["mask_id"],
        wrapper_config.get("steps", 18),
        wrapper_config.get("schedule", "linear"),
    )
    return wrapper
