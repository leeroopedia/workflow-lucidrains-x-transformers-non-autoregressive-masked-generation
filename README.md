# Non-Autoregressive Masked Generation with x-transformers

> Train and generate fixed-length discrete sequences using iterative masked refinement (MaskGIT / Mask-Predict style), powered by [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers).

---

## Overview

### What is this?

This workflow implements a non-autoregressive sequence generation model that produces all tokens in parallel instead of one at a time. It uses a bidirectional Transformer encoder trained to predict randomly masked tokens, then generates new sequences by starting from a fully masked sequence and iteratively unmasking the most confident predictions over multiple refinement steps.

### Why use this?

Standard autoregressive models (like GPT) generate tokens one at a time, which is inherently sequential and slow. Non-autoregressive generation predicts all positions simultaneously and refines over a small fixed number of steps (e.g., 18), making it significantly faster for producing fixed-length outputs. This approach is well-suited when generation speed matters more than modeling arbitrary-length sequences.

### When to use this?

Use this workflow when you need to generate **fixed-length discrete token sequences** and want faster inference than autoregressive decoding. It works best when the output length is known in advance.

**Example use cases:**
- Image token generation (VQ-VAE / VQ-GAN codebook indices, MaskGIT-style)
- Text infilling and masked language model pretraining
- Music or audio token generation from discrete codebooks
- Any parallel sequence generation task where output length is fixed

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- GPU recommended for training (CPU supported but slow)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-lucidrains-x-transformers-non-autoregressive-masked-generation.git
cd workflow-lucidrains-x-transformers-non-autoregressive-masked-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with default configuration (synthetic data demo)
python scripts/train.py --config config/default.yaml

# Generate sequences from a trained checkpoint
python scripts/generate.py --config config/default.yaml --checkpoint checkpoints/checkpoint_step_5000.pt
```

---

## Project Structure

```
workflow-lucidrains-x-transformers-non-autoregressive-masked-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Dataset and DataLoader construction
│   ├── models/
│   │   ├── __init__.py
│   │   └── model.py              # Encoder + NonAutoregressiveWrapper builder
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Training loop with validation and generation
│   └── utils/
│       ├── __init__.py
│       └── config.py             # YAML config loading with dot-notation overrides
└── scripts/
    ├── train.py                  # Main training entry point
    └── generate.py               # Inference / generation entry point
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: `data/` handles dataset preparation, `models/` handles architecture construction, `training/` handles the training loop, and `scripts/` provides CLI entry points. Configuration is separated into `config/` for easy experimentation.

---

## Configuration

All settings are controlled through YAML config files. The default config (`config/default.yaml`) documents every parameter.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.num_tokens` | Vocabulary size (must include mask token) | `512` |
| `model.max_seq_len` | Fixed sequence length for generation | `256` |
| `model.dim` | Transformer model dimension | `512` |
| `model.depth` | Number of bidirectional encoder layers | `6` |
| `model.heads` | Number of attention heads | `8` |
| `wrapper.mask_id` | Token ID reserved for `[MASK]` | `0` |
| `wrapper.steps` | Iterative demasking steps during generation | `18` |
| `wrapper.schedule` | Masking schedule: `"linear"` or `"cosine"` | `"linear"` |
| `wrapper.self_cond` | Enable self-conditioning on embeddings | `false` |
| `wrapper.self_token_critic` | Use self-token critic for confidence scoring | `false` |
| `training.num_steps` | Total training steps | `5000` |
| `training.batch_size` | Training batch size | `16` |
| `training.learning_rate` | Adam optimizer learning rate | `3e-4` |
| `generation.start_temperature` | Initial sampling temperature (annealed to 0) | `1.0` |
| `generation.filter_thres` | Top-k filtering threshold | `0.7` |

### Override from Command Line

```bash
python scripts/train.py --config config/default.yaml \
    --override model.dim=256 model.depth=4 training.batch_size=32 training.num_steps=10000
```

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps:

1. **Install dependencies** -- `pip install -r requirements.txt`
2. **Prepare data** -- The included `TokenDataset` generates synthetic random tokens for demonstration. For real tasks, subclass `TokenDataset` or replace `_generate_data()` with your data loading logic. Sequences must be exactly `max_seq_len` tokens long.
3. **Configure Encoder model** -- A `TransformerWrapper` with bidirectional `Encoder` attention layers is built from the config.
4. **Wrap with NonAutoregressiveWrapper** -- The encoder is wrapped to handle random masking during training and iterative demasking during generation.
5. **Train** -- Run `scripts/train.py`. The wrapper internally masks tokens at varying rates per the schedule and computes cross-entropy loss.
6. **Generate** -- Run `scripts/generate.py` with a checkpoint. Generation starts from a fully masked sequence and iteratively unmasks over `steps` refinement passes.

### Training Details

- The `NonAutoregressiveWrapper.forward()` returns a `Losses` namedtuple with `loss`, `generator_loss`, and `critic_loss`
- Following the original BERT approach, some masked positions keep their original token (`no_replace_prob=0.15`) and some get random tokens (`random_token_prob=0.1`)
- MDLM loss weighting (Sahoo et al.) is enabled by default for improved training
- Checkpoints are saved periodically to `checkpoints/`

### Generation Details

- Generation starts from a fully `[MASK]` sequence
- At each step, the model predicts logits for all positions in parallel
- Tokens are sampled via Gumbel sampling with temperature annealing
- Confidence scores determine which tokens to keep and which to re-mask
- The number of re-masked tokens decreases each step following the schedule
- After all steps, the sequence is fully unmasked

### Advanced Options

```bash
# Generate with custom settings
python scripts/generate.py --config config/default.yaml \
    --checkpoint checkpoints/checkpoint_step_5000.pt \
    --num-samples 16 \
    --temperature 0.8 \
    --filter-thres 0.9 \
    --steps 24 \
    --output outputs/generated.pt

# Train on CPU explicitly
python scripts/train.py --config config/default.yaml --device cpu

# Train with cosine masking schedule and self-conditioning
python scripts/train.py --config config/default.yaml \
    --override wrapper.schedule=cosine wrapper.self_cond=true
```

### Using Your Own Data

Replace the synthetic dataset by editing `src/data/dataset.py`:

```python
class TokenDataset(Dataset):
    def __init__(self, data_path: str, seq_len: int, mask_id: int = 0):
        super().__init__()
        self.data = torch.load(data_path)  # Your tokenized data
        self.seq_len = seq_len
        self.mask_id = mask_id

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]  # Must be shape (seq_len,) LongTensor
```

---

## References

- [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers) -- Source library
- [MaskGIT: Masked Generative Image Transformer](https://arxiv.org/abs/2202.04200) -- Chang et al., 2022
- [Mask-Predict: Parallel Decoding of Conditional Masked Language Models](https://arxiv.org/abs/1904.09324) -- Ghazvininejad et al., 2019
- [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) -- Sahoo et al., 2024 (MDLM loss weighting)

---

## License

MIT
