# LLM Pre-training Pipeline from Scratch (JAX/Flax)

## Overview
Build a complete GPT-style decoder-only LLM pre-training pipeline using JAX/Flax, targeting 1B parameters on a single GPU with TinyStories dataset.

## Project Structure
```
llm-pretrain/
├── pyproject.toml          # Dependencies (uv/pip)
├── configs/
│   └── train_config.py     # Hyperparameters, model config
├── src/
│   ├── data/
│   │   ├── dataset.py      # Data loading, streaming
│   │   └── tokenizer.py    # Tokenizer wrapper (use existing BPE)
│   ├── model/
│   │   ├── transformer.py  # Full transformer model
│   │   ├── attention.py    # Multi-head attention (with Flash attention patterns)
│   │   ├── layers.py       # RMSNorm, MLP, embeddings
│   │   └── config.py       # Model configuration dataclass
│   ├── training/
│   │   ├── trainer.py      # Main training loop
│   │   ├── optimizer.py    # Optax optimizer setup (AdamW + schedule)
│   │   ├── loss.py         # Cross-entropy loss
│   │   └── checkpointing.py # Orbax checkpoint save/restore
│   ├── utils/
│   │   ├── logging.py      # TensorBoard/WandB integration
│   │   └── metrics.py      # Perplexity, token accuracy
│   └── generate.py         # Text generation for evaluation
└── train.py                # Entry point
```

## Implementation Steps

### Step 1: Project Setup & Dependencies
Create project with `uv`:
```
uv init llm-pretrain
cd llm-pretrain
uv add jax jaxlib flax optax orbax-checkpoint
uv add datasets tiktoken  # For data and tokenization
uv add tensorboard wandb  # Logging
uv add tqdm rich          # Progress bars
```

For GPU support: `uv add jax[cuda12]` or appropriate CUDA version.

### Step 2: Model Configuration
Create a dataclass for model hyperparameters:
```python
@dataclass
class GPTConfig:
    vocab_size: int = 50257      # GPT-2 vocab
    context_length: int = 1024   # Sequence length
    n_layers: int = 24           # Transformer blocks
    n_heads: int = 16            # Attention heads
    d_model: int = 1536          # Hidden dimension
    d_ff: int = 6144             # FFN intermediate (4x d_model)
    dropout: float = 0.0         # Usually 0 for pretraining
    dtype: jnp.dtype = jnp.bfloat16  # Mixed precision
```

**Note**: ~1B params with these settings. For debugging, use:
- n_layers=6, n_heads=8, d_model=512 (~50M params)

### Step 3: Implement Model (Leveraging Flax Components)

Since we're focusing on the training loop, we'll use Flax's built-in components where possible:

#### 3a: Model Architecture (Clean, Readable)
```python
class GPT(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, input_ids, training=True):
        B, T = input_ids.shape

        # Token + Position embeddings
        tok_emb = nn.Embed(self.config.vocab_size, self.config.d_model)(input_ids)
        pos_emb = nn.Embed(self.config.context_length, self.config.d_model)(
            jnp.arange(T)
        )
        x = tok_emb + pos_emb

        # Causal mask
        mask = nn.make_causal_mask(input_ids, dtype=jnp.bool_)

        # Transformer blocks
        for _ in range(self.config.n_layers):
            x = TransformerBlock(self.config)(x, mask, training)

        # Output
        x = nn.LayerNorm()(x)
        logits = nn.Dense(self.config.vocab_size, use_bias=False)(x)
        return logits
```

#### 3b: Transformer Block
```python
class TransformerBlock(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, x, mask, training):
        # Pre-norm + Attention
        x = x + nn.MultiHeadDotProductAttention(
            num_heads=self.config.n_heads,
            deterministic=not training
        )(nn.LayerNorm()(x), mask=mask)

        # Pre-norm + MLP
        x = x + MLP(self.config)(nn.LayerNorm()(x))
        return x
```

**Note**: Using `nn.MultiHeadDotProductAttention` and `nn.LayerNorm` from Flax.
For deeper learning, you can later replace these with custom implementations.

### Step 4: Data Pipeline

#### 4a: Dataset Loading
Use HuggingFace datasets for TinyStories:
```python
from datasets import load_dataset
dataset = load_dataset("roneneldan/TinyStories", split="train")
```

#### 4b: Tokenization
Use tiktoken (GPT-2 tokenizer) for simplicity:
```python
import tiktoken
enc = tiktoken.get_encoding("gpt2")
```

#### 4c: Data Collation
- Pack sequences efficiently (avoid padding waste)
- Create causal attention masks
- Implement streaming for memory efficiency

### Step 5: Training Loop

#### 5a: Optimizer Setup (Optax)
```python
def create_optimizer(config):
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.learning_rate,  # e.g., 3e-4
        warmup_steps=config.warmup_steps,  # e.g., 2000
        decay_steps=config.total_steps,
        end_value=config.learning_rate * 0.1
    )
    return optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, weight_decay=0.1)
    )
```

#### 5b: Training Step (JIT compiled)
```python
@jax.jit
def train_step(state, batch):
    def loss_fn(params):
        logits = model.apply(params, batch['input_ids'])
        loss = cross_entropy_loss(logits, batch['labels'])
        return loss

    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss
```

#### 5c: Gradient Accumulation
Essential for 1B model on single GPU:
```python
def accumulated_train_step(state, batches, accumulation_steps):
    def scan_fn(carry, batch):
        grads = jax.grad(loss_fn)(carry, batch)
        return carry, grads

    _, all_grads = jax.lax.scan(scan_fn, state.params, batches)
    avg_grads = jax.tree_map(lambda x: x.mean(axis=0), all_grads)
    return state.apply_gradients(grads=avg_grads)
```

#### 5d: Gradient Checkpointing (Rematerialization)
Use `jax.checkpoint` to trade compute for memory:
```python
@jax.checkpoint
def transformer_block(x, params):
    # ... block computation
```

### Step 6: Checkpointing (Orbax)
```python
import orbax.checkpoint as ocp

checkpointer = ocp.StandardCheckpointer()

def save_checkpoint(state, step, path):
    checkpointer.save(path / f"step_{step}", state)

def load_checkpoint(path):
    return checkpointer.restore(path)
```

### Step 7: Logging & Monitoring
- TensorBoard for local visualization
- WandB for cloud tracking
- Log: loss, learning rate, gradient norms, tokens/sec

### Step 8: Text Generation (Evaluation)
```python
def generate(model, params, prompt_tokens, max_new_tokens, temperature=1.0):
    tokens = prompt_tokens
    for _ in range(max_new_tokens):
        logits = model.apply(params, tokens)
        next_logit = logits[:, -1, :] / temperature
        next_token = jax.random.categorical(key, next_logit)
        tokens = jnp.concatenate([tokens, next_token[:, None]], axis=1)
    return tokens
```

## Memory & Hardware Notes (RTX 5090 - 32GB)

With 32GB VRAM, you have comfortable headroom for 1B parameters:
- Weights (bf16): ~2GB
- Optimizer states (fp32): ~8GB
- Activations/gradients: ~8-12GB
- **Total**: ~18-22GB (plenty of margin on 32GB)

**Optimizations still recommended** (good practice, faster training):
1. **Mixed Precision (bfloat16)**: Faster compute on modern GPUs
2. **Gradient Accumulation**: Larger effective batch sizes for better convergence
3. Optional: Gradient checkpointing if you want to increase batch size further

## Recommended Training Hyperparameters

| Parameter | Value |
|-----------|-------|
| Learning rate | 3e-4 (peak) |
| Warmup steps | 2000 |
| Total steps | 100,000+ |
| Batch size | 256-512 tokens × gradient accumulation |
| Context length | 512-1024 |
| Weight decay | 0.1 |
| Gradient clip | 1.0 |

## Development Approach (Training Loop Focus)

Since we're focusing on understanding training dynamics:

1. **Phase 1 - Skeleton**
   - Set up project with dependencies
   - Implement basic model structure
   - Get a single forward pass working

2. **Phase 2 - Training Loop**
   - Implement data loading with TinyStories
   - Build training step with loss computation
   - Add learning rate schedule (warmup + cosine decay)
   - Implement gradient clipping

3. **Phase 3 - Monitoring**
   - Add TensorBoard/WandB logging
   - Track: loss, perplexity, learning rate, gradient norms
   - Log sample generations periodically

4. **Phase 4 - Scale & Debug**
   - Start with ~50M params, verify loss decreases
   - Scale to 1B once training is stable
   - Add checkpointing for long runs

5. **Phase 5 - Experimentation**
   - Try different hyperparameters
   - Observe training dynamics (loss curves, gradient behavior)
   - Generate text samples to evaluate quality

**Key Learning Objectives**:
- How loss behaves during warmup vs main training
- Effect of batch size on convergence
- How gradient norms evolve
- When/why training becomes unstable

## Key Dependencies
- `jax[cuda12]` - Core framework with GPU support
- `flax` - Neural network library
- `optax` - Optimizers
- `orbax-checkpoint` - Checkpointing
- `datasets` - HuggingFace datasets
- `tiktoken` - Fast tokenization
- `wandb` / `tensorboard` - Logging
