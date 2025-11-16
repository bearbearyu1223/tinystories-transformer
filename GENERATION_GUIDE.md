# Text Generation Guide

This guide shows you how to use your trained Transformer model to generate text.

## Quick Start

After training your model, generate text with:

```bash
uv run generate-text --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time"
```

## Installation

The `generate-text` command is installed automatically when you run:

```bash
uv sync
```

## Basic Usage

### 1. Greedy Decoding (Deterministic)

The safest and most predictable generation:

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time, there was a little girl named Sue. Sue had a tooth that she loved very much. It
was his best head. One day, Sue went for a walk and met a ladybug!" \
    --temperature 0.0 \
    --max-tokens 100
```

**Use when**: You want the most likely continuation

### 2. Temperature Sampling

Control randomness with temperature:

```bash
# More conservative (less random)
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time, there was a little girl named Sue. Sue had a tooth that she loved very much. It
was his best head. One day, Sue went for a walk and met a ladybug!" \
    --temperature 0.7 \
    --max-tokens 100

# More creative (more random)
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time, there was a little girl named Sue. Sue had a tooth that she loved very much. It
was his best head. One day, Sue went for a walk and met a ladybug!" \
    --temperature 1.2 \
    --max-tokens 100
```

**Temperature guide**:
- `0.0`: Greedy (deterministic, always picks most likely token)
- `0.5-0.7`: Conservative (coherent but somewhat varied)
- `0.8-1.0`: Balanced (good mix of coherence and creativity)
- `1.2-1.5`: Creative (more surprising, may be less coherent)
- `2.0+`: Very random (often incoherent)

### 3. Top-k Sampling

Only sample from the top k most likely tokens:

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time, there was a little girl named Sue. Sue had a tooth that she loved very much. It
was his best head. One day, Sue went for a walk and met a ladybug!" \
    --top-k 50 \
    --temperature 0.8 \
    --max-tokens 100
```

**Use when**: You want to prevent very unlikely words from appearing

### 4. Top-p (Nucleus) Sampling

Sample from the smallest set of tokens with cumulative probability >= p:

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time, there was a little girl named Sue. Sue had a tooth that she loved very much. It
was his best head. One day, Sue went for a walk and met a ladybug!" \
    --top-p 0.9 \
    --temperature 0.8 \
    --max-tokens 100
```

**Top-p guide**:
- `0.9`: Good default (balance between quality and diversity)
- `0.95`: More conservative
- `0.8`: More diverse

### 5. Multiple Samples

Generate several variations:

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time, there was a little girl named Sue. Sue had a tooth that she loved very much. It
was his best head. One day, Sue went for a walk and met a ladybug!" \
    --num-samples 5 \
    --temperature 0.9 \
    --max-tokens 100
```

## Advanced Usage

### Combining Sampling Strategies

You can combine top-k and top-p with temperature:

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "The little girl found a magic" \
    --temperature 0.8 \
    --top-k 50 \
    --top-p 0.9 \
    --max-tokens 150
```

### Using Different Checkpoints

Generate from a specific iteration:

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_iter_10000.pt \
    --prompt "The little girl found a magic"
```

### Custom Tokenizer Directory

If your tokenizer is in a different location:

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --tokenizer-dir tokenizer_custom \
    --prompt "The little girl found a magic"
```

### Stop Token

Stop generation when a specific token appears:

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "The little girl found a magic" \
    --stop-token "." \
    --max-tokens 200
```

This will stop at the first period, useful for generating single sentences.

## Programmatic Usage

You can also use the `TextGenerator` class in your own Python code:

```python
from generate_text import TextGenerator

# Initialize generator
generator = TextGenerator(
    checkpoint_path="checkpoints/checkpoint_final.pt",
    tokenizer_dir="tokenizer"
)

# Generate single sample
text = generator.generate(
    prompt="Once upon a time",
    max_tokens=100,
    temperature=0.8,
    top_k=50,
    top_p=0.9
)
print(text)

# Generate multiple samples
samples = generator.generate_multiple(
    prompt="Once upon a time",
    num_samples=5,
    max_tokens=100,
    temperature=0.9
)

for i, sample in enumerate(samples, 1):
    print(f"\nSample {i}:")
    print(sample)
```

## Examples with TinyStories Model

### Story Beginning

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time, there was a little" \
    --temperature 0.8 \
    --max-tokens 150
```

**Example output**:
```
Once upon a time, there was a little girl named Lily. She loved to play in the
garden with her toys. One day, she found a shiny red ball. She was very happy
and played with it all day long. The sun was shining bright and Lily had a
wonderful time.
```

### Dialogue

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "\"Hello,\" said the cat. \"" \
    --temperature 0.7 \
    --max-tokens 100
```

### Action Scene

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "The boy ran fast because" \
    --temperature 0.9 \
    --top-k 40 \
    --max-tokens 100
```

## Tips for Good Generation

### 1. **Choose the Right Temperature**

- Start with `temperature=0.8` as a good default
- Use lower (0.5-0.7) for factual/coherent text
- Use higher (1.0-1.2) for creative stories

### 2. **Combine Strategies**

The best results often come from combining techniques:

```bash
--temperature 0.8 --top-k 50 --top-p 0.9
```

### 3. **Experiment with Prompts**

- **Specific prompts** → More focused output
- **Generic prompts** → More varied output

Good prompt examples:
- "Once upon a time, there was a brave knight who"
- "The little girl was scared because"
- "In the dark forest, they found"

### 4. **Adjust Max Tokens**

- Short stories: `max-tokens=100-200`
- Longer stories: `max-tokens=300-500`
- Single sentences: `max-tokens=50 --stop-token "."`

### 5. **Generate Multiple Samples**

Always generate 3-5 samples and pick the best:

```bash
--num-samples 5 --temperature 0.9
```

## Troubleshooting

### Repetitive Output

**Problem**: Model keeps repeating the same phrases.

**Solutions**:
- Increase temperature: `--temperature 1.0` or `1.2`
- Add top-k: `--top-k 40`
- Add top-p: `--top-p 0.9`
- Use a different checkpoint (model may be undertrained)

### Incoherent Output

**Problem**: Generated text doesn't make sense.

**Solutions**:
- Decrease temperature: `--temperature 0.6` or `0.7`
- Add top-k filtering: `--top-k 30`
- Use greedy decoding: `--temperature 0.0`
- Check if model is sufficiently trained

### Wrong Tokenizer Error

**Problem**: `FileNotFoundError: Tokenizer files not found`

**Solution**:
```bash
# Make sure tokenizer directory exists and has vocab.pkl and merges.pkl
ls tokenizer/
# Should show: vocab.pkl  merges.pkl

# Or specify custom directory:
--tokenizer-dir path/to/tokenizer
```

### Out of Memory

**Problem**: GPU runs out of memory during generation.

**Solutions**:
- Use CPU: `--device cpu`
- Generate shorter sequences: `--max-tokens 50`
- Generate one sample at a time: `--num-samples 1`

## Recommended Settings

### For TinyStories-style Generation

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --temperature 0.8 \
    --top-k 50 \
    --top-p 0.9 \
    --max-tokens 150 \
    --num-samples 3
```

### For Most Coherent Output

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --temperature 0.0 \
    --max-tokens 100
```

### For Most Creative Output

```bash
uv run generate-text \
    --checkpoint checkpoints/checkpoint_final.pt \
    --prompt "Once upon a time" \
    --temperature 1.2 \
    --top-k 100 \
    --max-tokens 200 \
    --num-samples 5
```

## Command Reference

```
generate-text --checkpoint PATH --prompt TEXT [OPTIONS]

Required Arguments:
  --checkpoint PATH          Path to model checkpoint (.pt file)
  --prompt TEXT             Input text prompt

Optional Arguments:
  --tokenizer-dir DIR       Tokenizer directory (default: tokenizer)
  --max-tokens INT          Max tokens to generate (default: 100)
  --temperature FLOAT       Sampling temperature (default: 1.0)
  --top-k INT              Top-k filtering (default: None)
  --top-p FLOAT            Top-p/nucleus filtering (default: None)
  --num-samples INT        Number of samples (default: 1)
  --device STR             Device: cuda/mps/cpu (default: auto)
  --stop-token STR         Stop at this token (default: None)
```

## Next Steps

After generating text:

1. **Evaluate quality** - Does the model understand the TinyStories style?
2. **Experiment with sampling** - Try different temperature/top-k/top-p values
3. **Try different prompts** - See how the model handles various scenarios
4. **Compare checkpoints** - Earlier vs. later iterations
5. **Fine-tune parameters** - Find what works best for your use case