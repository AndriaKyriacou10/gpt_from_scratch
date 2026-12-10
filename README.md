# GPT from Scratch

My work through Andrej Karpathy's [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) series, mainly the lecture **"Let's build GPT: from scratch, in code, spelled out"**, plus the exercise from its description of training a GPT to do arithmetic.

## Contents

| File | What it is |
|---|---|
| `gpt_dev.ipynb` | Notebook following the lecture step by step: data, tokenizer, bigram baseline, self-attention |
| `bigram.py` | Bigram language model on Tiny Shakespeare (the lecture's baseline) |
| `mini_gpt.py` | Character-level decoder-only Transformer on Tiny Shakespeare (6 layers, 6 heads, `n_embd=384`). Attention can run manually or through fused `F.scaled_dot_product_attention` (`use_sdpa`) |
| `bench_attention.py` | Benchmarks manual attention against fused SDPA: forward-pass time and peak GPU memory for sequence lengths 128 to 2048 (CUDA only) |
| `gpt_addition_dev.ipynb` | Development notebook for the arithmetic exercise |
| `gpt_addition.py` | **Exercise:** a small GPT trained to add and subtract 3-digit numbers |
| `input.txt` | Tiny Shakespeare dataset |

## The arithmetic exercise (`gpt_addition.py`)

From the lecture description: *train a GPT on adding two numbers, a+b=c.*

**Task.** Given two 3-digit numbers `a` and `b`, predict `a+b` or `a-b`. Examples are encoded as character strings over a 13-token vocabulary (`0123456789+-=`), with operands zero-padded:

```
123+456=9750    # 123 + 456 = 579, written as 0579 reversed
456-123=+333    # 456 - 123 = +333, sign first, then digits reversed
```

**Design choices**

- **Answers are reversed.** The model writes the least significant digit first, so each digit only depends on digits and carries it has already produced. That matches how people add usually.
- **Loss on the answer only.** Targets for the prompt positions are masked (`ignore_index=-1`), so the model is trained to compute, not to predict random operands.
- **Subtraction** outputs an explicit sign token (`+` or `-`) followed by the reversed magnitude.
- **Held-out pairs.** 1M random `(a, b)` draws are deduplicated (about 630k unique pairs) and split 90/10, so validation uses number pairs the model never saw.
- **Exact-match accuracy.** Evaluation decodes greedily and checks every validation answer, reported separately for addition and subtraction. Training stops early once accuracy reaches 100%.

**Model.** 2 layers, 4 heads, `n_embd=64`, pre-LayerNorm blocks, Adam with `lr=1e-3`.

```bash
python gpt_addition.py --mode train   # trains and saves gpt_add_sub.pth
python gpt_addition.py --mode test    # loads gpt_add_sub.pth, prints accuracy and sample sums
```

### Attention maps

![Attention maps of a 2-layer, 4-head addition model on 1234+5678](Figure_1.png)

Attention patterns of a 4-digit addition model on `1234+5678=2196` (answer reversed). Rows are query tokens, columns are the tokens attended to.

## Checkpoints

| File | Model |
|---|---|
| `gpt_add_sub.pth` | Addition and subtraction, 3-digit operands (current `gpt_addition.py`) |

## Running

```bash
pip install -r requirements.txt
python bigram.py
python mini_gpt.py
python bench_attention.py      # needs a CUDA GPU
```

Run the scripts from this folder: they read `input.txt` from the working directory.

## Credits

Based on Andrej Karpathy's lectures and his [nanoGPT](https://github.com/karpathy/nanoGPT) and [ng-video-lecture](https://github.com/karpathy/ng-video-lecture) repositories.
