# GPT from Scratch

My work through Andrej Karpathy's [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) series, mainly the lecture **"Let's build GPT: from scratch, in code, spelled out"**, plus the exercise from its description of training a GPT to do arithmetic.

## Contents

| File | What it is |
|---|---|
| `notebooks/gpt_dev.ipynb` | Notebook following the lecture step by step: data, tokenizer, bigram baseline, self-attention |
| `bigram.py` | Bigram language model on Tiny Shakespeare (the lecture's baseline) |
| `mini_gpt.py` | Character-level decoder-only Transformer on Tiny Shakespeare (6 layers, 6 heads, `n_embd=384`). Attention can run manually or through fused `F.scaled_dot_product_attention` (`use_sdpa`) |
| `bench_attention.py` | Benchmarks on mini_gpt manual attention against fused SDPA: forward-pass time and peak GPU memory for sequence lengths 128 to 2048 (CUDA only) |
| `notebooks/gpt_addition_dev.ipynb` | Development notebook for the arithmetic exercise |
| `gpt_addition.py` | **Exercise:** a small GPT trained to add and subtract 3-digit numbers |
| `input.txt` | Tiny Shakespeare dataset |

## Benchmark: Manual Attention VS Scaled Dot Product Attention

Beyond the original video, I added a flag to switch the attention implementation between
the manual version (explicit `q @ k.T`, causal mask, softmax, `@ v`) and PyTorch's
`F.scaled_dot_product_attention` (SDPA), which dispatches to a fused FlashAttention /
memory-efficient kernel. Both compute the same result; I benchmarked a full
forward + backward pass at increasing context lengths `T`.

| T    | manual (ms) | manual (MB) | SDPA (ms) | SDPA (MB) | speed-up | memory saved |
|-----:|------------:|------------:|----------:|----------:|---------:|-------------:|
| 128  | 8.30   | 104  | 5.93   | 100 | 1.40× | 4%  |
| 256  | 21.82  | 169  | 11.43  | 130 | 1.91× | 23% |
| 512  | 64.09  | 386  | 24.27  | 188 | 2.64× | 51% |
| 1024 | 213.18 | 1192 | 53.80  | 316 | 3.96× | 74% |
| 2048 | 776.58 | 4278 | 123.59 | 606 | 6.28× | 86% |

![Manual vs SDPA](assets/attention_benchmark.png)
*Manual attention's memory growth per doubling of T rises from ×1.6 to ×3.6 as the T × T attention matrices start to dominate, while SDPA's stays below ×2 because it never builds them.*
### Why the gap grows with `T`

- **Manual attention materializes the `(B, n_head, T, T)` score matrix**, and the scores,
  masked scores and softmax output are each written to and read from GPU memory, with
  several kept alive for the backward pass. Its memory grows as `O(T²)`: doubling `T`
  from 1024 to 2048 multiplies memory by ~3.6×.
- **SDPA never builds the `T × T` matrix.** It processes Q, K and V in tiles held in
  on-chip SRAM, computes the softmax incrementally (online softmax), and recomputes
  the scores in the backward pass instead of storing them. Its memory grows roughly
  linearly: ×1.9 for the same doubling, with what remains coming from the rest of the
  model.
- **The speed-up comes from memory traffic, not fewer FLOPs.** Both still do `O(T²)`
  arithmetic, but the manual version is limited by moving large tensors in and out of
  GPU memory, while the fused kernel keeps the work on-chip.
- **At short contexts the difference is small** (4% memory at `T = 128`), because the
  attention matrices are tiny compared with the rest of the activations.

## The arithmetic exercise (`gpt_addition.py`)

From the lecture description: *train a GPT on adding two numbers, a+b=c.*

**Task.** Given two n-digit numbers `a` and `b`, predict `a+b` or `a-b`. Examples are encoded as character strings over a 13-token vocabulary (`0123456789+-=`), with operands zero-padded:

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
### Results
On 68268 held-out pairs:
- **Overall Accuracy**: 99.8 %
- **Addition**: 100%
- **Subtraction**: 99.5%
  
### Attention maps

![Attention maps of a 2-layer, 4-head addition model on 1234+5678](assets/Figure_1.png)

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
