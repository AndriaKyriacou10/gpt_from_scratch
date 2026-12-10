"""Benchmark manual causal attention vs. fused F.scaled_dot_product_attention (SDPA).

Run from the same folder as mini_gpt.py and input.txt:
    python bench_attention.py

Importing mini_gpt does NOT train anything (training is behind `if __name__ == "__main__"`).
Weights are random: speed and memory don't depend on what the model has learned.
"""
import time
import torch
import mini_gpt as mg

assert torch.cuda.is_available(), "Run this on a GPU: the fused kernels only show their benefit on CUDA."
device = 'cuda'

DTYPE = torch.bfloat16      # FlashAttention backend needs fp16/bf16; use torch.float16 on older GPUs (pre-Ampere)
BATCH = 16                  # smaller than training batch so the manual path fits in memory at long T
SEQ_LENS = [128, 256, 512, 1024, 2048]
WARMUP, ITERS = 10, 50


def set_sdpa(model, flag):
    for mod in model.modules():
        if isinstance(mod, mg.MultiHeadedAttentionAllinOne):
            mod.use_sdpa = flag


def check_outputs_match():
    """Both paths must compute the same thing before timing them means anything."""
    torch.manual_seed(0)
    attn = mg.MultiHeadedAttentionAllinOne(mg.n_heads, mg.n_embd // mg.n_heads).to(device).eval()
    x = torch.randn(4, mg.block_size, mg.n_embd, device=device)
    with torch.no_grad():
        attn.use_sdpa = False
        y_manual = attn(x)
        attn.use_sdpa = True
        y_sdpa = attn(x)
    max_diff = (y_manual - y_sdpa).abs().max().item()
    # fp32 on GPU may use TF32 matmuls, so allow a small tolerance
    print(f"outputs match: {torch.allclose(y_manual, y_sdpa, atol=1e-3)}  (max abs diff {max_diff:.2e})\n")


def bench(model, idx, use_sdpa):
    """Average forward-pass time (ms) and peak GPU memory (MB) in inference mode."""
    set_sdpa(model, use_sdpa)
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast('cuda', dtype=DTYPE):
        for _ in range(WARMUP):
            model(idx)
        torch.cuda.synchronize()          # GPU calls are asynchronous: wait before starting the clock
        t0 = time.perf_counter()
        for _ in range(ITERS):
            model(idx)
        torch.cuda.synchronize()          # ...and wait again before stopping it
    ms = (time.perf_counter() - t0) / ITERS * 1000
    mb = torch.cuda.max_memory_allocated() / 2**20
    return ms, mb


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name()} | dtype: {DTYPE} | batch: {BATCH} | "
          f"layers: {mg.n_layers} | heads: {mg.n_heads} | n_embd: {mg.n_embd}\n")
    check_outputs_match()

    print(f"{'T':>6} | {'manual ms':>10} {'manual MB':>10} | {'sdpa ms':>8} {'sdpa MB':>8} | {'speed-up':>8} {'mem saved':>9}")
    print("-" * 75)
    for T in SEQ_LENS:
        mg.block_size = T                 # the model reads block_size when it is built
        model = mg.GPTLanguageModel().to(device)
        idx = torch.randint(mg.vocab_size, (BATCH, T), device=device)

        results = {}
        for flag in (False, True):
            try:
                results[flag] = bench(model, idx, flag)
            except torch.cuda.OutOfMemoryError:
                results[flag] = None      # the manual path running out of memory is itself a result
                torch.cuda.empty_cache()

        man, fused = results[False], results[True]
        man_s = f"{man[0]:10.2f} {man[1]:10.0f}" if man else f"{'OOM':>10} {'':>10}"
        fus_s = f"{fused[0]:8.2f} {fused[1]:8.0f}" if fused else f"{'OOM':>8} {'':>8}"
        if man and fused:
            ratio = f"{man[0] / fused[0]:7.2f}x {100 * (1 - fused[1] / man[1]):8.0f}%"
        else:
            ratio = ""
        print(f"{T:>6} | {man_s} | {fus_s} | {ratio}")

        del model
        torch.cuda.empty_cache()
