"""
KV-cache exercise, part 2: the test bench.

1. Loads the trained checkpoint into BOTH model.py (original, no cache) and model_kv.py (with cache).
2. VERIFY: checks they produce exactly the same text and (almost) the same logits.
   No timing happens if this fails: a fast wrong answer is worthless.
3. MEASURE: times both versions for several prompt lengths, plus prefill and decode separately.

Run from the week-1 folder:
    uv run python kv_bench.py                # GPU
    uv run python kv_bench.py --device=cpu   # CPU, for comparison
"""
import argparse
import os
import pickle
import statistics
import time

import torch

import model as ref_lib      # nanoGPT original, untouched -> the reference
import model_kv as kv_lib    # our version with the KV cache

parser = argparse.ArgumentParser()
parser.add_argument('--device', default='cuda')
parser.add_argument('--out_dir', default='out-shakespeare-char')
parser.add_argument('--new_tokens', type=int, default=64, help='tokens generated per timed run')
parser.add_argument('--warmup', type=int, default=3, help='untimed runs before measuring')
parser.add_argument('--repeats', type=int, default=5, help='timed runs; we report the median')
args = parser.parse_args()

device = args.device
torch.manual_seed(1337)
torch.set_grad_enabled(False)                 # inference only: don't track gradients
torch.backends.cuda.matmul.allow_tf32 = False  # full float32 math, so the comparison is exact-ish


# ---------------------------------------------------------------- loading
def load(lib):
    """Build a GPT from `lib` (model or model_kv) and load the trained weights into it."""
    ckpt = torch.load(os.path.join(args.out_dir, 'ckpt.pt'), map_location=device)
    model = lib.GPT(lib.GPTConfig(**ckpt['model_args']))
    # torch.compile adds '_orig_mod.' in front of every weight name; strip it (same as sample.py)
    state = {k.removeprefix('_orig_mod.'): v for k, v in ckpt['model'].items()}
    model.load_state_dict(state)
    return model.eval().to(device)


ref = load(ref_lib)
kv = load(kv_lib)

with open('data/shakespeare_char/meta.pkl', 'rb') as f:
    meta = pickle.load(f)
stoi, itos = meta['stoi'], meta['itos']
with open('data/shakespeare_char/input.txt', encoding='utf-8') as f:
    text = f.read()


def make_prompt(n_chars):
    """First n_chars of Shakespeare as a (1, n_chars) tensor of token ids."""
    return torch.tensor([[stoi[c] for c in text[:n_chars]]], dtype=torch.long, device=device)


def decode(ids):
    return ''.join(itos[i] for i in ids)


# ---------------------------------------------------------------- timing helpers
def sync():
    """GPU work is asynchronous: wait until it is really finished before reading the clock."""
    if device.startswith('cuda'):
        torch.cuda.synchronize()


def time_ms(fn):
    """Run fn a few times untimed (warmup), then time it `repeats` times. Returns (median, min, max) in ms."""
    for _ in range(args.warmup):
        fn()
    times = []
    for _ in range(args.repeats):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), min(times), max(times)


# ---------------------------------------------------------------- 1. verify
def verify(prompt_len=50, new_tokens=150, atol=1e-3):
    """
    Greedy decoding (top_k=1 = always pick the most likely token) removes randomness,
    so both versions MUST produce the same characters.
    We also compare the raw logits (the model's scores per character) at every step.
    """
    x = make_prompt(prompt_len)
    out_ref = ref.generate(x, new_tokens, top_k=1)
    out_kv = kv.generate_kv(x, new_tokens, top_k=1)

    # step-by-step logits comparison
    max_diff = 0.0
    seq = x
    logits_kv, caches = kv.forward_with_cache(x)          # prefill
    for i in range(new_tokens):
        logits_ref, _ = ref(seq)                           # reference: recompute everything
        max_diff = max(max_diff, (logits_ref - logits_kv).abs().max().item())
        nxt = logits_kv[:, -1, :].argmax(dim=-1, keepdim=True)
        seq = torch.cat((seq, nxt), dim=1)
        if i < new_tokens - 1:
            logits_kv, caches = kv.forward_with_cache(nxt, caches)  # decode

    same_text = torch.equal(out_ref, out_kv)
    print(f"Same generated text:     {same_text}")
    print(f"Largest logits difference: {max_diff:.2e} (allowed {atol:.0e})")
    print("Sample (KV-cache version):")
    print("  " + decode(out_kv[0].tolist()).replace('\n', '\n  '))
    if not same_text or max_diff > atol:
        raise SystemExit("VERIFY FAILED: the KV-cache version disagrees with the original. Not timing.")
    print("VERIFY PASSED\n")


# ---------------------------------------------------------------- 2. measure
def measure():
    n = args.new_tokens
    lengths = [L for L in (8, 32, 64, 128, 192) if L + n <= ref.config.block_size]
    rows = []
    for L in lengths:
        x = make_prompt(L)

        # whole generation, both versions
        t_ref = time_ms(lambda: ref.generate(x, n, top_k=1))
        t_kv = time_ms(lambda: kv.generate_kv(x, n, top_k=1))

        # prefill alone: one pass over the prompt
        t_prefill = time_ms(lambda: kv.forward_with_cache(x))

        # decode alone: start from a ready-made cache, then n-1 single-token steps
        logits0, caches0 = kv.forward_with_cache(x)
        first = kv.sample_next(logits0, top_k=1)

        def decode_only():
            tok, caches = first, caches0
            for _ in range(n - 1):
                logits, caches = kv.forward_with_cache(tok, caches)
                tok = kv.sample_next(logits, top_k=1)

        t_decode = time_ms(decode_only)
        rows.append((L, t_ref, t_kv, t_prefill, t_decode))

    def per_tok(t, k):  # (median, min, max) total ms -> "median (min-max)" ms per token
        return f"{t[0] / k:.2f} ({t[1] / k:.2f}-{t[2] / k:.2f})"

    print(f"Generating {n} tokens per run, warmup {args.warmup}, median of {args.repeats} repeats, "
          f"(min-max) in brackets.\n")
    print("| Prompt | No cache ms/token | KV cache ms/token | Speedup | Prefill ms | Decode ms/token |")
    print("|---|---|---|---|---|---|")
    for L, t_ref, t_kv, t_prefill, t_decode in rows:
        print(f"| {L} | {per_tok(t_ref, n)} | {per_tok(t_kv, n)} | {t_ref[0] / t_kv[0]:.2f}x "
              f"| {t_prefill[0]:.2f} | {per_tok(t_decode, n - 1)} |")


if __name__ == '__main__':
    name = torch.cuda.get_device_name() if device.startswith('cuda') else 'CPU'
    print(f"\nDevice: {name} | torch {torch.__version__} | float32, no torch.compile\n")
    verify()
    measure()
