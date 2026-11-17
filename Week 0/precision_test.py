import torch, time
N, R = 8192, 50

def bench(name, a, fn):
    fn(a, a); torch.cuda.synchronize()          # warm-up run, not timed
    t = time.perf_counter()
    for _ in range(R): fn(a, a)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    mb = a.element_size() * a.numel() / 1e6
    print(f"{name:9s} {mb:5.0f} MB  {R * 2 * N**3 / dt / 1e12:6.1f} T(FL)OPS")

for name, dt in [("float32", torch.float32), ("bfloat16", torch.bfloat16), ("float16", torch.float16)]:
    bench(name, torch.randn(N, N, device="cuda", dtype=dt), torch.matmul)

torch.backends.cuda.matmul.allow_tf32 = True     # let FP32 use tensor cores
bench("tf32", torch.randn(N, N, device="cuda"), torch.matmul)

a = torch.randint(-128, 127, (N, N), device="cuda", dtype=torch.int8)
bench("int8", a, torch._int_mm)                  # int8 in, int32 out