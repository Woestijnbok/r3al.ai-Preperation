import torch, time
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(50): a @ a
torch.cuda.synchronize()
dt = time.perf_counter() - t
print(f"{50 * 2 * 8192**3 / dt / 1e12:.1f} TFLOPS")