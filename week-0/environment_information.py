import torch, subprocess, json, platform
q = "driver_version,name,memory.total,clocks.sm,clocks.max.sm,power.limit"
smi = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
info = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "nvidia_smi": dict(zip(q.split(","), [s.strip() for s in smi.split(",")])),
}
print(json.dumps(info, indent=2))