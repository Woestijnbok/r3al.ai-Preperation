## Week 0 Reflection

### Done
- Installed WSL, git, pytorch, cude, uv.
- hello_gpu.py confirmed CUDA works on my RTX 3060 (12 GB).
- precision_test.py shows the different TFLOPS per numeric format
- environment_information.py prints the different versions of hard and software

### What I learned
- Timing the GPU work without synchronizing the CPU would only time the CPU queueing time since GPU work is asynchronous (torch.cuda.synchronize()).
- You should always do a warmup run before measuring any times you could be paying first time costs should run multiple warm up runs until timings stabilize.
- You can have smaller numeric formats but that doesn't necesarly mean faster compute time since this only saves VRAM and will mostly help with memory bound issues. Could help compute time if the kernels of the GPU support them and use them faster.
- Compute bound happens when the calculations are the slow part (kernels) and memory bound happens when the data from the VRAM isn't transported fast enough bandwidth of the GPU. Which one is hit first is decied by arithmic intensity = FLOP's / bytes moved from memory
- nvidia-smi is used to monitor the GPU not profile it.

### Open questions / next
- Why is int8 so slow maybe something to do with the kernel being used.
- Repeat runs 3x to see the spread before trusting small differences.

### AI tool use
- Used Claude for mainly everthing this week trying to find a workflow that's both fast and accurate can't just 100% trust claude, should find a fast and realible way to also learn instead of copy-paste and trust Claude.

### What went wrong
- Had a lot of trouble understanding all the different installs and what actually does what and why i need it probaly spend more time on Week 0 preperations than anticipated.
- As mentioned before Claude code is really usefull and speeds things up but can be dangerous in regards to actually understanding concepts properly.
- Still need wrap my head around more AI concepts and terms.
