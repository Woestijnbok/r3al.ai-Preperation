## Week 3: GPU profiling and kernels

### Plan

* Read primer chapters 2 & 5
* CUDA basics
* Use Trion to write kernels using python
* Use Triton to write a fused kernel
* Use Nsight Systems to profile multiple kernels to see which takes the most time or is used the most
* Use NSight Compute to look at one kernel in depth

### What I learned

* Arithmic intensity is compute ability in FLOPs / bytes describes the work load, ridge point is the best case FLOP/s / bandwith it describes the GPU when your above it your compute bound and below it your memory bound
* During decode you write one token at a time and for each you read all the weight/paramets just for one token each time. That's why it's a good practice to handle multiple users/requests at the same time since you read all the weight/parameters once and reuse them for the other requests aswell. The actual FLOP/s you perform for on request with those weight are very limited that's why we are not compute bound. And as mentioned before we can easily handle more requests at the same time during decode until a certain points: ridge points is reached, KV Cache becomes to big since it's needed for each requests seperatly, prefill interference.
* Prefill interference is the concept where each model handles step by step so it waits for a whole step to finish it could be that during that step we are handling 32 tokens in decode and 6000(long document) in prefill and thus most of the time will be on prefill and not decode this makes the ITL spike. A fix to this is chuncked prefill for example max 300 tokens can be handled in total(decode + prefill with priority on decode tokens) per step and the rest of the tokens will come in other batches of max 300 tokens this trades ITL at the cost of TTFT because prefill is handled in multiple steps.
* A long document(bigger request) reaches it's limit faster than a chat (smaller request) since it has more tokens and thus a bigger kv cache.
* To calculate the 1 request for each decode or 1 batch decode speed in tokens/second you do bandwitch in GB/s / weights in GB = decode speed in tokens/s. This is upper bound aka best case scenario and never in practive because more goes i.e. KV Cache reads, kernel launches in practice you usually hit aroud 60-80% of this.
* Gaps between kernel(calculation request) launches in a profiler are mostly launch overhead like for instance the CPU sending the requests you can avoid this by making the GPU and CPU work asynchorinezed, via CUDA Graphs which bundle multiple kernel requests, Fusing kernels. Main lesson to take here is that when the profiler shows most of the time is those gaps optimizing the kernels won't do much.
* Serving engine i.e. vLLM, SGLang, llama.cpp, ... is a software that runs a given model for many users effectivly, Configuration holds different parameters like model, model version, flags, kv cache size and more. The server we created in week 2 runs this serving engine with the configuration and listens on port 8000 for requests.
* Inside most serving engines are API frontend (in our case HTTP comatible OpenAI endpoint), Sheduler which decides what goes into each step, KV Cache manager, Model execteror, Sampler picks the output tokens based on logits
* CUDA graphs and Kernel fusion both save CPU launch overhead but kernel fusion also save memory trafic since mutliple kernerls are fused into one the intermediate resuts stay in the registers and never make the round trip to VRAM.
* SM stands for Streaming Multiprocessor it's a compute unit can hold up towards 48 warps which is a subgroep of 32 threads, a block is a workgroup that runs on one SM. A kernel is one function run by many threads.
* Registers are fastest memory places can be seen only by one thread, shared memory L1 cache is second fastest can only be seen by one block, L2 Cache is third fastest and can be seen by all SMs. Finaly gobal memory VRAM is slowest than the other but can be seen by everyone. Main reason for the difference in speed is that VRAM is DRAM type while the other are SRAM type.
* The whole though process behind kernel optimization is trying to avoid touching the VRAM as much as possbile and work the the registers mostly or shared caches.
* Reading continous data on VRAM is way more effective thand jumping around ofcourse.
* While warps try wait for VRAM the gpu can switch to other warp requests this can hide latency. Occupancy = warps / maximum warps.
* Triton is one level higher than cuda, its a python library where you can write kernels in python it's less complex and easier to read than a cuda kernel. It also has it's own compiler.
* latency hiding is the concept in which a certain warp is waiting for a memory action and while it waits the SM activates another warp, in simple terms in does someting else while waiting for something.
* Occupancy is the term that showcases the difference between how many warps are loaden on a SM versus the actual theoretical maximum. The higher this is the more warps we have that could be switched to when other warps are waiting for VRAM
* When rewriting kernels make sure when you test they still have the same output to work with predefined tolerances since floating points always have small difference based on order and more.
* When rewriting kernels make sure when you test they still have the same output to work with predefined tolerances since floating points always have small difference based on order and more.
* When using a profiler like nsight systems don't measure time since adding profilers adds overhead this is only used to see were the time goes not how fast that's were your harness comes in.
* DRAM% is used to reflect how busy the memory is, Compute% how busy the math units are
* Could be a kernel moves a lot of bytes but doesn't fully use all of them so it can waste memory trips
* Counters are counting circuits in a GPU that measure certain events like bytes read and write, and much more.
* DRAM is a type of memory like DDR4 and GDDR6 (VRAM).
* CUDA is NVIDEA's platform to write code that runs on GPU exposes an API so you can call from CPU executions and libraries with pre written kernels.

### Open Questions

* What is really going on in NSight Compute

### What went wrong

* Nsight systems only recorded the CPU side calls and not GPU side.
* MAKE SURE TO TEST DAY 1 OF THE TRAIL THAT NSIGHT WORKS ON THE SERVER
* Hard to work with Nsight Compute don't really understand the program yet alot going on.

### AI Use

* Wrote all scripts and heavily documented them
* Used to explain terms that were of importance or came up multiple times