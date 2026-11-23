## Week 2: Mini version of the Phase 1 harness

### Plan

* Read primer chapters 3 and 6
* Make a server that loads a model on my PC serve.sh
* Make a script that sends requests to this server using API HTTP calls = loadgen.py and notes down the timestamps
* Make a script that uses those timestamps and calculates the metrics
* make a sweep script that sweep.py that runs the loadgen multiple times with different arguments to find the cmax
* finally make a bootstrap confidence interval to check the quality difference of different models bootstrap.py

### What I learned
* The server startup (how long before ready to receive first request) can be cold when no previous compiled version where found or warm when it does
* A server which has handled many requests may be faster / hotter than one who has done none due to memory allocation and more
* KV-Cache can be different when Free VRAM is different aka different apps running so pin this make sure to freeze kv cache size and ping free vram
* Prefix cache hit's make the it seem faster than is actually happen make sure every prompt has a unique prefix to avoid this mainly decreases TTFT due to prefill.
* The shared prefix here is hidden and comes from the Qwen model on the server.
* When the model is downloaded it stores a config file with sampling settings implcitly make sure to send your sampling setting with every request to ignore this implcitly generated file.
* I made a Python script that simulates N users sending M requests in total in a closed loop (each user sends its next request as soon as the previous one finishes). For every request it saves raw timestamps (send, each token's arrival, end) and token counts, including failed requests. Each run also saves a manifest with the frozen settings, versions, git commit and GPU state, so the run can be repeated.
* If you store the raw data from simulated requests/users seperatly as the actual metric calculation you can change the metrics calculation without needing to run the tests again
* Decode rate is the speed it takes from when the first token appears to till last without the prefill aka the initial request handling / queueing
* ITL time between tokens
* TTFT time before we get first token includes prefill
* Completion latency is the whole time of the whole request = prefill + decode
* SLO is just a term for targets aka when something failed or is good enough
* Sometimes like for speeds you don't want the 95% percentile but the 5% percentile to ensure things like speeds
* Percentiles don't hide edge cases like averages do
* Sweeping script that runs the load script (user and request simulator) on the server with the model on for different concurrent users to find the Cmax the highest possible active user that still achieve all the SLO targets in all measured repeats not including warmups
* Don't take averages if the test for 16 passed and 32 users failed the cmax is not around 24 instead go find out
* During Decode you can almost always handle more users up until a certain point since we are memory bound here and not compute bound => token per token per user
* Confidence interval is the range in which the difference between two models A & B in there quality score average. You will have x tasks and y task sets made up from x tasks could include duplicates. Then run those y task sets and get a measure the score / quality average difference than those y average differnces we remove both the upper and lower 2.5 percentile so we have the 95th percentile ove*r than the interval becomes the [lowest avg dufferince, highest avg difference]
* Paired will always run the same task sets on both A and B unlike unpaired this is to avoid taks difficulty noise could be A got easier tasks. And also compare the difference with the same task set.
* When writing this test harness you should always test your results on other test harnesses out there, the metric should be around 5% of each other if not could be because of differences explain it then if not probably bugs
* Cross testing the test harness will give you evidence not proof could still be a bug in both harnesses that we don't know about
### Open Questions

* How would the open loop load differ from the open loop in metrics?
* How to check if the python client is the bottleneck?

### What went wrong

* Tried to explicitly avoid prefix cache hit but the Qwen text prompt has a implicity prefix so added my own unique prefix for each requests

### AI Use

* Claude Code wrote all code and commented it so i could understand, i read the comments were needed but mainly asked for explenations after every script was written.