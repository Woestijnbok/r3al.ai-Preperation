## Week 2 Reflection

### Plan
- Read primer chapters 3 and 6.
- Open a server serve.sh that loads a model on my PC.
- Make a script loadgen.py that sends requests to this server using API HTTP calls, should also note down the timestamps.
- Make a script metrics.py that uses those timestamps and calculates the metrics.
- make a script sweep.py that runs the loadgen.py script multiple times with different arguments and flags to find the CMax.
- finally make a bootstrap script bootstrap.py that generates a confidence interval to check the quality difference of different model configurations.

### What I learned
- The server startup (how long before ready to receive first request) can be cold when no previous compiled version where found or warm when it does. So make sure to warm the server up before doing any measurements.
- A server which has handled many requests may be faster / hotter than one who has done none due to memory allocation and other factors.
- KV-Cache can be different when Free VRAM is different aka different apps running so to make this sure freeze the kv cache size and ping free vram.
- Prefix KV-Cache happen when prompts share initial tokens that way the second prompt can share some of the already calculated KV-Cache of the previous prompt. Prefix KV-Cache hits mainly decreases TTFT since it mostly happens during prefill, and thus should be avoided when taking metrics are explicitly mentioned. With paged attention you could really share this KV-Cache block using the virtual table with the old attention you would copy paste the shared KV-Cache piece.
- The shared prefix here is implicitly passed here and comes from the Qwen model install chat model template.
- When the model is downloaded it stores a config file with sampling settings implcitly make sure to send your sampling setting with every request to ignore this implcitly sampling setting file.
- If you store the raw data from simulated requests/users seperatly as the actual metric calculation you can change the metrics calculation without needing to run the tests again
- Decode rate is the speed it takes from when the first token appears until the last token is generated so not including the prefill phase.
- ITL time it takes to generate a new token, time between tokens.
- TTFT time before we get first token this is the prefill phase.
- Completion latency is the time of the whole request so prefill + decode.
- SLO is just a term for targets aka when something failed or is good enough.
- Sometimes like for speeds you don't want the 95% percentile but the 5% percentile to ensure. i.e. things like speeds mainly measure like this.
- Percentiles don't hide edge cases like averages do so, that's why the SLO targets are in percentiles.
- I made a load script that simulates N users sending M requests in total in a closed loop (each user sends its next request as soon as the previous one finishes). For every request it saves raw timestamps (send, each token's arrival, end) and token counts, including failed requests. Each run also saves a manifest with the frozen settings, versions, git commit and GPU state, so the run can be repeated.
- The Sweeping script runs the load script (user and request simulator) on the server with the model for different concurrent users to find the CMax, the highest possible active user that still achieve all SLO targets in all measured repeats not including warmup repeats which are needed.
- Don't take averages if the test for 16 passed and 32 users failed the cmax is not around 24 instead go find out.
- During Decode you can almost always handle more users up until a certain point since we are memory bound here and not compute bound.
- Confidence interval is the range of certainty regarding the quality difference of two models. You will make up x tasks. Then run those x tasks on both model A and B and measure the score difference for all those x tasks.
- Pairing in regards of confidence interval is making sure when a comparing the results of a tasks between model A and B we are comparing on the result of the same task so the noise of having a easier task is avoided.
- Bootstrap is a method to get a confidence interval it solves the problem of not having enough tasks to fully verify the results. Here you take the all the x differences from the x task and make y task sets that pick out of your x differences and allow it to repick differences multiple times or never, this fakes having more task results. Now you have y averages from all those y differences sets, finnaly you drop the top and bottom 2.5% to get the middle 95% percentile. Then you have [lowest_avg, highest_avg] which is the confidence interval.
- Paired will always run the same task sets on both A and B unlike unpaired this is to avoid taks difficulty noise could be A got easier tasks. And also compare the difference with the same task set.
- When writing this test harness you should always test your results on other test harnesses out there, the metric should be around 5% of each other if not could be because of differences explain it then if not probably bugs.
- Cross testing the test harness will give you evidence not proof could still be a bug in both harnesses that we don't know about.

### What went wrong
- The chat template of Qwen has a implicit prefix that makes prefix KV-Cache hits happen.

### AI Use
- Claude Code wrote all code and commented it so i could understand, i read the comments were needed but mainly asked for explenations after every script was written.

### Open Questions
- How would the open loop load differ from the closed loop in metrics?
- How to check if the python client is the bottleneck?