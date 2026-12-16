# Lab 6: Metrics Harness and Goodput

**Code:** [metrics.py](metrics.py) · [sweep.py](sweep.py) · [test_harness.py](test_harness.py) · [test_goodput.py](test_goodput.py) · [kaggle_t4.ipynb](kaggle_t4.ipynb)

## Goal

Lab 5 built a continuous batching scheduler and judged it by throughput and a few latency numbers. But throughput only tells you how busy the GPU is. It doesn't tell you if anyone got a good answer. A server can push out tokens at full speed while every user waits 30 seconds for the first one.

This lab does two things:

1. **Builds a measurement harness** that timestamps every token of every request, without changing a single line of the Lab 5 scheduler.
2. **Measures goodput:** tokens per second counting only the requests that met an SLA (a promise like "first token within 200 ms"). Then it raises the traffic until the GPU is overloaded and watches throughput and goodput split apart.

## How the harness works

The scheduler from Lab 5 calls three functions: `prefill_one` (start a new request), `decode_step` (one token for everyone) and `evict` (remove finished requests). It looks them up in its module every time it calls them, so the harness swaps in timed versions and puts the originals back when the run ends:

| Wrapped function | What gets recorded |
|---|---|
| `prefill_one` | when the request left the queue, then the time of its first token |
| `decode_step` | one timestamp for every request in the batch (they all get their token at the same moment) |
| `evict` | when each finished request left the batch |

Each request gets a `Trace` with its arrival time, prefill start, one timestamp per token, and finish time. Everything else is worked out from those timestamps afterwards.

Two details matter:

* **The GPU runs ahead of Python.** The wrappers wait for the GPU (`sync`) before reading the clock, or a token would be stamped before it actually exists.
* **The wrappers come off in a `finally`**, so a crash never leaves Lab 5 patched.

## Setup

| | |
|---|---|
| Model | GPT-2 small (124M params), FP32, greedy decoding with a KV cache |
| Hardware | Apple M1 (MacBook Air, 8 core GPU, MPS) and NVIDIA T4 (Kaggle, CUDA) |
| Libraries | torch 2.14.1, transformers 5.20.2 (Mac) |
| Scheduler | Lab 5's continuous batching, imported as is, 16 slots |
| Requests | Lab 5's traffic: Poisson arrivals, prompts of 4 to 39 tokens, output lengths 100 ± 80 tokens |
| Single run | 40 requests at 8 req/s, the same load as Lab 5 |
| Rate sweep | 20 s of arrivals at each rate: 4 to 40 req/s on the T4, 1 to 12 req/s on the M1. One run per rate |

### What gets measured

| Metric | Meaning |
|---|---|
| **TTFT** | arrival to first token. Split into **queue** (waiting for a slot) and **prefill** (its own prompt) |
| **TPOT** | a request's average gap between tokens after the first |
| **gap** | every single gap between two tokens, from every request |
| **max gap** | the worst gap each request saw |
| **throughput** | all tokens / run time |
| **goodput** | tokens from requests that met the SLA / run time |

Latency is always reported as **p50, p95 and p99**, never as a mean. A mean hides the slow tail, and the tail is exactly what an SLA is about. p50 is the typical request, p99 is the unlucky one.

## Step 1: The harness doesn't change anything

A measurement tool that changes what it measures is useless, so [test_harness.py](test_harness.py) checks three things on the Lab 5 load:

| Check | M1 | T4 |
|---|---|---|
| Traces in order and matching Lab 5's own `t_first` and `t_done` | within 1 ms | within 1 ms |
| Every token stamped (40 prefills + 3,960 decode tokens) | 4,000 / 4,000 | 4,000 / 4,000 |
| Same tokens with and without the wrappers | 40 / 40 | 40 / 40 |
| Median decode step, plain vs with wrappers | 43.45 vs 40.49 ms | 11.51 vs 11.44 ms |

The wrappers cost nothing you can measure. The "faster with wrappers" numbers are just run to run noise, which is much bigger on the M1 ([T4 output](results/test_harness_T4.txt)).

## Step 2: One run at the Lab 5 load

The same 40 requests at 8 req/s as Lab 5, now with every token stamped ([T4 numbers](results/traces_cuda.csv), [M1 numbers](results/traces_mps.csv)):

| ms | T4 p50 | T4 p95 | T4 p99 | M1 p50 | M1 p95 | M1 p99 |
|---|---|---|---|---|---|---|
| TTFT | 17.5 | 22.4 | 26.2 | 1,356 | 2,136 | 2,272 |
| queue | 6.6 | 11.2 | 14.4 | 1,339 | 2,121 | 2,256 |
| prefill | 11.3 | 12.3 | 12.6 | 17.2 | 29.6 | 32.0 |
| TPOT | 12.7 | 13.5 | 13.7 | 40.9 | 53.4 | 54.4 |
| gap | 11.9 | 24.0 | 26.3 | 34.5 | 90.4 | 99.4 |
| max gap | 26.4 | 37.1 | 37.1 | 112.4 | 122.5 | 122.5 |

**Reading it:**

* **Splitting TTFT shows where the wait comes from.** On the T4, TTFT is mostly the prefill itself (11 of 17.5 ms). On the M1, 99% of TTFT is waiting in the queue. The M1 can't keep up with 8 req/s, the T4 can.
* **TPOT hides the stalls.** On the T4, p99 TPOT is 13.7 ms, so every request streams smoothly on average. But p95 of the single gaps is 24 ms, and the typical request's worst gap is 26 ms, about twice a normal step. That's a decode step that had to wait for someone else's prefill (Lab 5 found the same thing). Averaging the gaps per request makes those stalls disappear, which is why the harness keeps every gap.

## Step 3: Pick an SLA

The SLA is checked **per request**: a request passes only if its own TTFT and its own TPOT are both under the limits. A request with one token has no TPOT, so only its TTFT counts. If at least 95% of requests pass, the run also meets the "p95" version of the SLA.

The numbers come from the T4 sweep at 8 req/s, the busiest rate where the T4 still keeps up easily:

| | measured at 8 req/s | SLA | why |
|---|---|---|---|
| TTFT | worst 95 ms, p99 73 ms | **200 ms** | about 2× the worst case. Short bursts fit, a queue that keeps growing doesn't |
| TPOT | p95 13.6 ms | **25 ms** | about 2× the normal gap, and still 40 tokens per second, much faster than anyone reads |

The M1 can't meet this SLA at all (its TPOT is about 41 ms even when it isn't busy), so the M1 sweep uses TTFT < 200 ms and TPOT < 50 ms. That's only there to test the code locally. The real numbers come from the T4.

### Which window to measure over

Goodput is tokens divided by time, so it matters which stretch of time counts:

* **Every rate gets the same 20 s of arrivals**, not the same number of requests. With a fixed 200 requests, 40 req/s would only last 5 s and wouldn't have time to build a real queue.
* **The first 2 s are left out.** The first requests find an empty GPU and pass even when the GPU is about to be overloaded.
* **The window runs to the very end, including the drain** after the last arrival. My first plan was to stop at the last arrival, but on the M1 run that hid most of the failures: the requests that fail are the ones stuck in the queue, and they get served after arrivals stop. Only 9% of their tokens came out before the last arrival, against 60% for the requests that passed. Cutting the drain pushed goodput from 74% to 95% of throughput.

## Step 4: Sweep the request rate

![Throughput vs goodput as the request rate goes up, T4](results/rate_sweep_cuda.png)

| rate (req/s) | offered (tok/s) | throughput (tok/s) | goodput (tok/s) | pass | TTFT p50 / p95 / p99 (ms) | TPOT p50 / p95 / p99 (ms) |
|---|---|---|---|---|---|---|
| 4 | 400 | 359 | 359 | 100% | 17 / 22 / 31 | 12.1 / 12.8 / 13.0 |
| **8** | 800 | 701 | **701** | **100%** | 18 / 27 / 73 | 12.7 / 13.6 / 14.6 |
| 10 | 1,000 | 908 | 727 | 79% | 20 / 440 / 575 | 13.2 / 14.0 / 14.5 |
| 12 | 1,200 | 1,058 | 447 | 40% | 525 / 1,555 / 1,804 | 13.2 / 14.0 / 14.4 |
| 13 | 1,300 | 1,079 | 398 | 36% | 362 / 2,098 / 2,284 | 13.5 / 14.5 / 14.8 |
| 14 | 1,400 | 1,106 | 125 | 9% | 1,167 / 3,160 / 3,349 | 13.7 / 14.5 / 14.8 |
| 15 | 1,500 | 1,104 | 88 | 6% | 1,817 / 4,893 / 5,489 | 13.9 / 15.1 / 15.7 |
| 16 | 1,600 | 1,133 | 93 | 5% | 3,269 / 5,935 / 6,440 | 13.8 / 14.9 / 15.8 |
| 20 | 2,000 | 1,126 | 22 | 1% | 6,744 / 12,931 / 13,191 | 13.7 / 14.6 / 15.4 |
| 28 | 2,800 | 1,140 | 7 | 0% | 14,262 / 25,287 / 26,871 | 13.8 / 14.8 / 15.4 |
| 40 | 4,000 | 1,148 | 2 | 0% | 26,096 / 46,712 / 48,634 | 13.8 / 14.7 / 15.3 |

"Offered" is what the traffic asks for: rate × 100 tokens.

**Reading it:**

* **Below about 8 req/s, goodput equals throughput.** The T4 keeps up, nobody waits, everyone passes.
* **Throughput climbs, then flattens at about 1,130 tok/s.** That's all the T4 can do with 16 slots. More traffic past that point doesn't add any tokens per second.
* **Goodput peaks at 10 req/s, then collapses.** Once requests come in faster than the T4 can finish them, the queue keeps growing and TTFT goes from milliseconds to seconds. At 40 req/s the T4 is still producing 1,148 tok/s, but only 2 tok/s of that reaches someone in time. **Throughput alone would say the server is doing great.**
* **The SLA breaks before the GPU is full.** At 10 req/s the T4 is at about 88% of its limit, and the first 12 s are fine (worst TTFT 33 ms). Then a burst of arrivals builds a queue and TTFT jumps to about 600 ms. Random traffic doesn't arrive evenly, so a server needs headroom.
* **Every failure is a TTFT failure.** TPOT stays between 12 and 16 ms at every rate, far under 25 ms. The batch is capped at 16, so once it's full a running request's step time doesn't change. All the extra traffic piles up in the queue instead.

### The sweet spot

There are two ways to pick the best rate:

| | rate | goodput | requests that pass |
|---|---|---|---|
| Goodput peak (most good tokens) | 10 req/s | 727 tok/s | 79% |
| **Busiest rate that meets the p95 SLA** | **8 req/s** | **701 tok/s** | **100%** |

The peak gets 4% more goodput, but 1 in 5 users misses the SLA there. So the honest operating point is **8 req/s**, which is what [sweep.py](sweep.py) marks with the dotted line.

### How much the SLA choice matters

Picking a new SLA doesn't need a rerun, since the saved traces can be scored again (`--ttft` and `--tpot`):

| TTFT limit | TPOT limit | sweet spot | goodput there |
|---|---|---|---|
| 100 ms | 25 ms | 8 req/s | 701 tok/s |
| 200 ms | 25 ms | 8 req/s | 701 tok/s |
| 500 ms | 25 ms | 10 req/s | 891 tok/s |
| 200 ms | 15 ms | 8 req/s | 700 tok/s |

A looser TTFT limit moves the sweet spot up, because it allows more queueing. The TPOT limit barely matters on this setup, for the batch cap reason above.

### On the M1

![Throughput vs goodput as the request rate goes up, M1](results/rate_sweep_mps.png)

Same shape, smaller numbers. With TTFT < 200 ms and TPOT < 50 ms, goodput peaks at 2 req/s (131 tok/s, 92% pass), and the busiest rate that meets the p95 SLA is 1 req/s (69 tok/s). Throughput tops out at about 250 tok/s while goodput falls to 0 by 12 req/s. Unlike the T4, TPOT does get worse with load on the M1 (p95 from 48 to 111 ms), because a prefill takes a much bigger bite out of each step there.

## Takeaways

* **Throughput measures the GPU, goodput measures the users.** Past the T4's limit, throughput stays flat at about 1,130 tok/s while goodput drops to nearly zero. Looking only at throughput, the overloaded server looks as good as the healthy one.
* **The best place to run is below full capacity.** The T4 can do about 11 req/s of this traffic, but it only meets the SLA up to about 8 req/s. The 25% headroom absorbs random bursts.
* **Overload doesn't settle, it keeps getting worse.** When requests come in faster than they finish, the queue grows for as long as the traffic lasts. TTFT at 40 req/s is 47 s after 20 s of traffic and would keep climbing with a longer run.
* **Keep every gap, not just the average.** TPOT per request looked perfectly smooth on the T4 while single gaps showed prefill stalls twice as long as a normal step.
* **Percentiles, not means.** The difference between p50 and p99 TTFT at 10 req/s is 20 ms vs 575 ms. A mean would land somewhere in between and describe nobody.
* **The SLA is a choice, and it moves the answer.** Going from 200 to 500 ms TTFT moves the sweet spot from 8 to 10 req/s. Real servers pick the SLA first and then size the hardware to meet it.

## Caveats

* **M1 timings are noisy.** The M1 sweep topped out around 250 tok/s against 340 to 400 in Lab 5, and the harness test ran slower than usual too. The fanless MacBook Air was probably throttling. The M1 runs are good for checking the code, not for exact numbers.
* **One run per rate.** T4 timings are steady, but the traffic is random, so rates next to each other can swap places. For example p50 TTFT is 525 ms at 12 req/s but 362 ms at 13 req/s.
* **Every rate sees the same burst pattern.** The arrival times come from the same random seed, so a higher rate is the same pattern squeezed into less time. The burst that breaks 10 req/s at about 12 s into the run is that pattern.
* **The rates were picked around the wrong guess.** Lab 5 made the T4 look like 1,300 tok/s, so the rates are packed around 13 req/s. The real limit is about 1,130 tok/s, and there's no point between 8 and 10 req/s, where the sweet spot really is. A short rerun at 9 and 11 req/s would pin it down better.
* **Throughput is a bit below the offered load at light load** (359 vs 400 tok/s at 4 req/s). That's not the GPU falling behind: the last long requests finish alone after arrivals stop, which stretches the run time. Goodput is stretched the same way, so the comparison between the two still holds.
* **TPOT is an average per request.** One long stall in an otherwise quick request can still pass. [test_goodput.py](test_goodput.py) has a request like that on purpose (23 ms average with a 50 ms stall). The `gap` and `max gap` rows are there to catch what TPOT misses.
* **Batch size wasn't swept.** With a bigger batch each step would take longer, so TPOT would start to matter for the SLA. That's a good next experiment.

## Run

```bash
python test_harness.py      # the harness doesn't change Lab 5: traces, tokens and overhead
python test_goodput.py      # SLA check and goodput on small made up requests (no GPU needed)
python metrics.py           # one run at the Lab 5 load, save results/traces_<device>.json and .csv
python sweep.py             # sweep the rate, save results/rate_sweep_<device>.json and .png
python sweep.py --plot-only results/rate_sweep_cuda.json               # redraw from saved traces
python sweep.py --plot-only results/rate_sweep_cuda.json --ttft 500    # another SLA, saved as its own png
```

The sweep takes about 6 minutes on either GPU, most of it in the overloaded rates, which have a long queue to drain. Don't run two at once: they share the GPU and both results come out wrong.

**On Kaggle (T4):** import [kaggle_t4.ipynb](kaggle_t4.ipynb), turn on the GPU T4 and internet, and run all. It writes Lab 5's scheduler and the Lab 6 files itself, runs the harness test, the single run and the sweep, and zips the results. If you change the code, the notebook's copies have to be updated too.
