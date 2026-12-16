# LLM Inference Engineering Hands-on Labs

A series of from-scratch experiments into how large language models actually run at inference time: where the time goes, why, and how serving systems make it faster. Each lab measures something on real hardware, explains the result from first principles (memory bandwidth, FLOPs, attention cost), and is written up as a short report.

**Why:** I'm learning how LLM serving works from the ground up. Each lab rebuilds one core piece of a real inference stack (KV cache, batching, scheduling) from scratch and measures it, so I understand why production systems are built the way they are.

**Stack:** Python · PyTorch · Hugging Face Transformers · Apple Silicon GPU (MPS) · NVIDIA T4 (Kaggle) · matplotlib

## Labs

| # | Lab | What I did | Key finding |
|---|-----|------------|-------------|
| 1 | [Prefill vs Decode (no KV cache)](labs/01-prefill-vs-decode/) | Wrote GPT-2's autoregressive generation loop by hand (no model.generate()), timed every forward pass with GPU sync, and compared 39 and 156 token prompts | Without a KV cache, decode slows from ~35 to ~80 ms per token over 200 steps, while a 4× longer prompt costs only 2.75× more prefill |
| 2 | [Roofline: M1 vs T4](labs/02-roofline/) | Measured effective memory bandwidth on an M1 and a T4, derived the arithmetic intensity of GPT-2's [768,768] matmul by hand and in code, drew both rooflines, and placed the Lab 1 timings on the M1 roofline | Decode runs at 0.5 FLOP/byte (FP32), ~90× below the M1's ridge, so it is memory-bound and can use at most ~1% of peak compute |
| 3 | [KV Cache](labs/03-kv-cache/) | Added a KV cache to the hand-written loop (passing past_key_values back each step), timed cached vs uncached decode side by side, and measured the cache size from its tensors and from the formula | Decode stays flat at ~16 ms per token (4.1× faster by token 200), paid for with 72 KB of memory per token (FP32) |
| 4 | [Batching and the Throughput vs Latency Curve](labs/04-throughput-curve/) | Batched B prompts into one KV-cache decode loop (left padding, attention mask, position ids), checked every row against its single-prompt run, then swept B = 1 to 256 and compared the curve with the Lab 2 roofline | Up to B = 8 batching is nearly free (5.5× throughput for 1.5× latency); the knee comes at B ≈ 8 to 16, far before the B ≈ 90 the roofline predicts |
| 5 | [Continuous Batching](labs/05-continuous-scheduler/) | Built an iteration level scheduler around the Lab 4 model that admits, decodes and evicts every step (padding and trimming the KV cache as requests come and go), checked every request against its solo run, then raced it against Lab 4's static batching on the same random traffic while sweeping how uneven the output lengths are, on the M1 and the T4 | With equal lengths they tie; at 100 ± 90 tokens static batching wastes 44% of its slots, and continuous batching gets 1.5× the throughput and 7× faster p90 time to first token (M1) |
| 6 | [Metrics Harness and Goodput](labs/06-metrics-harness/) | Wrapped Lab 5's scheduler to timestamp every token without changing it, reported TTFT and TPOT as p50 / p95 / p99, picked an SLA from the T4's own numbers, then swept the request rate on the T4 and compared throughput with goodput (tokens from requests that met the SLA) | Throughput flattens at ~1,130 tok/s while goodput peaks and collapses to 2 tok/s at 40 req/s; the busiest rate that meets the SLA (TTFT < 200 ms, TPOT < 25 ms) is 8 req/s, 701 tok/s with every request passing |

*More labs coming: GPU profiling, quantization, FlashAttention, speculative decoding* 

## Highlights

### Lab 1: Prefill vs Decode

![Step time per generated token, 39-token prompt](labs/01-prefill-vs-decode/results/step_time_39tok.png)

- **Measured correctly:** synchronized the GPU before stopping each timer (MPS runs asynchronously) and excluded one-time kernel setup with a warm-up pass
- **Checked correctness:** the hand-written decode loop produces the same output as model.generate() with greedy decoding
- **Explained the numbers:** back-of-envelope roofline estimate (~7 ms weight reads at 68 GB/s vs ~15 ms of compute at ~2.6 TFLOPS) to explain why prefill scales sub-linearly
- **Recorded open questions:** an unexplained slowdown at decode step 1, and hypotheses to test with a profiler in later labs

### Lab 2: Roofline

![Roofline for the M1 and the T4, with Lab 1 timings](labs/02-roofline/results/roofline_M1_T4.png)

| | M1 (8-core GPU) | T4 |
|---|---|---|
| Peak FP32 | 2.61 TFLOPS | 8.1 TFLOPS |
| Bandwidth, spec → measured | 68.3 → 57.79 GB/s (85%) | 320 → 231.27 GB/s (72%) |
| Ridge point (measured) | 45.2 FLOP/B | 35.0 FLOP/B |

- **Measured, not guessed:** a 1 GB copy benchmark (median of 5 × 50 copies) gave 72% to 85% of spec bandwidth, after fixing GB vs GiB and allocation-in-the-loop mistakes
- **Derived the intensities:** decode is 0.5 FLOP/byte in FP32 and prefill ~S/2 (the textbook 1 FLOP/byte and ~S assume FP16). Also showed that "~S" breaks down once the activations are bigger than the weights (only 0.43 of it at S = 512)
- **Closed the loop with Lab 1:** a decode step took 35 ms where reading the weights should take 8.6 ms; without a KV cache each "decode" step is really prefill-sized work, and every point sits at 18% to 43% of its roof
- **Two ridges:** in FP32 the T4 becomes compute-bound first, but with FP16 tensor cores (65 TFLOPS) its ridge jumps to ~281 FLOP/B, so S = 128 is compute-bound on the M1 and still memory-bound on the T4

### Lab 3: KV Cache

![Step time per token, no cache vs KV cache](labs/03-kv-cache/results/step_time_cache_vs_no_cache.png)

| | No cache | KV cache |
|---|---|---|
| Decode median | 42.49 ms | 16.08 ms |
| Last step (token 200) | 65.99 ms | 15.97 ms (**4.1×** faster) |
| Whole 200-token generation | ~8.5 s | ~3.2 s |
| Memory cost | none | 72 KB (73,728 B) per token in FP32, 17.5 MB (17,547,264 B) at 238 tokens (39 prompt + 199 generated) |

- **Store instead of recompute:** without a cache, every step recomputes keys and values for all earlier tokens, so step time climbs. With a cache, those are reused and only the new token is processed, so it stays flat.
- **Checked correctness:** the cached and uncached loops generate identical tokens (greedy). The measured cache size (summing the K and V tensor bytes across all 12 layers) matches 2 × L × d_model × bytes to the byte.
- **Explained the 36 KB vs 72 KB gap:** the textbook number assumes FP16. My model runs in FP32, so it's exactly double.
- **Scaled it up:** a 70B-style model with 32 users at 4k context would need ~344 GB of KV cache, more than its 140 GB of weights (~43 GB with grouped-query attention). That's why memory, not compute, limits how many users a GPU can serve.
- **Closing the loop with Lab 2:** the cache made decode faster by removing compute, which leaves it *more* memory-bound (0.5 FLOP/B in FP32). Its 16 ms step reaches ~54% of the memory-bound roof, up from ~25% in Lab 1. Fixing the warm-up to cover both loops also made Lab 1's "slow first decode step" anomaly disappear.

### Lab 4: Batching and the Throughput vs Latency Curve

![Throughput and TPOT vs batch size, with the Lab 2 roofline](labs/04-throughput-curve/results/throughput_and_tpot_vs_batch.png)

| B | TPOT (per user) | Throughput (all users) |
|---|---|---|
| 1 | 13.4 ms | 75 tok/s |
| 16 | 26.7 ms (2.0×) | 599 tok/s (8.0×) |
| 256 | 169.0 ms (12.6×) | 1,515 tok/s (20.3×) |

- **Share the weight read:** decode is memory-bound, so B users can share one pass over the weights. Throughput grows almost as fast as B until the knee.
- **Checked correctness:** padding, masks and position ids fail silently, so each batch row is compared against the same prompt run alone. All 8/8 match, including a 4-token prompt padded to 39.
- **Measured the trade-off:** more users means more total tokens per second but a slower stream for each user. B ≈ 16 to 32 gives 8 to 12× the throughput while keeping TPOT under ~35 ms.
- **Closing the loop with Lab 2:** batching raises decode intensity to B/2 FLOP/B (FP32), so the M1's 45 FLOP/B ridge predicts a knee at B ≈ 90. The measured knee is at B ≈ 8 to 16: each user's KV cache keeps intensity below 34 FLOP/B, and MPS reaches only ~400 GFLOP/s on these small matmuls, which puts the practical ridge at B ≈ 14.

### Lab 5: Continuous Batching

![Static vs continuous batching as output lengths get more uneven, M1](labs/05-continuous-scheduler/results/spread_sweep_mps.png)

| Output lengths | Throughput static / continuous | p90 time to first token | Static slots wasted |
|---|---|---|---|
| all 100 tokens | 388 / 396 tok/s | 2.6 / 1.8 s | 0% |
| 100 ± 50 | 286 / 365 tok/s | 5.5 / 1.5 s | 30% |
| 100 ± 90 | 223 / 337 tok/s (**1.5×**) | 8.5 / 1.2 s (**7×**) | 44% |

- **Schedule every step, not every batch:** each step admits waiting requests into free slots, runs one decode step for everyone, and evicts whoever is done. A short request leaves right away instead of sitting in its slot until the longest one finishes.
- **The padding moves into the KV cache:** requests arrive one at a time, so each one is prefilled alone and its cache is padded on the left to match the batch. When a request leaves, columns that are padding for everyone are trimmed.
- **A fair race:** both schedulers get the same 40 requests, the same arrival times, the same 16 slots and exactly the same 4,000 tokens of work. Only how uneven the lengths are changes. The static side is Lab 4's `run_batched`, imported as is. All 40 requests match their solo run for both.
- **Waiting time is the big win:** static's time to first token climbs with uneven lengths because new requests wait for a whole batch. Continuous stays flat. On the faster T4 (lightly loaded at the same traffic) no request ever waits, while static still makes them wait up to 1.9 s.
- **The cost:** every new request is prefilled on its own and pauses everyone else, so time per token is worse (35 vs 26 ms on the M1). That's the problem chunked prefill solves, and the leftover KV cache padding is the waste PagedAttention removes.

### Lab 6: Metrics Harness and Goodput

![Throughput vs goodput as the request rate goes up, T4](labs/06-metrics-harness/results/rate_sweep_cuda.png)

| Request rate | Throughput | Goodput | Requests that meet the SLA | p95 time to first token |
|---|---|---|---|---|
| 4 req/s | 359 tok/s | 359 tok/s | 100% | 22 ms |
| **8 req/s** | **701 tok/s** | **701 tok/s** | **100%** | 27 ms |
| 10 req/s | 908 tok/s | 727 tok/s | 79% | 440 ms |
| 14 req/s | 1,106 tok/s | 125 tok/s | 9% | 3.2 s |
| 40 req/s | 1,148 tok/s | 2 tok/s | 0% | 46.7 s |

- **Measure without touching:** the harness swaps Lab 5's prefill, decode and evict functions for timed versions and puts them back after the run, so the scheduler code never changes. Checked on the M1 and the T4: same tokens, traces within 1 ms of Lab 5's own times, no measurable overhead.
- **Percentiles, not means:** TTFT and TPOT are reported as p50, p95 and p99, and every single gap between tokens is kept. That showed something a per-request average hides: TPOT looked smooth on the T4 (p99 13.7 ms), but the typical request's worst gap was 26 ms, a decode step stuck behind someone else's prefill.
- **An SLA from the hardware's own numbers:** TTFT < 200 ms (about 2× the worst TTFT when the T4 keeps up easily) and TPOT < 25 ms (about 2× a normal step). Goodput counts only the tokens of requests that met both.
- **Throughput can't tell a healthy server from a broken one:** past the T4's limit (about 1,130 tok/s), throughput stays flat while the queue grows and goodput collapses. At 40 req/s the T4 is busier than ever, and almost nobody gets an answer in time.
- **The sweet spot is below full capacity:** goodput peaks at 10 req/s, but 1 in 5 users misses the SLA there. The busiest rate that meets the SLA for everyone is 8 req/s, so the honest operating point leaves about 25% headroom for random bursts. Every failure was a slow first token: with the batch capped at 16, extra traffic waits in the queue and the stream itself stays fast.

## Repository layout

```
.
├── labs/
│   ├── 01-prefill-vs-decode/
│   │   ├── README.md                # summary, results, how to run
│   │   ├── profile_no_cache.py      # experiment code
│   │   ├── report.pdf               # full write-up
│   │   └── results/                 # plots and terminal output
│   ├── 02-roofline/
│   │   ├── README.md                # hardware numbers, intensities, findings
│   │   ├── measure_bandwidth.py     # effective memory bandwidth (MPS or CUDA)
│   │   ├── arithmetic_intensity.py  # [768,768] matmul intensity, FP16 vs FP32
│   │   ├── roofline.py              # ridge points, roofline plot, Lab 1 comparison
│   │   ├── report.pdf               # full write-up
│   │   └── results/                 # plots and terminal output
│   ├── 03-kv-cache/
│   │   ├── README.md                # what a KV cache is, timing, memory, findings
│   │   ├── kv_cache.py              # cached vs uncached loops, timing, cache size
│   │   ├── report.pdf               # full write-up
│   │   └── results/                 # step-time and cache-size plots
│   ├── 04-throughput-curve/
│   │   ├── README.md                # how batching works, sweep results, roofline tie-in
│   │   ├── batching.py              # batched decode loop + check against single runs
│   │   ├── sweep.py                 # sweep B, throughput and TPOT, roofline overlay
│   │   └── results/                 # throughput/TPOT plot and terminal output
│   ├── 05-continuous-scheduler/
│   │   ├── README.md                       # how the scheduler works, M1 and T4 results
│   │   ├── iteration_level_scheduling.py   # admit, decode, evict loop + traffic generator
│   │   ├── test_admit_evict.py             # shape and padding checks at every step
│   │   ├── compare.py                      # Lab 4 static batching vs continuous, metrics
│   │   ├── sweep.py                        # sweep length spread, save numbers and plot
│   │   └── results/                        # sweep plots and JSON for M1 and T4
│   └── 06-metrics-harness/
│       ├── README.md                       # harness, SLA, rate sweep, sweet spot
│       ├── metrics.py                      # timed wrappers, traces, percentiles, SLA and goodput
│       ├── test_harness.py                 # the harness doesn't change Lab 5's tokens or timing
│       ├── test_goodput.py                 # SLA check and goodput on made up requests
│       ├── sweep.py                        # sweep the request rate, throughput vs goodput plot
│       ├── kaggle_t4.ipynb                 # runs the whole lab on a Kaggle T4
│       └── results/                        # traces, sweep JSON and plots for M1 and T4
├── docs/                            # course plan and reference material
└── requirements.txt
```

## Running the labs

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python labs/01-prefill-vs-decode/profile_no_cache.py
python labs/02-roofline/measure_bandwidth.py
python labs/02-roofline/arithmetic_intensity.py
python labs/02-roofline/roofline.py
python labs/03-kv-cache/kv_cache.py
python labs/04-throughput-curve/batching.py
python labs/04-throughput-curve/sweep.py
python labs/05-continuous-scheduler/test_admit_evict.py
python labs/05-continuous-scheduler/compare.py
python labs/05-continuous-scheduler/sweep.py
python labs/06-metrics-harness/test_harness.py
python labs/06-metrics-harness/test_goodput.py
python labs/06-metrics-harness/metrics.py
python labs/06-metrics-harness/sweep.py
```

Runs on Apple Silicon (MPS) and falls back to CPU otherwise. `measure_bandwidth.py`, Lab 4's `batching.py` and all of Labs 5 and 6 also run on CUDA (the T4 numbers came from Kaggle).
