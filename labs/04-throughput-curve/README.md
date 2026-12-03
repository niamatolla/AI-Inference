# Lab 4: Batching and the Throughput–Latency Curve

**Code:** [batching.py](batching.py) · [sweep.py](sweep.py)

## Goal

Labs 2 and 3 showed that a decode step is **memory-bound**: most of its time goes to reading GPT-2's weights, not to doing math. So what happens if several users share that one read? This lab batches B prompts into one decode loop, checks that batching doesn't change any user's output, and then sweeps B to measure two things:

- **Throughput:** tokens per second summed over all users. This is what the server owner cares about.
- **TPOT (time per output token):** how long each user waits for their next token. This is what each user feels.


## How batching works

Every tensor gets a batch dimension, so one forward pass moves all B sequences forward by one token. Prompts have different lengths, so three things must be right:

| Problem | Fix |
|---|---|
| Tensors must be rectangular | **Pad** short prompts to the longest one (GPT-2 has no pad token, so reuse EOS) |
| The model must predict from a real token, not a pad | Pad on the **left**, so the last column is a real token in every row |
| Real tokens must not attend to pads | **Attention mask**: 1 for real tokens, 0 for pads, plus a new column of 1s each step |
| GPT-2 learns one embedding per absolute position | **Position ids** = `cumsum(mask) - 1`, so every row's first real token is position 0 |

If any of these is wrong, nothing crashes. The model just quietly generates different text, so the lab needs an explicit correctness check.

## Setup

| | |
|---|---|
| Model | GPT-2 small (124M params), FP32 |
| Hardware | Apple M1 (MacBook Air, 8-core GPU), MPS backend |
| Libraries | torch 2.14.1, transformers 5.20.2 |
| Decoding | Greedy, KV cache, 8 prompts of 4–39 tokens (padded to 39), cycled to fill larger batches |
| Sweep | B = 1, 2, 4, … 256. Per B: a warm-up at that shape, then 3 runs of 64 decode steps |
| Metrics | TPOT = median decode step (prefill excluded). Throughput = B / TPOT |
| Timing | `torch.mps.synchronize()` before starting and stopping each timer |

## Step 1: Batching doesn't change the answer

[batching.py](batching.py) runs all 8 prompts as one batch, then runs each prompt alone (B=1, no padding) and compares the generated text.

**Result: 8/8 rows match** ([terminal output](results/Batching%20of%20B%20independant%20prompts.png)). Row 5 ("GPUs are fast because") is the real test: it has 4 real tokens and 35 pads. The longest prompt has no padding, so it would match even if the mask were broken.

## Step 2: Sweep the batch size

![Throughput and TPOT vs batch size, with the Lab 2 roofline](results/throughput_and_tpot_vs_batch.png)

| B | TPOT (ms) | Throughput (tok/s) | Throughput vs B=1 | TPOT vs B=1 |
|---|---|---|---|---|
| 1 | 13.4 | 75 | 1.0× | 1.00× |
| 2 | 17.2 | 116 | 1.6× | 1.29× |
| 4 | 17.1 | 234 | 3.1× | 1.28× |
| 8 | 19.5 | 411 | 5.5× | 1.46× |
| 16 | 26.7 | 599 | 8.0× | 2.00× |
| 32 | 35.1 | 911 | 12.2× | 2.63× |
| 64 | 51.5 | 1,243 | 16.6× | 3.85× |
| 128 | 90.7 | 1,412 | 18.9× | 6.78× |
| 256 | 169.0 | 1,515 | 20.3× | 12.63× |

**Reading the curve:**

- **B = 1 to 8: almost free.** Throughput rises 5.5× while each user's TPOT goes up less than 1.5×. All rows share one read of the weights.
- **B = 8 to 64: the knee.** TPOT starts climbing. B=16 still gives 8× the throughput for 2× the latency.
- **B ≥ 64: diminishing returns.** Doubling B roughly doubles TPOT, so throughput barely moves. Going from 128 to 256 users makes everyone wait almost twice as long for 7% more total throughput.

## Step 3: Tie it back to Lab 2's roofline

**Batching moves decode to the right on the roofline.** With B rows sharing one read of the weights (FP32, 4 bytes per weight, 2 FLOPs per weight per row):

```
intensity = (2 · B · N FLOPs) / (4 · N bytes) = B / 2 FLOP/B
```

Lab 2's M1 ridge is **45 FLOP/B**, so this predicts decode stays memory-bound until **B ≈ 90**. The dashed line in the plot is that roofline prediction (weights + KV cache). The knee actually arrives around **B ≈ 8–16**, for two reasons:

1. **The KV cache caps intensity.** Weights are shared across rows, but each user has their own KV cache, so bytes also grow with B. At this context length (~71 tokens), intensity tops out near 48 FLOP/B and only reaches **34 at B=256**. On paper, every point in the sweep is still memory-bound. Longer contexts make the cap lower (about 3400 / T FLOP/B).
2. **The real compute ceiling is far below spec.** From B=64 to 128, each extra row costs about 0.6 ms, which is about **400 GFLOP/s**, or ~15% of the M1's 2.61 TFLOP/s peak. With that as the practical peak, the ridge drops to ~7 FLOP/B, reached at **B ≈ 14**. That matches the measured knee.

The gap to the roofline also grows with B: the measured step reaches 65% of the roofline speed at B=1, but only 19% at B=256.

## Takeaways

- **Batching is the main lever for serving throughput.** Decode is memory-bound, so sharing one weight read across users gives up to 20× more tokens per second on the same hardware.
- **It's a trade-off, not a free lunch.** Every user waits longer per token as B grows. A server picks B from its latency target: here, B ≈ 16–32 keeps TPOT under ~35 ms (~30 tokens/s per user) at 8–12× throughput.
- **Correctness first.** Padding, masks and position ids fail silently. Comparing each batch row against a single run is a cheap check that catches all three.
- **The spec ridge is an upper bound.** The knee shows up where the *achieved* compute rate meets bandwidth, not where the spec peak does.
- **The KV cache is what really limits batch size.** It grows with B × context length, keeps intensity below the ridge, and at long contexts takes more memory than the weights (Lab 3).

## Caveats

- **The timings are noisy.** Across 4 sweeps on this fanless MacBook Air, B=1 ranged from 13 to 22 ms and B=256 from 169 to 394 ms. One run even showed throughput dropping at B=256, which later runs didn't reproduce. The shape of the curve held in every run. The table is from the run in the plot.
- **The roofline line is a lower bound on step time.** It leaves out activations, attention masks and the KV-cache copy each step, so real steps can never reach it.

## Run

```bash
python batching.py   # correctness check: 8 prompts batched vs run alone, plus B=8 timing
python sweep.py      # sweep B = 1..256, print the table, save the plot to results/
```

The sweep takes a few minutes. Lower the top of `B_values` or `n_runs` in [sweep.py](sweep.py) for a quicker test run.
