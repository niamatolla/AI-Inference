# Lab 5: Continuous Batching (Iteration Level Scheduling)

**Code:** [iteration_level_scheduling.py](iteration_level_scheduling.py) · [compare.py](compare.py) · [sweep.py](sweep.py) · [test_admit_evict.py](test_admit_evict.py)

## Goal

Lab 4 showed that batching is the main way to get more tokens per second out of a GPU. But Lab 4's batches were **static**: all prompts start together, and the batch keeps running until its longest request is done. In a real server, requests show up at random times and want very different numbers of tokens. With static batching, a short request that finishes early just sits in its slot doing nothing, and a new request can't use that slot until the whole batch ends.

This lab builds the fix: a **scheduler** that rebuilds the batch at every decode step. The model is the same one from Lab 4. What's new is the control loop around it. Then it compares the two head to head under the same traffic.

## How the scheduler works

Every step of the loop does three things:

1. **Admit:** every request that has arrived joins the batch, as long as there is a free slot (16 slots here).
2. **Decode:** one forward pass gives every running request its next token.
3. **Evict:** requests that are done leave the batch right away, which frees their slot for the next step.

So a request never waits for strangers to finish. It joins as soon as there's room and leaves as soon as it's done.

### The hard part: tensors are rectangles

In Lab 4 we padded the **prompts** before prefill, because all of them started together. Here every request arrives alone, so the padding moves to the **KV cache** instead:

| When | What happens to the `[B, heads, T, head_dim]` cache |
|---|---|
| A request arrives | Prefill it alone (B=1, so no padding needed). Then pad its cache with zero columns on the **left** until its length T matches the batch, and stack it under the other rows (`torch.cat` on dim 0, the batch axis) |
| Every decode step | Feed one token per row (`[B, 1]`) and add one column of 1s to the attention mask |
| A request finishes | Remove its row. Then **trim** the columns on the left that are padding in every row that's left, so one long request that already left doesn't keep everyone's cache wide |

Two things from Lab 4 still matter:

* **Left padding** keeps the newest token in the last column for every row.
* **Position ids are kept per row**, not taken from the column index, so adding pad columns never shifts a row's positions.

## Setup

| | |
|---|---|
| Model | GPT-2 small (124M params), FP32, greedy decoding with a KV cache |
| Hardware | Apple M1 (MacBook Air, 8 core GPU, MPS) and NVIDIA T4 (Kaggle, CUDA) |
| Libraries | torch 2.14.1, transformers 5.20.2 (Mac) |
| Traffic | 40 requests arriving at random times (Poisson, 8 requests/s on average), prompts of 4 to 39 tokens |
| Output lengths | `100 ± spread` tokens, spread = 0, 25, 50, 75, 90. Lengths come in pairs (100+d, 100−d), so **every spread has exactly 4,000 tokens of work**. Arrival times are the same for every spread. Only how uneven the lengths are changes |
| Slots | 16 for both schedulers |
| Static baseline | Lab 4's `run_batched`, imported as is. A small loop in [compare.py](compare.py) takes whatever requests are waiting (up to 16) and runs them until the longest one is done. It never waits to fill a batch |
| Repeats | Every point is the median of 3 runs, alternating static and continuous |

### What gets measured

| Metric | Meaning | Who cares |
|---|---|---|
| **Throughput** | total tokens / total time | the server owner |
| **Completion time** | arrival to last token | the user waiting for a full answer |
| **TTFT** (time to first token) | arrival to first token, including time waiting in line | the user waiting for anything to show up |
| **TPOT** (time per output token) | average gap between tokens after the first | the user watching the text stream |

For static batching, a request counts as done when **its own** last token comes out, as if tokens were streamed back. This is the kindest version of static batching, so if continuous still wins, the result is solid.

## Step 1: The scheduler doesn't change the answer

Padding, masks and positions fail silently: a mistake doesn't crash, the model just writes different text. So every request is compared with the same prompt run alone (B=1, never padded, never admitted or evicted).

* [test_admit_evict.py](test_admit_evict.py): 10 requests arrive at different steps, including a long prompt that leaves early (forces a trim) and a gap where the batch goes empty. Shapes and padding are checked after every admit, step and evict. All requests match their solo run ([terminal output](results/terminal_admit_evict_test.png)).
* The full scheduler: **8/8 match on the M1 and 8/8 on the T4** ([T4 output](results/results_T4.txt)).
* In [compare.py](compare.py), **40/40 match for both schedulers**.

## Step 2: Sweep the length spread

![Static vs continuous on the M1](results/spread_sweep_mps.png)

### M1 (overloaded: the M1 can do about 400 tok/s, the traffic asks for about 800)

| spread | throughput (tok/s) static / cont | completion p90 (s) | TTFT p90 (s) | TPOT p50 (ms) | static slots wasted |
|---|---|---|---|---|---|
| 0 | 388 / 396 | 4.9 / 4.4 | 2.6 / 1.8 | 25.9 / 33.7 | 0% |
| 25 | 328 / 384 | 6.1 / 4.4 | 3.9 / 1.2 | 25.9 / 33.3 | 18% |
| 50 | 286 / 365 | 7.4 / 5.0 | 5.5 / 1.5 | 26.0 / 35.5 | 30% |
| 75 | 247 / 346 | 9.1 / 5.6 | 7.2 / 1.4 | 24.5 / 35.2 | 39% |
| 90 | 223 / 337 | 10.5 / 6.1 | 8.5 / 1.2 | 25.0 / 35.9 | 44% |

"Slots wasted" is the share of row steps where a finished request was still sitting in its static batch slot.

**Reading it:**

* **At spread 0 they tie** (388 vs 396 tok/s). Every request has the same length, so a static batch finishes together and wastes nothing.
* **As spread grows, static falls apart and continuous barely moves.** Static throughput drops 43% (388 to 223) while continuous drops 15%. Static's p90 completion time doubles. The wasted slots (0% to 44%) explain it.
* **TTFT shows it the most.** In static batching a new request waits for the current batch's longest request before it can even start, so its TTFT climbs with spread. Continuous TTFT stays flat around 1.2 to 1.8 s. At spread 90, p90 TTFT is **7× better**.
* **TPOT is the one metric continuous loses**, about 35 vs 26 ms, and spread doesn't change it. Every new arrival is prefilled on its own, and all running requests wait during that prefill. Static batches never get interrupted once they start.

At spread 90 continuous batching gives **1.5× the throughput, 1.7× faster p90 completion and 7× faster p90 TTFT**, for about 40% slower TPOT.

### T4 (lightly loaded: the T4 can do about 1,300 tok/s, the traffic asks for about 800)

![Static vs continuous on the T4](results/spread_sweep_cuda.png)

| spread | throughput (tok/s) static / cont | completion p90 (s) | TTFT p90 (s) | TPOT p50 (ms) | static slots wasted |
|---|---|---|---|---|---|
| 0 | 502 / 557 | 2.01 / 1.27 | 0.87 / 0.02 | 11.3 / 12.2 | 0% |
| 25 | 492 / 549 | 2.35 / 1.47 | 1.21 / 0.02 | 11.1 / 12.3 | 15% |
| 50 | 474 / 532 | 2.45 / 1.69 | 1.40 / 0.02 | 10.7 / 12.1 | 26% |
| 75 | 433 / 514 | 2.93 / 1.91 | 1.71 / 0.02 | 10.9 / 12.2 | 39% |
| 90 | 423 / 501 | 3.05 / 2.06 | 1.86 / 0.02 | 10.8 / 12.1 | 43% |

The same traffic on a faster GPU tells a slightly different story:

* **Continuous never makes anyone wait.** TTFT is about 0.02 s, which is just the prefill. There is always a free slot.
* **Static loses even at spread 0** (TTFT 0.87 vs 0.02 s). When the GPU isn't busy, static batches are small, and a request that arrives right after one starts has to wait about 100 steps for it. So static batching is hurt by requests **arriving at different times**, not only by requests having different lengths. On the M1 this was hidden because the queue was always full.
* **The throughput gap is smaller** (1.11× to 1.18×), because both schedulers spend a lot of time just waiting for requests to arrive. It still grows with spread.
* **The TPOT cost is much smaller**: 12 vs 11 ms (+10%), because prefilling a short prompt is cheap on the T4.

## Takeaways

* **Static batching wastes slots on requests that are already done.** The waste grows with how uneven the lengths are: 0% when every request is the same length, 44% at 100 ± 90.
* **Continuous batching fixes that by scheduling every step instead of every batch.** Under heavy load it held throughput nearly flat as spread grew, while static lost 43%.
* **The biggest win is waiting time, not speed.** TTFT improved 1.4× to 7× on the M1 and about 40× to 90× on the T4, because a new request joins on the next step instead of waiting for a whole batch.
* **It isn't free.** Prefilling new requests one at a time pauses everyone, so TPOT gets worse (30% to 45% on the M1, about 10% on the T4). Real servers fix this with *chunked prefill*, which mixes small pieces of a prompt into decode steps.
* **The KV cache padding is a new kind of waste.** Rows with long histories force short ones to pad up. Trimming helps, but in an early run about half the cache was padding when the batch was full. This is the waste that *PagedAttention* (vLLM) removes by not using a rectangle at all.
* **The same experiment on two GPUs shows two regimes.** Overloaded (M1): the gap comes from wasted slots. Lightly loaded (T4): the gap comes from requests waiting for a running batch.

## Caveats

* **M1 timings are noisy.** Single runs moved about 20% on this fanless MacBook Air, which is why each point is a median of 3. The ratios between the two schedulers were stable across runs.
* **One sweep was thrown away** because two sweeps ran on the GPU at the same time by accident. Spreads 0 and 25 showed TPOT about twice as high as the rest, which was the giveaway. The results above are from a clean rerun.
* **Static timestamps come from Lab 4's step times**, which leave out the little bit of Python work between steps. That makes static look very slightly faster than it really is.
* **The T4 and M1 runs aren't the same load.** Both used 8 requests/s, but the T4 is about 3× faster, so it was lightly loaded. Raising `rate` to about 24 on the T4 should reproduce the M1 pattern.
* **No request hits EOS.** None of the 8 prompts produces an end of text token within 200 tokens with greedy decoding, so every request generates exactly its target length.

## Run

```bash
python test_admit_evict.py            # admit / evict / trim checks, every request vs its solo run
python iteration_level_scheduling.py  # run the scheduler once, check 8 requests vs their solo runs
python compare.py                     # static vs continuous on one workload, side by side table
python sweep.py                       # sweep the spread, save results/spread_sweep_<device>.json and .png
python sweep.py --plot-only results/spread_sweep_cuda.json   # redraw a plot from saved numbers
```

The sweep takes about 10 minutes on the M1. Don't run two at once: they share the GPU and both results come out wrong.

**On Kaggle (T4):** recreate the folders `04-throughput-curve/` and `05-continuous-scheduler/` with `%%writefile` cells (compare.py imports Lab 4's `batching.py`), set the accelerator to GPU T4, run `sweep.py`, then copy the JSON back and redraw it with `--plot-only`.
