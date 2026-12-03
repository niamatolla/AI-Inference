#Sweep the batch size B and measure, per B:
#  - TPOT: time of one decode step. Every user gets exactly one token per step,
#          so this is also the per-request latency each user sees.
#  - Throughput: tokens/sec summed over the batch = B / TPOT.
#Reuses the model, tokenizer and the verified batched loop from batching.py.
from batching import model, device, make_batch, run_batched, temperature
from pathlib import Path
import matplotlib.pyplot as plt
import torch

#B = 1, 2, 4, ... until it runs out of memory or hits the cap
B_values=[2**k for k in range(0, 9)]   #1 .. 256

#Decode steps timed per run (plus 1 prefill step, which we drop)
decode_steps=64
#Timed repeats per B; TPOT is the median over all decode steps of all runs
n_runs=3

#--- Roofline prediction (Lab 2, M1 FP32) ---
#Hardware numbers from labs/02-roofline/README.md
PEAK_FLOPS=2.61e12        #FP32 peak, M1 8-core GPU
MEASURED_BW=57.79e9       #measured bandwidth (1 GB copy benchmark)
RIDGE=PEAK_FLOPS/MEASURED_BW   #~45.2 FLOP/B

#GPT-2 shape, read from the model so the numbers can't drift from what we run
cfg=model.config
D, N_LAYERS, VOCAB=cfg.n_embd, cfg.n_layer, cfg.vocab_size
BYTES=next(model.parameters()).element_size()          #4 for FP32
N_PARAMS=sum(p.numel() for p in model.parameters())   #weights read once per step
MATMUL_PARAMS=N_LAYERS*12*D*D + D*VOCAB                #QKV+proj+MLP per layer, plus LM head

#Weights only, decode intensity = 2*B*N / (BYTES*N) = 2B/BYTES, so it hits the ridge at:
B_RIDGE=RIDGE*BYTES/2     #~90 in FP32

def roofline_step(B: int, T: int):
    #One decode step for B sequences, each with T tokens in its KV cache
    #FLOPs: every row goes through every matmul weight, plus QK^T and attn*V over T keys
    flops=B*(2*MATMUL_PARAMS + N_LAYERS*4*T*D)
    #Bytes: weights once (shared by the batch) + each row's own K and V cache + its logits
    bytes_moved=N_PARAMS*BYTES + B*(2*N_LAYERS*T*D*BYTES + VOCAB*BYTES)
    #Roofline: the step can't be faster than its memory time or its compute time
    return max(bytes_moved/MEASURED_BW, flops/PEAK_FLOPS), flops/bytes_moved

def free_memory():
    if device.type=="mps":
        torch.mps.empty_cache()
    elif device.type=="cuda":
        torch.cuda.empty_cache()

results=[]   #(B, tpot_s, throughput_tok_s, roof_tpot_s, intensity)

print(f"\n{'B':>5} | {'TPOT (ms)':>10} | {'throughput (tok/s)':>18} | {'x thrpt vs B=1':>14} | {'x TPOT vs B=1':>13}"
      f" | {'roof (ms)':>9} | {'FLOP/B':>6} | {'% roof':>6}")
print("-"*103)

for B in B_values:
    #Prompts cycle through the same list, so the padded prompt length (39) is the same for
    #every B: the only thing that changes between rows of the table is the batch size.
    _, ids, mask=make_batch(B)
    try:
        #Warm-up at this exact shape: MPS builds kernels for new shapes on first use
        run_batched(5, ids, mask, temperature)

        decode_times=[]
        for _ in range(n_runs):
            times, _, _=run_batched(decode_steps+1, ids, mask, temperature)
            decode_times += times[1:]   #drop times[0], the prefill
    except RuntimeError as e:
        #Out of memory on the device: stop the sweep here
        print(f"{B:>5} | stopped: {str(e).splitlines()[0][:50]}")
        break
    finally:
        free_memory()

    tpot=sorted(decode_times)[len(decode_times)//2]
    throughput=B/tpot
    #The median decode step sits mid-run, when the cache holds prompt + half the new tokens
    T_mid=ids.shape[1] + decode_steps//2
    roof_tpot, intensity=roofline_step(B, T_mid)
    results.append((B, tpot, throughput, roof_tpot, intensity))

    base_tpot, base_thr=results[0][1], results[0][2]
    print(f"{B:>5} | {tpot*1e3:>10.2f} | {throughput:>18.0f} | "
          f"{throughput/base_thr:>13.1f}x | {tpot/base_tpot:>12.2f}x | "
          f"{roof_tpot*1e3:>9.1f} | {intensity:>6.1f} | {roof_tpot/tpot*100:>5.0f}%")


#Plot: two separate panels (different units, so never two y-axes on one chart)
Bs=[r[0] for r in results]
tpot_ms=[r[1]*1e3 for r in results]
thr=[r[2] for r in results]
roof_ms=[r[3]*1e3 for r in results]
roof_thr=[r[0]/r[3] for r in results]

color="#257de0"   #measured
muted="#666666"   #roofline prediction + ridge marker
fig, (ax1, ax2)=plt.subplots(1, 2, figsize=(12, 4.8))

ax1.plot(Bs, roof_thr, color=muted, linewidth=2, linestyle="--", label="Roofline ceiling (Lab 2)")
ax1.plot(Bs, thr, color=color, linewidth=2, marker="o", markersize=6, label="Measured")
ax1.set_title("Total throughput vs batch size", loc="left")
ax1.set_ylabel("tokens / sec (summed over batch)")
#Log y: the roofline ceiling is ~10x above the measured points at large B
ax1.set_yscale("log")

ax2.plot(Bs, roof_ms, color=muted, linewidth=2, linestyle="--", label="Roofline floor (Lab 2)")
ax2.plot(Bs, tpot_ms, color=color, linewidth=2, marker="o", markersize=6, label="Measured")
ax2.set_title("Per-request latency (TPOT) vs batch size", loc="left")
ax2.set_ylabel("ms per output token, per user")
ax2.set_ylim(bottom=0)

for ax in (ax1, ax2):
    #Where weights-only intensity (2B/bytes) reaches Lab 2's ridge
    ax.axvline(B_RIDGE, color=muted, linewidth=1, linestyle=":")
    ax.annotate(f"B ≈ {B_RIDGE:.0f}: intensity B/2 reaches\nLab 2 ridge ({RIDGE:.0f} FLOP/B, weights only)", (B_RIDGE, 0.97),
                xycoords=("data", "axes fraction"), xytext=(-6, 0), textcoords="offset points",
                ha="right", va="top", fontsize=9, color=muted)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Bs)
    ax.set_xticklabels([str(b) for b in Bs])
    ax.set_xlabel("batch size B")
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)

#Legends in the empty corners: below the curves on the left, above them on the right
ax1.legend(loc="lower right", frameon=False, fontsize=9)
ax2.legend(loc="upper left", frameon=False, fontsize=9)

fig.suptitle(f"GPT-2 on {device}, prompt length 39, {decode_steps} decode steps, median of {n_runs} runs. "
             f"Roofline: M1 FP32, {PEAK_FLOPS/1e12:.2f} TFLOP/s, {MEASURED_BW/1e9:.1f} GB/s, weights + KV cache",
             color="#666666", fontsize=10)
fig.tight_layout()

out_dir=Path(__file__).parent / "results"
out_dir.mkdir(exist_ok=True)
fig.savefig(out_dir / "throughput_and_tpot_vs_batch.png", dpi=150)
print(f"\nSaved plot to {out_dir / 'throughput_and_tpot_vs_batch.png'}")
plt.show()
