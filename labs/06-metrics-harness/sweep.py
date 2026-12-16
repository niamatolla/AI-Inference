import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory, offset_copy
import metrics as m

ils=m.ils
device=ils.device.type

#Rates below, around and well past what each GPU can serve
#Lab 5 made the T4 look like 1,300 tok/s, so the rates are packed around 13 req/s. The sweep showed it tops out
#around 1,130 tok/s, so it fills at about 11. The M1 fills at about 4
RATES={"cuda": [4, 8, 10, 12, 13, 14, 15, 16, 20, 28, 40], "mps": [1, 2, 3, 4, 6, 8, 12]}
#The M1 one is only there so the code can be tried locally, the real numbers come from the T4
SLA={"cuda": (m.SLA_TTFT, m.SLA_TPOT), "mps": (0.200, 0.050)}

#Same requests as Lab 5, only the rate changes
mean_len, spread, max_batch=100, 80, 16

out_dir=Path(__file__).parent/"results"
json_path=out_dir/f"rate_sweep_{device}.json"


#Every rate gets the same seconds of arrivals, not the same number of requests,
#so an overloaded rate has as long to build its queue as any other
def run_sweep(rates: list, duration: float):
    #The warm up run keeps MPS set up out of the timing
    ils.run_scheduler(ils.make_workload(4, rate=100.0, seed=1))
    data={"device": device, "duration_s": duration, "mean_len": mean_len, "spread": spread,
          "max_batch": max_batch, "runs": []}
    for rate in rates:
        n=round(rate*duration)
        reqs=ils.make_workload(n=n, rate=rate, mean_len=mean_len, spread=spread, seed=0)
        rec, _, makespan=m.run_measured(reqs, max_batch=max_batch)
        #Only the raw times are saved, so any SLA can be tried later without rerunning
        traces=[{"rid": t.rid, "arrival": round(t.arrival, 6), "t_prefill": round(t.t_prefill, 6),
                 "token_times": [round(x, 6) for x in t.token_times], "t_done": round(t.t_done, 6)}
                for t in rec.traces.values()]
        data["runs"].append({"rate": rate, "n": n, "makespan_s": makespan, "traces": traces})
        print(f"rate {rate:>3} req/s: {n} requests done in {makespan:.1f} s")

    out_dir.mkdir(exist_ok=True)
    #No indent here, since the token times alone are a few MB
    json_path.write_text(json.dumps(data))
    print(f"Saved traces to {json_path}")
    return data


def recorder(run: dict):
    rec=m.Recorder([])
    rec.traces={x["rid"]: m.Trace(x["rid"], x["arrival"], len(x["token_times"]), x["t_prefill"],
                                   x["token_times"], x["t_done"]) for x in run["traces"]}
    return rec


#One row per rate, worked out from the saved traces
def analyze(data: dict, ttft_max: float, tpot_max: float, start: float):
    rows=[]
    for run in data["runs"]:
        s=m.summarize(recorder(run), run["makespan_s"], start=start, ttft_max=ttft_max, tpot_max=tpot_max)
        rows.append({"rate": run["rate"],
                     "offered": run["rate"]*data["mean_len"],
                     "throughput": s["throughput"],
                     "goodput": s["goodput"],
                     "pass": s["n_ok"]/s["n_req"],
                     **{f"{k}_p{p}": float(np.percentile(s[k], p)) for k in ("ttft", "tpot") for p in m.PCTS}})
    return rows


#The rate with the most goodput. Past it more traffic only adds requests that miss the SLA
def goodput_peak(rows: list):
    return max(rows, key=lambda r: r["goodput"])


#The peak can still leave a lot of users out, so the sweet spot is the busiest rate that still meets the p95 SLA
def sweet_spot(rows: list, ttft_max: float, tpot_max: float):
    ok=[r for r in rows if r["ttft_p95"]<ttft_max and r["tpot_p95"]<tpot_max]
    return max(ok, key=lambda r: r["rate"]) if ok else None


def print_table(rows: list, ttft_max: float, tpot_max: float):
    print(f"\nSLA TTFT < {ttft_max*1e3:.0f} ms and TPOT < {tpot_max*1e3:.0f} ms")
    pcts="".join(f"{'p'+str(p):>8}" for p in m.PCTS)
    print(f"{'rate':>5} {'offered':>9} {'throughput':>11} {'goodput':>9} {'pass':>6}   {'TTFT (ms)':^24}   {'TPOT (ms)':^24}")
    print(f"{'req/s':>5} {'tok/s':>9} {'tok/s':>11} {'tok/s':>9} {'':>6}   {pcts}   {pcts}")
    for r in rows:
        print(f"{r['rate']:>5g} {r['offered']:>9.0f} {r['throughput']:>11.0f} {r['goodput']:>9.0f} {r['pass']:>6.0%}   "
              +"".join(f"{r[f'ttft_p{p}']*1e3:>8.0f}" for p in m.PCTS)+"   "
              +"".join(f"{r[f'tpot_p{p}']*1e3:>8.1f}" for p in m.PCTS))
    peak, best=goodput_peak(rows), sweet_spot(rows, ttft_max, tpot_max)
    print(f"goodput peak: {peak['rate']:g} req/s, goodput {peak['goodput']:.0f} tok/s, {peak['pass']:.0%} of requests pass")
    if best:
        print(f"sweet spot:   {best['rate']:g} req/s, goodput {best['goodput']:.0f} tok/s, {best['pass']:.0%} of requests pass "
              f"(busiest rate that meets the p95 SLA)")
    else:
        print("sweet spot:   no rate meets the p95 SLA")


#Names each line at its last point. Labels closer than 6% of the panel height get pushed up, so they never overlap
def label_ends(ax, x_end: float, items: list):
    lo, hi=ax.get_ylim()
    log=ax.get_yscale()=="log"
    frac=(lambda y: (np.log10(y)-np.log10(lo))/(np.log10(hi)-np.log10(lo))) if log else (lambda y: (y-lo)/(hi-lo))
    #x is in data units and y in panel height, so the gap check works on log and linear panels alike
    tr=offset_copy(blended_transform_factory(ax.transData, ax.transAxes), fig=ax.figure, x=6, y=0, units="points")
    last=None
    for text, y in sorted(items, key=lambda it: it[1]):
        pos=frac(y) if last is None else max(frac(y), last+0.06)
        ax.text(x_end, pos, text, transform=tr, va="center", fontsize=9, color="#333333")
        last=pos


def plot(rows: list, data: dict, ttft_max: float, tpot_max: float, png_path: Path):
    x=[r["rate"] for r in rows]
    blue, orange, gray="#257de0", "#f47230", "#888888"
    fig, axes=plt.subplots(1, 3, figsize=(16, 4.8))

    #Offered is what the traffic asks for. Throughput can't go past what the GPU can do,
    #and goodput is the part of throughput that met the SLA
    ax=axes[0]
    ax.plot(x, [r["offered"] for r in rows], color=gray, linestyle="--", linewidth=1.5)
    ax.plot(x, [r["throughput"] for r in rows], color=blue, marker="o", linewidth=2, markersize=7)
    ax.plot(x, [r["goodput"] for r in rows], color=orange, marker="s", linewidth=2, markersize=7)
    #Tall enough that at least the first offered point shows, so the offered line always has a label spot
    top=max(max(r["throughput"] for r in rows)*1.4, rows[0]["offered"]*1.1)
    ax.set_ylim(0, top)
    #The label goes in the title, since the lines crowd the space next to the peak
    best=sweet_spot(rows, ttft_max, tpot_max)
    if best:
        ax.axvline(best["rate"], color=gray, linestyle=":", linewidth=1.5)
        ax.set_title(f"Throughput vs goodput (sweet spot {best['rate']:g} req/s, {best['goodput']:.0f} tok/s)", loc="left")
    else:
        ax.set_title("Throughput vs goodput (no rate meets the p95 SLA)", loc="left")
    ax.set_ylabel("tokens / sec")
    #The lines are named at their ends, so there is no legend on this panel
    ax.annotate("throughput", (x[-1], rows[-1]["throughput"]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color="#333333")
    ax.annotate("goodput", (x[-1], rows[-1]["goodput"]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color="#333333")
    #The offered line runs off the top, so it gets named at the last point still inside
    last=max(i for i, r in enumerate(rows) if r["offered"]<=top)
    #Below and right of that point the line is already above the text, so nothing crosses it
    ax.annotate("offered load", (x[last], rows[last]["offered"]), xytext=(8, -4), textcoords="offset points",
                ha="left", va="top", fontsize=9, color="#666666")

    #TTFT goes from milliseconds to seconds once the queue builds, so a log scale keeps both readable
    #p50 is the typical request and p99 is the unlucky one, so the space between them is the tail
    panels=[(axes[1], "ttft", ttft_max, "Time to first token", True),
            (axes[2], "tpot", tpot_max, "Time per output token", False)]
    styles={50: "-", 95: "--", 99: ":"}
    for ax, key, limit, title, log in panels:
        for p in m.PCTS:
            ax.plot(x, [r[f"{key}_p{p}"]*1e3 for r in rows], color=blue, linestyle=styles[p], marker="o",
                    linewidth=2, markersize=5)
        ax.axhline(limit*1e3, color=gray, linestyle="--", linewidth=1.5)
        #At the right edge the points are far above the SLA, so the label never sits on one
        ax.annotate(f"SLA {limit*1e3:.0f} ms", (0.99, limit*1e3), xycoords=("axes fraction", "data"),
                    xytext=(0, 5), textcoords="offset points", ha="right", fontsize=9, color="#666666")
        ax.set_title(title, loc="left")
        ax.set_ylabel("ms")
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        #The labels go on last, once the scale and limits are set
        label_ends(ax, x[-1], [(f"p{p}", rows[-1][f"{key}_p{p}"]*1e3) for p in m.PCTS])

    for ax in axes:
        ax.set_xlabel("request rate (req/s)")
        ax.set_xlim(0, x[-1]*1.15)
        ax.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"GPT-2 on {data['device']}, {data['duration_s']:.0f} s of arrivals per rate, {data['max_batch']} slots, "
                 f"output length {data['mean_len']} ± {data['spread']}", color="#666666", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(png_path, dpi=150)
    print(f"Saved plot to {png_path}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rates", type=float, nargs="+", default=RATES.get(device, RATES["mps"]))
    p.add_argument("--duration", type=float, default=20.0, help="seconds of arrivals per rate")
    #The first requests find an empty GPU, so they would pass for free
    p.add_argument("--start", type=float, default=2.0, help="seconds of warm up left out of goodput")
    #Picking a new SLA doesn't need a rerun, the saved traces are enough
    p.add_argument("--plot-only", nargs="?", const=str(json_path), default=None, help="redraw from a saved json")
    p.add_argument("--ttft", type=float, default=None, help="TTFT limit in ms")
    p.add_argument("--tpot", type=float, default=None, help="TPOT limit in ms")
    a=p.parse_args()

    if a.plot_only:
        path=Path(a.plot_only)
        data=json.loads(path.read_text())
    else:
        path=json_path
        data=run_sweep(a.rates, a.duration)

    ttft_max, tpot_max=SLA.get(data["device"], SLA["cuda"])
    ttft_max=a.ttft/1e3 if a.ttft else ttft_max
    tpot_max=a.tpot/1e3 if a.tpot else tpot_max
    rows=analyze(data, ttft_max, tpot_max, a.start)
    print_table(rows, ttft_max, tpot_max)
    #Another SLA gets its own png, so trying one never overwrites the main plot
    png=path.with_suffix(".png")
    if a.ttft or a.tpot:
        png=path.with_name(f"{path.stem}_ttft{ttft_max*1e3:g}_tpot{tpot_max*1e3:g}.png")
    plot(rows, data, ttft_max, tpot_max, png)
