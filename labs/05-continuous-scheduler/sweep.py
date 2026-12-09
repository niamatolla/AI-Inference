import sys
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from iteration_level_scheduling import make_workload, fresh_copy, run_scheduler, device
from compare import run_static, metrics

#Same offered load as compare.py, only the length spread changes
n, rate, mean_len, slots=40, 8.0, 100, 16
spreads=[0, 25, 50, 75, 90]
#MPS timings move ~20% between runs so every point is the median of a few runs
n_runs=3

out_dir=Path(__file__).parent/"results"
json_path=out_dir/f"spread_sweep_{device.type}.json"
png_path=out_dir/f"spread_sweep_{device.type}.png"


#The numbers we keep from one run
def summary(m: dict):
    s={"throughput": m["throughput"]}
    for key in ["completion", "ttft", "tpot"]:
        for p in [50, 90]:
            s[f"{key}_p{p}"]=float(np.percentile(m[key], p))
    return s


def run_sweep():
    #warm-up both so MPS one-time set-up is not counted
    run_static(make_workload(4, rate=100.0, seed=1))
    run_scheduler(make_workload(4, rate=100.0, seed=1))

    keys=list(summary({"throughput": 0, "completion": [0], "ttft": [0], "tpot": [0]}).keys())
    data={"device": device.type, "spreads": spreads,
          "static": {k: [] for k in keys+["waste"]}, "continuous": {k: [] for k in keys}}

    print(f"{'spread':>6} | {'throughput tok/s':>17} | {'completion p90 s':>17} | {'ttft p90 s':>13} | {'tpot p50 ms':>13} | {'static waste':>12}")
    print(f"{'':>6} | {'static':>8} {'cont':>8} | {'static':>8} {'cont':>8} | {'static':>6} {'cont':>6} | {'static':>6} {'cont':>6} |")
    for spread in spreads:
        #same seed for every spread so the arrival times are identical, only the lengths change
        workload=make_workload(n=n, rate=rate, mean_len=mean_len, spread=spread, seed=0)
        runs={"static": [], "continuous": []}
        wastes=[]
        for _ in range(n_runs):
            #alternate the two so slow patches on the Mac hit both
            reqs=fresh_copy(workload)
            groups, t=run_static(reqs, batch_size=slots)
            runs["static"].append(summary(metrics(reqs, t)))
            used=sum(needed for _, _, needed in groups)
            wastes.append(1-used/sum(B*n_steps for B, n_steps, _ in groups))

            reqs=fresh_copy(workload)
            _, t=run_scheduler(reqs, max_batch=slots)
            runs["continuous"].append(summary(metrics(reqs, t)))

        for name in runs:
            for k in keys:
                data[name][k].append(float(np.median([r[k] for r in runs[name]])))
        #the waste only depends on the groups, it's almost the same every run
        data["static"]["waste"].append(float(np.median(wastes)))

        s, c=data["static"], data["continuous"]
        print(f"{spread:>6} | {s['throughput'][-1]:>8.0f} {c['throughput'][-1]:>8.0f} | "
              f"{s['completion_p90'][-1]:>8.2f} {c['completion_p90'][-1]:>8.2f} | "
              f"{s['ttft_p90'][-1]:>6.2f} {c['ttft_p90'][-1]:>6.2f} | "
              f"{s['tpot_p50'][-1]*1e3:>6.1f} {c['tpot_p50'][-1]*1e3:>6.1f} | {s['waste'][-1]:>11.0%}")

    out_dir.mkdir(exist_ok=True)
    json_path.write_text(json.dumps(data, indent=2))
    print(f"\nSaved numbers to {json_path}")
    return data


def plot(data: dict, png_path: Path):
    x=data["spreads"]
    #older json files don't have the device saved
    dev=data.get("device", device.type)
    colors={"continuous": "#257de0", "static": "#f47230"}
    markers={"continuous": "o", "static": "s"}
    fig, axes=plt.subplots(2, 2, figsize=(12, 8.5))

    #throughput only has one number per run so no p50/p90 here
    ax=axes[0, 0]
    for name in ["static", "continuous"]:
        ax.plot(x, data[name]["throughput"], color=colors[name], marker=markers[name], linewidth=2, markersize=7)
    ax.set_title("Throughput", loc="left")
    ax.set_ylabel("tokens / sec")

    #latencies: p50 solid, p90 dashed. ms for TPOT, seconds for the rest
    panels=[(axes[0, 1], "completion", "Completion time (arrival to last token)", "seconds", 1),
            (axes[1, 0], "ttft", "Time to first token (includes queue wait)", "seconds", 1),
            (axes[1, 1], "tpot", "Time per output token", "ms", 1e3)]
    for ax, key, title, unit, scale in panels:
        for name in ["static", "continuous"]:
            for p, style in [(50, "-"), (90, "--")]:
                ax.plot(x, [v*scale for v in data[name][f"{key}_p{p}"]], color=colors[name], marker=markers[name],
                        linestyle=style, linewidth=2, markersize=7)
        ax.set_title(title, loc="left")
        ax.set_ylabel(unit)

    for ax in axes.flat:
        ax.set_xticks(x)
        ax.set_xlabel(f"length spread (output lengths = {mean_len} ± spread)")
        ax.set_ylim(bottom=0)
        ax.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    #one legend for all panels: color is the scheduler, line style is the percentile
    handles=[Line2D([], [], color=colors["continuous"], marker="o", linewidth=2, label="continuous (iteration-level)"),
             Line2D([], [], color=colors["static"], marker="s", linewidth=2, label="static (Lab 4)"),
             Line2D([], [], color="#666666", linestyle="-", linewidth=2, label="p50"),
             Line2D([], [], color="#666666", linestyle="--", linewidth=2, label="p90")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"GPT-2 on {dev}, {n} requests at {rate:.0f} req/s, {slots} slots, mean output length {mean_len}, "
                 f"median of {n_runs} runs", color="#666666", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    png_path.parent.mkdir(exist_ok=True)
    fig.savefig(png_path, dpi=150)
    print(f"Saved plot to {png_path}")


if __name__=="__main__":
    #python sweep.py --plot-only redraws the plot from the saved numbers without running again
    #python sweep.py --plot-only results/spread_sweep_cuda.json redraws the plot from another machine's numbers
    if "--plot-only" in sys.argv:
        i=sys.argv.index("--plot-only")
        path=Path(sys.argv[i+1]) if len(sys.argv)>i+1 else json_path
        data=json.loads(path.read_text())
        plot(data, path.with_suffix(".png"))
    else:
        data=run_sweep()
        plot(data, png_path)
