import sys
import time
from pathlib import Path
import numpy as np

#Lab 4 folder name starts with a number so it can't be imported as a package, add it to the path instead
sys.path.insert(0, str(Path(__file__).parent.parent/"04-throughput-curve"))
import batching as lab4

from iteration_level_scheduling import Request, make_workload, fresh_copy, prefill_one, decode_step, run_scheduler


#Static batching with Lab 4's run_batched. Lab 4 has no arrivals, so this loop just feeds it:
#take the requests that are waiting (up to batch_size), run them for as many steps as the longest one needs
#and only then take the next group
#t_done is when the request got its own last token, not when the whole batch ended
def run_static(requests: list, batch_size: int=16):
    queue=sorted(requests, key=lambda r: r.arrival)
    #one entry per group: (rows, steps run, steps rows actually needed)
    groups=[]
    t0=time.perf_counter()

    def now():
        return time.perf_counter()-t0

    while queue:
        #nothing has arrived yet so wait for the next one
        if queue[0].arrival>now():
            time.sleep(max(0.0, queue[0].arrival-now()))

        #take whatever is waiting. We don't hold the GPU idle waiting for a full batch
        group=[]
        while queue and queue[0].arrival<=now() and len(group)<batch_size:
            group.append(queue.pop(0))

        enc=lab4.tokenizer([r.prompt for r in group], return_tensors="pt", padding=True).to(lab4.device)
        T_max=enc.input_ids.shape[1]
        n_steps=max(r.max_new_tokens for r in group)

        start=now()
        times, out_ids, _=lab4.run_batched(n_steps, enc.input_ids, enc.attention_mask, lab4.temperature)

        #times[i] is how long step i took, so token i of every row was ready at start + sum(times[:i+1])
        ready=[]
        acc=start
        for dt in times:
            acc+=dt
            ready.append(acc)

        gen=out_ids[:, T_max:].tolist()
        for r, row in zip(group, gen):
            n=r.max_new_tokens
            #every row ran n_steps but this request only wanted n tokens, the rest are thrown away
            r.tokens=row[:n]
            r.t_first=ready[0]
            r.t_done=ready[n-1]
        groups.append((len(group), n_steps, sum(r.max_new_tokens for r in group)))

    return groups, now()


#Same metrics for both schedulers, they both fill in arrival, t_first, t_done and tokens
def metrics(requests: list, makespan: float):
    total_tokens=sum(len(r.tokens) for r in requests)
    return {
        "throughput": total_tokens/makespan,
        #arrival to last token
        "completion": np.array([r.t_done-r.arrival for r in requests]),
        #arrival to first token, includes the time spent waiting in the queue
        "ttft": np.array([r.t_first-r.arrival for r in requests]),
        #average gap between tokens after the first one
        "tpot": np.array([(r.t_done-r.t_first)/(len(r.tokens)-1) for r in requests if len(r.tokens)>1]),
    }


def print_metrics(name: str, m: dict):
    print(f"\n{name}: throughput {m['throughput']:.0f} tok/s")
    print(f"{'':16}{'mean':>10}{'p50':>10}{'p90':>10}{'p99':>10}")
    for key in ["completion", "ttft", "tpot"]:
        x=m[key]*1e3
        print(f"{key+' (ms)':16}{x.mean():>10.1f}{np.percentile(x, 50):>10.1f}"
              f"{np.percentile(x, 90):>10.1f}{np.percentile(x, 99):>10.1f}")


#Both side by side. Last column is how many times better continuous is, so above 1 means continuous wins
#(for throughput that's continuous/static, for latencies static/continuous)
def print_head_to_head(ms: dict, mc: dict):
    print(f"\n{'':22}{'static':>10}{'continuous':>12}{'cont better by':>16}")
    print(f"{'throughput (tok/s)':22}{ms['throughput']:>10.0f}{mc['throughput']:>12.0f}{mc['throughput']/ms['throughput']:>15.2f}x")
    for key in ["completion", "ttft", "tpot"]:
        for p in [50, 90, 99]:
            s=np.percentile(ms[key], p)*1e3
            c=np.percentile(mc[key], p)*1e3
            print(f"{key+f' p{p} (ms)':22}{s:>10.1f}{c:>12.1f}{s/c:>15.2f}x")


if __name__=="__main__":
    #warm-up both so MPS one-time set-up is not counted
    run_static(make_workload(4, rate=100.0, seed=1))
    run_scheduler(make_workload(4, rate=100.0, seed=1))

    #same offered load for both: same requests, same arrival times, same lengths and the same number of slots
    n, rate, mean_len, spread, slots=40, 8.0, 100, 80, 16
    workload=make_workload(n=n, rate=rate, mean_len=mean_len, spread=spread, seed=0)
    print(f"\n{n} requests at {rate} req/s, lengths {mean_len}±{spread}, {slots} slots")

    static_reqs=fresh_copy(workload)
    groups, static_time=run_static(static_reqs, batch_size=slots)
    cont_reqs=fresh_copy(workload)
    _, cont_time=run_scheduler(cont_reqs, max_batch=slots)

    ms=metrics(static_reqs, static_time)
    mc=metrics(cont_reqs, cont_time)
    print_metrics("static", ms)
    print_metrics("continuous", mc)
    print_head_to_head(ms, mc)

    #row-steps where a finished request was still sitting in its slot
    used=sum(needed for _, _, needed in groups)
    total=sum(B*n_steps for B, n_steps, _ in groups)
    print(f"\nstatic: {len(groups)} groups, sizes {[B for B, _, _ in groups]}, "
          f"{1-used/total:.0%} of the row-steps were finished requests sitting in their slot")

    #both have to match the run-alone output
    match_s=0
    match_c=0
    for rs, rc in zip(static_reqs, cont_reqs):
        alone=Request(rs.rid, rs.prompt, rs.max_new_tokens)
        b=prefill_one(alone)
        while not alone.done():
            decode_step(b)
        match_s+=alone.tokens==rs.tokens
        match_c+=alone.tokens==rc.tokens
    print(f"run-alone match: static {match_s}/{n}, continuous {match_c}/{n}")
