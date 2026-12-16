import sys
import csv
import json
import time
from pathlib import Path
from dataclasses import dataclass, field
import numpy as np

# Adding the Lab 5 folder to the Python path so we can import its modules
sys.path.insert(0, str(Path(__file__).parent.parent/"05-continuous-scheduler"))
import iteration_level_scheduling as ils


#Everything we measure about one request. We keep it outside of Lab 5's Request so the scheduler stays untouched
#All times are in seconds since the start of the run, same as Lab 5's arrival times
@dataclass
class Trace:
    rid: int
    arrival: float          #when the request shows up
    max_new_tokens: int
    t_prefill: float|None=None    #when its prefill starts, so we can split TTFT into queue time and prefill
    #One timestamp per generated token. token_times[0] is the first token (end of prefill)
    #the gaps between the next ones are the inter token times we turn into TPOT
    token_times: list=field(default_factory=list)
    t_done: float|None=None       #when it leaves the batch

    @property
    def t_first(self):
        return self.token_times[0] if self.token_times else None


#The Recorder holds one Trace per request and the clock they all share
class Recorder:
    def __init__(self, requests: list):
        self.traces={r.rid: Trace(r.rid, r.arrival, r.max_new_tokens) for r in requests}
        self.t0=None

    #This should be called before run_scheduler. Lab 5 starts its own clock inside run_scheduler and we can't read it
    #so we start ours at the same moment. The two are only a few microseconds apart
    def start(self):
        self.t0=time.perf_counter()

    def now(self):
        return time.perf_counter()-self.t0

    def prefill_start(self, req, t: float):
        self.traces[req.rid].t_prefill=t

    #One timestamp for each request that just got a token
    #A decode step gives every row its token at the same time, so they all share t
    def token(self, reqs: list, t: float):
        for r in reqs:
            self.traces[r.rid].token_times.append(t)

    def done(self, reqs: list, t: float):
        for r in reqs:
            self.traces[r.rid].t_done=t


#These are the real Lab 5 functions.
_prefill_one=ils.prefill_one
_decode_step=ils.decode_step
_evict=ils.evict


#run_scheduler looks up prefill_one, decode_step and evict in its module every time it calls them,
#so swapping them on the module is enough and the scheduler code itself never changes
def instrument(rec: Recorder):
    def timed_prefill_one(req):
        #The scheduler calls prefill_one right after it pops the request from the queue, so this is the end of its wait
        rec.prefill_start(req, rec.now())
        new=_prefill_one(req)
        #The GPU runs ahead of Python, so we wait for it before reading the clock
        ils.sync()
        t=rec.now()
        rec.token([req], t)
        #A request that hits EOS on its first token never joins the batch, so evict never sees it
        if req.done():
            rec.done([req], t)
        return new

    def timed_decode_step(batch):
        _decode_step(batch)
        #The scheduler syncs right after this anyway, so our sync costs almost nothing
        ils.sync()
        rec.token(batch.reqs, rec.now())

    def timed_evict(batch):
        #The scheduler reads its clock just before evict, so we do the same to match its t_done
        t=rec.now()
        batch, finished=_evict(batch)
        rec.done(finished, t)
        return batch, finished

    ils.prefill_one=timed_prefill_one
    ils.decode_step=timed_decode_step
    ils.evict=timed_evict


def uninstrument():
    ils.prefill_one=_prefill_one
    ils.decode_step=_decode_step
    ils.evict=_evict


#One measured run. The wrappers come off in the finally, so a crash never leaves Lab 5 patched
def run_measured(requests: list, max_batch: int=16):
    rec=Recorder(requests)
    instrument(rec)
    try:
        rec.start()
        steps, makespan=ils.run_scheduler(requests, max_batch=max_batch)
    finally:
        uninstrument()
    return rec, steps, makespan


#The time between one token and the next, so a request with n tokens has n-1 gaps
def gaps(t: Trace):
    return np.diff(t.token_times)


#Latency is always reported as these percentiles, never a mean, since a mean hides the slow tail
PCTS=(50, 95, 99)


#The SLA every request is held to, picked from the T4 sweep at 8 req/s where the T4 keeps up fine
#The worst TTFT there was 95 ms, so 200 ms leaves room for bursts but not for a queue that keeps growing
SLA_TTFT=0.200
#TPOT p95 there was 13.6 ms, so 25 ms is about 2x that and still faster than anyone reads
SLA_TPOT=0.025


#A request passes only if its own TTFT and TPOT are both under the SLA
#A request with one token has no TPOT, so only its TTFT counts
def meets_sla(t: Trace, ttft_max: float=SLA_TTFT, tpot_max: float=SLA_TPOT):
    if t.t_first-t.arrival>=ttft_max:
        return False
    g=gaps(t)
    #numpy gives back its own bool, which json can't save
    return bool(len(g)==0 or g.mean()<tpot_max)


#How many of these traces' tokens came out between t0 and t1
def tokens_in(traces: list, t0: float, t1: float):
    return int(sum(np.sum((np.array(t.token_times)>=t0)&(np.array(t.token_times)<=t1)) for t in traces))


#Lab 5 only had the average gap per request. Here every single gap is kept too,
#so a stall caused by someone else's prefill shows up instead of being averaged away
#start skips the warm up, where the first requests find an empty GPU and pass for free
#The window always runs to the end, since the requests that fail are mostly the ones served after arrivals stop
def summarize(rec: Recorder, makespan: float, start: float=0.0,
              ttft_max: float=SLA_TTFT, tpot_max: float=SLA_TPOT):
    #Our clock starts a few microseconds before Lab 5's, so inf makes sure the last token counts
    t0, t1, span=start, np.inf, makespan-start
    everyone=list(rec.traces.values())
    ok=[t for t in everyone if meets_sla(t, ttft_max, tpot_max)]
    #Latency is judged on the requests that arrived inside the window
    traces=[t for t in everyone if t.arrival>=t0]
    #A request with one token has no gaps, so it has no TPOT either
    multi=[t for t in traces if len(t.token_times)>1]
    return {
        "window": (start, makespan),
        "sla": (ttft_max, tpot_max),
        "throughput": tokens_in(everyone, t0, t1)/span,
        #Same tokens as throughput but only from requests that met the SLA, so it can never be higher
        "goodput": tokens_in(ok, t0, t1)/span,
        "n_req": len(traces),
        "n_ok": sum(meets_sla(t, ttft_max, tpot_max) for t in traces),
        #arrival to first token. It is the sum of the two rows below it
        "ttft": np.array([t.t_first-t.arrival for t in traces]),
        #time spent in the queue, which grows when the batch is full or a prefill is already running
        "queue": np.array([t.t_prefill-t.arrival for t in traces]),
        #its own prefill at B=1
        "prefill": np.array([t.t_first-t.t_prefill for t in traces]),
        #average gap per request, same as Lab 5's tpot
        "tpot": np.array([gaps(t).mean() for t in multi]),
        #every gap from every request in one pile. Long requests have more gaps, so they count more here than in tpot
        "gap": np.concatenate([gaps(t) for t in multi]) if multi else np.array([]),
        #the worst gap each request saw
        "max_gap": np.array([gaps(t).max() for t in multi]),
        #arrival to leaving the batch
        "completion": np.array([t.t_done-t.arrival for t in traces]),
    }


def print_summary(name: str, m: dict):
    ttft_max, tpot_max=m["sla"]
    print(f"\n{name}: throughput {m['throughput']:.0f} tok/s, {len(m['gap'])} gaps, "
          f"window {m['window'][0]:.1f} to {m['window'][1]:.1f} s")
    print(f"SLA TTFT < {ttft_max*1e3:.0f} ms and TPOT < {tpot_max*1e3:.0f} ms: "
          f"{m['n_ok']}/{m['n_req']} requests pass, goodput {m['goodput']:.0f} tok/s "
          f"({m['goodput']/m['throughput']*100:.0f}% of throughput)")
    #The p95 version of the SLA, for the run as a whole
    p_ttft, p_tpot=np.percentile(m["ttft"], 95), np.percentile(m["tpot"], 95)
    verdict="meets" if p_ttft<ttft_max and p_tpot<tpot_max else "misses"
    print(f"p95 TTFT {p_ttft*1e3:.0f} ms, p95 TPOT {p_tpot*1e3:.1f} ms, so the run {verdict} the p95 SLA")

    print(f"{'':16}"+"".join(f"{'p'+str(p):>10}" for p in PCTS)+f"{'max':>10}")
    for key in ["ttft", "queue", "prefill", "tpot", "gap", "max_gap", "completion"]:
        x=m[key]*1e3
        print(f"{key+' (ms)':16}"+"".join(f"{np.percentile(x, p):>10.1f}" for p in PCTS)+f"{x.max():>10.1f}")


#One row per request with the numbers that matter, all in ms
def per_request(rec: Recorder, ttft_max: float=SLA_TTFT, tpot_max: float=SLA_TPOT):
    rows=[]
    for t in rec.traces.values():
        g=gaps(t)
        rows.append({
            "rid": t.rid,
            "sla_ok": meets_sla(t, ttft_max, tpot_max),
            "n_tokens": len(t.token_times),
            "arrival_ms": t.arrival*1e3,
            "queue_ms": (t.t_prefill-t.arrival)*1e3,
            "prefill_ms": (t.t_first-t.t_prefill)*1e3,
            "ttft_ms": (t.t_first-t.arrival)*1e3,
            "tpot_ms": g.mean()*1e3 if len(g) else None,
            "max_gap_ms": g.max()*1e3 if len(g) else None,
            "completion_ms": (t.t_done-t.arrival)*1e3,
        })
        #3 decimals is microseconds, so more would just be noise
        rows[-1]={k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}
    return rows


#The JSON keeps every token time, so any plot can be redrawn later without rerunning
#The CSV is the short version that opens in a spreadsheet
def save(rec: Recorder, s: dict, config: dict, makespan: float):
    out_dir=Path(__file__).parent/"results"
    out_dir.mkdir(exist_ok=True)
    name=f"traces_{ils.device.type}"
    rows=per_request(rec, *s["sla"])

    #Only the latency arrays go in here, the single numbers are saved on their own below
    summary={k: {**{f"p{p}": float(np.percentile(v, p)*1e3) for p in PCTS}, "max": float(v.max()*1e3)}
             for k, v in s.items() if isinstance(v, np.ndarray)}
    data={
        "device": ils.device.type,
        "config": config,
        "makespan_s": makespan,
        "window_s": list(s["window"]),
        "sla_ms": {"ttft": s["sla"][0]*1e3, "tpot": s["sla"][1]*1e3},
        "throughput_tok_s": s["throughput"],
        "goodput_tok_s": s["goodput"],
        "n_req": s["n_req"],
        "n_ok": s["n_ok"],
        "summary_ms": summary,
        "requests": rows,
        "traces": [{"rid": t.rid, "arrival": t.arrival, "t_prefill": t.t_prefill,
                    "token_times": t.token_times, "t_done": t.t_done} for t in rec.traces.values()],
    }
    (out_dir/f"{name}.json").write_text(json.dumps(data, indent=2))

    with open(out_dir/f"{name}.csv", "w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out_dir/name}.json and .csv")


if __name__=="__main__":
    #The warm up run keeps MPS set up out of the timing
    ils.run_scheduler(ils.make_workload(4, rate=100.0, seed=1))

    #Same load as Lab 5, so the numbers line up with its results
    config={"n": 40, "rate": 8.0, "mean_len": 100, "spread": 80, "seed": 0, "max_batch": 16}
    reqs=ils.make_workload(n=config["n"], rate=config["rate"], mean_len=config["mean_len"],
                           spread=config["spread"], seed=config["seed"])
    rec, steps, makespan=run_measured(reqs, max_batch=config["max_batch"])

    s=summarize(rec, makespan)
    print_summary(f"continuous on {ils.device.type}", s)
    save(rec, s, config, makespan)
