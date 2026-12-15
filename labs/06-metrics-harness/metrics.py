import sys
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


#Lab 5 only had the average gap per request. Here every single gap is kept too,
#so a stall caused by someone else's prefill shows up instead of being averaged away
def summarize(rec: Recorder, makespan: float):
    traces=list(rec.traces.values())
    #A request with one token has no gaps, so it has no TPOT either
    multi=[t for t in traces if len(t.token_times)>1]
    return {
        "throughput": sum(len(t.token_times) for t in traces)/makespan,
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
    print(f"\n{name}: throughput {m['throughput']:.0f} tok/s, {len(m['gap'])} gaps")
    print(f"{'':16}{'mean':>10}{'p50':>10}{'p90':>10}{'p99':>10}{'max':>10}")
    for key in ["ttft", "queue", "prefill", "tpot", "gap", "max_gap", "completion"]:
        x=m[key]*1e3
        print(f"{key+' (ms)':16}{x.mean():>10.1f}{np.percentile(x, 50):>10.1f}"
              f"{np.percentile(x, 90):>10.1f}{np.percentile(x, 99):>10.1f}{x.max():>10.1f}")
