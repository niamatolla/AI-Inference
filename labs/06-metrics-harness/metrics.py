import sys
import time
from pathlib import Path
from dataclasses import dataclass, field

#Lab 5 folder name starts with a number so it can't be imported as a package, add it to the path instead
sys.path.insert(0, str(Path(__file__).parent.parent/"05-continuous-scheduler"))
import iteration_level_scheduling as ils


#Everything we measure about one request. We keep it outside of Lab 5's Request so the scheduler stays untouched
#All times are in seconds since the start of the run, same as Lab 5's arrival times
@dataclass
class Trace:
    rid: int
    arrival: float          #when the request shows up (from the workload)
    max_new_tokens: int
    t_prefill: float|None=None    #when its prefill starts, so we can split TTFT into waiting and prefill
    #One timestamp per generated token. token_times[0] is the first token (end of prefill)
    #the gaps between the next ones are the inter token times we turn into TPOT
    token_times: list=field(default_factory=list)
    t_done: float|None=None       #when it leaves the batch

    @property
    def t_first(self):
        return self.token_times[0] if self.token_times else None


#Holds one Trace per request and the clock they all share
class Recorder:
    def __init__(self, requests: list):
        self.traces={r.rid: Trace(r.rid, r.arrival, r.max_new_tokens) for r in requests}
        self.t0=None

    #Call this right before run_scheduler. Lab 5 starts its own clock inside run_scheduler and we can't read it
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
