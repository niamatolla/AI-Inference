"""
Test the SLA check and goodput on small made up requests where we know the answer.

They check forFour :
-meets_sla passes and fails the right requests, edges included
-goodput on four requests matches the number worked out by hand
-start drops the warm up tokens and requests
-goodput is never above throughput, and a loose or zero SLA gives all or nothing
"""
import json
import math
from pathlib import Path
import numpy as np
import metrics as m


#A request whose first token lands at first and the rest come every gap seconds
def make(rid: int, arrival: float, first: float, gap: float, n: int):
    times=[first+i*gap for i in range(n)]
    return m.Trace(rid, arrival, n, t_prefill=first-0.01, token_times=times, t_done=times[-1])


def recorder(traces: list):
    rec=m.Recorder([])
    rec.traces={t.rid: t for t in traces}
    return rec


#With the default SLA (TTFT < 200 ms, TPOT < 25 ms):
#A passes, B waits too long, C streams too slow, D has one token so only its TTFT counts
def four():
    return [make(0, 0.0, 0.05, 0.02, 5),
            make(1, 0.1, 0.50, 0.02, 3),
            make(2, 0.2, 0.25, 0.04, 4),
            make(3, 0.3, 0.35, 0.0, 1)]


def check_meets_sla():
    a, b, c, d=four()
    assert m.meets_sla(a) and not m.meets_sla(b) and not m.meets_sla(c) and m.meets_sla(d)
    #The limit itself counts as a miss, since the SLA says under
    assert not m.meets_sla(make(4, 0.0, 0.2, 0.01, 3))
    assert m.meets_sla(make(5, 0.0, 0.199, 0.01, 3))
    #TPOT is the average gap, so one long stall can still pass if the rest are quick
    stall=m.Trace(6, 0.0, 4, 0.0, [0.05, 0.06, 0.11, 0.12], 0.12)
    assert m.meets_sla(stall), "mean gap is 23 ms, so this one should pass"
    print("meets_sla: right answer on all 7 requests, the limit itself counts as a miss")


#13 tokens in 1 s, and only A (5) and D (1) met the SLA, so goodput is 6 tok/s
def check_by_hand():
    s=m.summarize(recorder(four()), makespan=1.0)
    assert math.isclose(s["throughput"], 13.0), s["throughput"]
    assert math.isclose(s["goodput"], 6.0), s["goodput"]
    assert (s["n_ok"], s["n_req"])==(2, 4)
    print(f"by hand: throughput {s['throughput']:.0f}, goodput {s['goodput']:.0f} tok/s, 2/4 pass as expected")


#From 0.3 s on only 6 tokens come out (B 3, C 2, D 1) and only D's one is good
#D is the only request that arrived after 0.3 s, so it is the only one judged
def check_start():
    s=m.summarize(recorder(four()), makespan=1.0, start=0.3)
    assert math.isclose(s["throughput"], 6/0.7), s["throughput"]
    assert math.isclose(s["goodput"], 1/0.7), s["goodput"]
    assert (s["n_ok"], s["n_req"])==(1, 1)
    print(f"start=0.3: throughput {s['throughput']:.2f}, goodput {s['goodput']:.2f} tok/s, A's tokens dropped")


#Real traces from the saved M1 run, so this does not need a GPU
def check_bounds():
    path=Path(__file__).parent/"results"/"traces_mps.json"
    d=json.loads(path.read_text())
    rec=recorder([m.Trace(x["rid"], x["arrival"], 0, x["t_prefill"], x["token_times"], x["t_done"]) for x in d["traces"]])
    span=d["makespan_s"]

    loose=m.summarize(rec, span, ttft_max=np.inf, tpot_max=np.inf)
    zero=m.summarize(rec, span, ttft_max=0.0, tpot_max=0.0)
    assert math.isclose(loose["goodput"], loose["throughput"]) and loose["n_ok"]==loose["n_req"]
    assert zero["goodput"]==0 and zero["n_ok"]==0

    #A looser SLA can only let more requests in, so goodput must never go down as it grows
    last=-1.0
    for ttft_max in [0.1, 0.5, 1.0, 1.5, 2.0, 2.5]:
        for tpot_max in [0.03, 0.04, 0.05, 0.06]:
            s=m.summarize(rec, span, ttft_max=ttft_max, tpot_max=tpot_max)
            assert s["goodput"]<=s["throughput"]
        assert s["goodput"]>=last, f"goodput went down when TTFT went up to {ttft_max} s"
        last=s["goodput"]
    print(f"bounds on the M1 run: loose SLA gives {loose['goodput']:.0f} = throughput, zero SLA gives 0, "
          f"never above throughput over 24 SLAs")


if __name__=="__main__":
    check_meets_sla()
    check_by_hand()
    check_start()
    check_bounds()
    print("\nAll goodput checks passed")
