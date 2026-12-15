"""
Test that the harness only watches the scheduler and never changes it.

Three checks on the same workload as Lab 5:
-Every trace is in order and matches Lab 5's own times
-The tokens are the same with and without the wrappers
-The wrappers don't slow the run down
"""
import numpy as np
import metrics as m

ils=m.ils

#The two clocks start microseconds apart, so 1 ms is plenty
TOL=1e-3


def workload():
    return ils.make_workload(n=40, rate=8.0, mean_len=100, spread=80, seed=0)


#Each trace must be in order and match the scheduler's own times
def check_traces(reqs: list, rec: m.Recorder, steps: list):
    for r in reqs:
        t=rec.traces[r.rid]
        assert len(t.token_times)==len(r.tokens), f"rid {r.rid}: {len(t.token_times)} stamps for {len(r.tokens)} tokens"
        assert t.arrival<=t.t_prefill<=t.t_first, f"rid {r.rid}: arrival, prefill and first token out of order"
        assert np.all(np.diff(t.token_times)>=0), f"rid {r.rid}: token times go backwards"
        assert t.token_times[-1]<=t.t_done, f"rid {r.rid}: done before its last token"
        assert abs(t.t_first-r.t_first)<TOL, f"rid {r.rid}: t_first off by {abs(t.t_first-r.t_first)*1e3:.3f} ms"
        assert abs(t.t_done-r.t_done)<TOL, f"rid {r.rid}: t_done off by {abs(t.t_done-r.t_done)*1e3:.3f} ms"

    #A prefill gives 1 token and a decode step gives B, so the stamps must add up
    n_stamps=sum(len(t.token_times) for t in rec.traces.values())
    n_expected=len(reqs)+sum(B for B, _, _, _ in steps)
    assert n_stamps==n_expected, f"{n_stamps} stamps, expected {n_expected}"

    #The wrappers must be gone after the run
    assert ils.prefill_one is m._prefill_one and ils.decode_step is m._decode_step and ils.evict is m._evict
    print(f"traces: {len(reqs)} requests in order, t_first and t_done within {TOL*1e3:.0f} ms of Lab 5, "
          f"{n_stamps} stamps = {len(reqs)} prefills + {n_expected-len(reqs)} decode tokens")


#Lab 5 showed tokens don't depend on batch mates, so both runs must match
def check_tokens(plain: list, measured: list):
    by_rid={r.rid: r for r in plain}
    n_match=0
    for r in measured:
        match=by_rid[r.rid].tokens==r.tokens
        n_match+=match
        if not match:
            k=next(i for i, (a, b) in enumerate(zip(by_rid[r.rid].tokens, r.tokens)) if a!=b)
            print(f"rid {r.rid}: MISMATCH at token {k}")
    print(f"tokens: {n_match}/{len(measured)} requests match the run without wrappers")
    assert n_match==len(measured)


#Our wrapper runs inside the scheduler's step timing, so its step times show our cost
#The runs alternate, so warm up and heat hit both the same
def check_overhead(n_pairs: int=3):
    step_plain, step_meas, span_plain, span_meas=[], [], [], []
    for _ in range(n_pairs):
        steps, span=ils.run_scheduler(workload())
        step_plain+=[s[3] for s in steps]
        span_plain.append(span)
        _, steps, span=m.run_measured(workload())
        step_meas+=[s[3] for s in steps]
        span_meas.append(span)

    p, q=np.median(step_plain), np.median(step_meas)
    a, b=np.median(span_plain), np.median(span_meas)
    print(f"overhead over {n_pairs} pairs of runs:")
    print(f"   median decode step  plain {p*1e3:.2f} ms  measured {q*1e3:.2f} ms  ({(q/p-1)*100:+.1f}%)")
    print(f"   median makespan     plain {a:.2f} s   measured {b:.2f} s   ({(b/a-1)*100:+.1f}%)")
    #MPS timing jumps a few percent, so under 5% counts as free
    assert q/p<1.05, f"decode step is {(q/p-1)*100:.1f}% slower with the wrappers"


if __name__=="__main__":
    #The warm up run keeps MPS set up out of the timing
    ils.run_scheduler(ils.make_workload(4, rate=100.0, seed=1))

    plain=workload()
    ils.run_scheduler(plain)

    measured=workload()
    rec, steps, _=m.run_measured(measured)

    check_traces(measured, rec, steps)
    check_tokens(plain, measured)
    check_overhead()
    print("\nAll harness checks passed")
