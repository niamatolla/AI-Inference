
"""
Test admit / evict / trim before adding the scheduler loop.

10 requests arrive at different steps with different lengths. After every admit, decode step and evict
we check the shapes and the padding layout of the batch. At the end every request must produce
exactly the same tokens as when it runs alone (B=1, never padded, never admitted or evicted).
"""
from iteration_level_scheduling import (
    Request, Batch, prompts, tokenizer, prefill_one, admit, evict, decode_step,
)

#(arrival step, max_new_tokens) for each request. Request i uses prompts[i % len(prompts)]
#Request 0 has the LONGEST prompt and leaves early: the remaining rows are then all padding on
#the left, so evict must trim. The gap before the last arrival empties the batch (batch=None path).
schedule=[
    (0, 4),
    (0, 20),
    (1, 8),
    (3, 30),
    (4, 3),
    (4, 12),
    (7, 25),
    (10, 6),
    (12, 15),
    (60, 5),
]


def prompt_len(req: Request):
    return len(tokenizer(req.prompt).input_ids)


#Every invariant the batch must satisfy at any time
def check(batch: Batch | None, where: str):
    if batch is None:
        return
    B=len(batch.reqs)
    T=batch.mask.shape[1]
    assert batch.mask.shape==(B, T), f"{where}: mask {tuple(batch.mask.shape)} != {(B, T)}"
    assert batch.last_pos.shape==(B, 1), f"{where}: last_pos {tuple(batch.last_pos.shape)}"
    assert batch.next_tok.shape==(B, 1), f"{where}: next_tok {tuple(batch.next_tok.shape)}"
    for l, layer in enumerate(batch.cache.layers):
        for name, t in (("keys", layer.keys), ("values", layer.values)):
            assert t.shape[0]==B and t.shape[2]==T, \
                f"{where}: layer {l} {name} {tuple(t.shape)} vs B={B}, T={T}"

    lengths=batch.mask.sum(dim=1)  #[B] real tokens per row
    for i, r in enumerate(batch.reqs):
        n=int(lengths[i])
        #Tokens in the cache = prompt + generated tokens except the last one (sampled, not fed yet)
        expected=prompt_len(r)+len(r.tokens)-1
        assert n==expected, f"{where}: rid {r.rid} has {n} real columns, expected {expected}"
        #Left padding: zeros then ones, the newest token in the last column
        row=batch.mask[i]
        assert row[:T-n].sum()==0 and row[T-n:].all(), f"{where}: rid {r.rid} mask not left-padded"
        #Position of the last cached token counts real tokens only, not columns
        assert int(batch.last_pos[i])==n-1, f"{where}: rid {r.rid} last_pos {int(batch.last_pos[i])} != {n-1}"
        #The pending token is the last generated one
        assert int(batch.next_tok[i])==r.tokens[-1], f"{where}: rid {r.rid} next_tok out of sync"
        #Pad columns hold the zeros left_pad wrote (layer 0 is enough)
        if T-n>0:
            assert batch.cache.layers[0].keys[i, :, :T-n].abs().sum()==0, f"{where}: rid {r.rid} pad K not zero"

    #No wasted columns: the width is exactly the longest row. Holds after admit (pad to the longer side),
    #after decode (+1 for everyone) and after evict (trim)
    assert T==int(lengths.max()), f"{where}: T={T} but longest row is {int(lengths.max())} (not trimmed)"


#Reference: the request alone, B=1, never padded
def run_alone(rid: int, prompt: str, max_new: int):
    req=Request(rid, prompt, max_new)
    batch=prefill_one(req)
    while not req.done():
        decode_step(batch)
    return req.tokens


if __name__=="__main__":
    pending=[Request(i, prompts[i%len(prompts)], m) for i, (_, m) in enumerate(schedule)]
    arrival={r.rid: a for r, (a, _) in zip(pending, schedule)}
    batch=None
    finished=[]
    max_B=0
    n_trims=0
    n_empty=0
    step=0

    while pending or batch is not None:
        #1. Admit everything that arrives at this step
        for r in [r for r in pending if arrival[r.rid]==step]:
            pending.remove(r)
            batch=admit(batch, prefill_one(r))
            check(batch, f"step {step} admit rid {r.rid}")
            print(f"step {step:>3}  admit rid {r.rid} (prompt {prompt_len(r):>2} tok)  "
                  f"B={len(batch.reqs)} T={batch.mask.shape[1]}")

        if batch is None:
            n_empty+=1
            step+=1
            continue

        #2. One decode step for the whole batch
        decode_step(batch)
        check(batch, f"step {step} decode")

        #3. Drop finished rows and trim
        T_before=batch.mask.shape[1]
        batch, done=evict(batch)
        check(batch, f"step {step} evict")
        if done:
            finished+=done
            T_after=batch.mask.shape[1] if batch is not None else 0
            if batch is not None and T_after<T_before:
                n_trims+=1
            print(f"step {step:>3}  evict rid {[r.rid for r in done]}  "
                  f"B={len(batch.reqs) if batch else 0} T {T_before} -> {T_after}")

        if batch is not None:
            max_B=max(max_B, len(batch.reqs))
        step+=1

    assert len(finished)==len(schedule), f"{len(finished)} finished, expected {len(schedule)}"
    assert max_B>1, "requests never overlapped: admit into a running batch was not tested"
    assert n_trims>0, "evict never trimmed: the trim path was not tested"
    assert n_empty>0, "the batch never emptied: the batch=None path was not tested"
    print(f"\nInvariants held at every step. max B={max_B}, trims={n_trims}, empty steps={n_empty}")

    #4. Each request must match its solo run token for token
    n_match=0
    for r in sorted(finished, key=lambda r: r.rid):
        solo=run_alone(r.rid, r.prompt, r.max_new_tokens)
        match=solo==r.tokens
        n_match+=match
        if not match:
            k=next(i for i, (a, b) in enumerate(zip(solo, r.tokens)) if a!=b)
            print(f"rid {r.rid}: MISMATCH at token {k}")
            print(f"   batched: {tokenizer.decode(r.tokens)!r}")
            print(f"   solo   : {tokenizer.decode(solo)!r}")
    print(f"{n_match}/{len(finished)} requests match their solo run")
    assert n_match==len(finished)
