from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
import torch
import torch.nn.functional as F
import time
import random
from pathlib import Path
from dataclasses import dataclass, field

#AutoRegressive loop variables
max_new_tokens=200
temperature=1.0

#Define pretrained model_id
model_id="gpt2"

#Load the tokenizer
tokenizer=AutoTokenizer.from_pretrained(model_id)

#GPT-2 has no pad token: reuse EOS. The attention mask makes sure the model never looks at it
tokenizer.pad_token=tokenizer.eos_token
#Decoder-only models pad on the LEFT: the last column is then a real token in every row
#so logits[:, -1, :] is valid for everyone and new tokens append in the same column
tokenizer.padding_side="left"

#Load the model
model=AutoModelForCausalLM.from_pretrained(model_id)
model.eval()  # Set the model to evaluation mode


#Pick the GPU: CUDA (T4) or MPS (Apple Silicon), else CPU
if torch.cuda.is_available():
    device=torch.device("cuda")
elif torch.backends.mps.is_available():
    device=torch.device("mps")
else:
    device=torch.device("cpu")
model.to(device)
print(f"Running on {device}")

#Independent prompts of different lengths. A batch of B cycles through this list.
prompts=[
    " Inference only runs the forward pass, the weights are frozen, to produce new tokens we dont have yet."
    " We produce them once at a time, and each one depends on the one before it",
    " The capital of France is",
    " Once upon a time, in a small village by the sea, there lived an old fisherman who",
    " In machine learning, a transformer is",
    " The best way to learn a new programming language is to",
    " GPUs are fast because",
    " Here is a short recipe for pancakes:",
    " The history of the Roman Empire begins with",
]

def sync():
    if device.type=="mps":
        torch.mps.synchronize()
    elif device.type=="cuda":
        torch.cuda.synchronize()


#One user request. It arrives alone joins the running batch and leaves when it is done
@dataclass
class Request:
    rid: int
    prompt: str
    max_new_tokens: int
    #Generated token ids. The prefill's first token included
    tokens: list=field(default_factory=list)
    #Timing, in seconds since the start of the run
    arrival: float=0.0         #when the request shows up
    t_first: float|None=None   #when its first token exists (end of its prefill)
    t_done: float|None=None    #when its last token exists

    def done(self):
        return len(self.tokens)>=self.max_new_tokens or (
            len(self.tokens)>0 and self.tokens[-1]==tokenizer.eos_token_id
        )


#The running batch. Row i of every tensor belongs to reqs[i]
@dataclass
class Batch:
    reqs: list
    #Each layer: keys and values shape [B, heads, T, head_dim]
    cache: DynamicCache
    #[B, T] same width as the cache: 1 = real token, 0 = pad
    mask: torch.Tensor
    #[B, 1] position of the last token already in the cache (per row, not the column index)
    last_pos: torch.Tensor
    #[B, 1] token is already sampled but not fed yet. Its K/V is not in the cache yet
    next_tok: torch.Tensor


#Prefill one request on its own (B=1). No padding needed since we only have one sequence
@torch.no_grad()
def prefill_one(req: Request):
    ids=tokenizer(req.prompt, return_tensors="pt").input_ids.to(device)  #[1, T]
    mask=torch.ones_like(ids) # [1, T] all ones since no padding is needed
    pos=torch.arange(ids.shape[1], device=device).unsqueeze(0)            #[[0, 1, ..., T-1]]
    cache=DynamicCache()
    output=model(ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True) #Forward pass
    #GGreedy: one token per row: [B, 1]
    next_token=torch.argmax(output.logits[:, -1, :], dim=-1, keepdim=True)
    req.tokens.append(next_token.item())
    return Batch([req], output.past_key_values, mask, pos[:, -1:], next_token)


#Add n zero columns on the left of the time axis (dim 2) of every layer's K/V, and n zeros in the mask
#Left not right (same reason as Lab 4)
#The zero K/V values never matter because the mask hides them
def left_pad(batch: Batch, n: int):
    if n==0:
        return
    for layer in batch.cache.layers:
        k=layer.keys
        z=k.new_zeros(k.shape[0], k.shape[1], n, k.shape[3])  #[B, heads, n, head_dim]
        layer.keys=torch.cat([z, layer.keys], dim=2)
        layer.values=torch.cat([z, layer.values], dim=2)
    batch.mask=F.pad(batch.mask, (n, 0), value=0)


#Join a freshly prefilled request (B=1) into the running batch
def admit(batch: Batch | None, new: Batch):
    if batch is None:
        return new
    #Make the time axes equal, so pad whichever side is shorter
    Tb, Tn=batch.mask.shape[1], new.mask.shape[1]
    left_pad(batch, max(Tn-Tb, 0))
    left_pad(new, max(Tb-Tn, 0))
    #Stack the new row under the batch, so cat on dim 0 (the batch axis) in every tensor
    for lb, ln in zip(batch.cache.layers, new.cache.layers):
        lb.keys=torch.cat([lb.keys, ln.keys], dim=0)
        lb.values=torch.cat([lb.values, ln.values], dim=0)
    batch.mask=torch.cat([batch.mask, new.mask], dim=0)
    batch.last_pos=torch.cat([batch.last_pos, new.last_pos], dim=0)
    batch.next_tok=torch.cat([batch.next_tok, new.next_tok], dim=0)
    batch.reqs=batch.reqs+new.reqs
    return batch


#Remove finished rows, then trim columns that are padding in every remaining row
def evict(batch: Batch):
    finished=[r for r in batch.reqs if r.done()]
    if not finished:
        return batch, []
    keep=[i for i, r in enumerate(batch.reqs) if not r.done()]
    if not keep:
        return None, finished

    #Drop finished rows (dim 0)
    idx=torch.tensor(keep, device=device)
    for layer in batch.cache.layers:
        layer.keys=layer.keys[idx]
        layer.values=layer.values[idx]
    batch.mask=batch.mask[idx]
    batch.last_pos=batch.last_pos[idx]
    batch.next_tok=batch.next_tok[idx]
    batch.reqs=[batch.reqs[i] for i in keep]

    #Trim: the first column some row still uses. Everything left of it is pad for everyone
    first=int(batch.mask.any(dim=0).int().argmax())
    if first>0:
        for layer in batch.cache.layers:
            layer.keys=layer.keys[:, :, first:]
            layer.values=layer.values[:, :, first:]
        batch.mask=batch.mask[:, first:]
    return batch, finished


#One decode step for the whole batch.we feed each row's pending token [B, 1], get the next one
#Same as the decode branch of Lab 4's run_batched
@torch.no_grad()
def decode_step(batch: Batch):
    B=len(batch.reqs)
    #The token we feed now becomes one more real column for every row
    batch.mask=torch.cat([batch.mask, batch.mask.new_ones((B, 1))], dim=1)
    batch.last_pos=batch.last_pos+1
    out=model(
        batch.next_tok,
        attention_mask=batch.mask,
        position_ids=batch.last_pos,
        past_key_values=batch.cache,
        use_cache=True,
    )
    batch.cache=out.past_key_values
    batch.next_tok=torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    for r, t in zip(batch.reqs, batch.next_tok.squeeze(1).tolist()):
        r.tokens.append(t)


#Simulated traffic: n requests, Poisson arrivals at `rate` requests/second
#Each one wants a different number of tokens, so they finish at different times
#Output lengths are uniform in [mean_len-spread, mean_len+spread]
#Only the spread (length variance) changes between experiments. The mean, and so the total work, stays the same
#   spread=0  -> every request wants exactly mean_len tokens
#   spread=90 -> lengths anywhere from 10 to 190
def make_workload(n: int, rate: float, mean_len: int=100, spread: int=0, seed: int=0):
    assert 0<=spread<mean_len and mean_len+spread<=max_new_tokens
    #Two separate random streams, so changing the spread never changes the arrival times
    arrival_rng=random.Random(seed)
    length_rng=random.Random(seed+1)

    #Lengths come in pairs (mean+d, mean-d). Every pair sums to 2*mean_len,
    #so the total number of tokens is exactly the same for every spread
    lengths=[]
    for _ in range(n//2):
        d=round(length_rng.uniform(0, 1)*spread)
        lengths+=[mean_len+d, mean_len-d]
    if n%2==1:
        lengths.append(mean_len)
    #Shuffle so a long request is not always followed by its short partner
    length_rng.shuffle(lengths)

    t=0.0
    reqs=[]
    for i in range(n):
        #Time between arrivals is exponential for a Poisson process
        t+=arrival_rng.expovariate(rate)
        reqs.append(Request(i, prompts[i % len(prompts)], lengths[i], arrival=t))
    return reqs


#A run fills in tokens and timestamps, so each scheduler needs its own untouched copy of the same workload
def fresh_copy(requests: list):
    return [Request(r.rid, r.prompt, r.max_new_tokens, arrival=r.arrival) for r in requests]


#Iteration-level scheduler. The batch is rebuilt at every decode step
#Each iteration: admit what has arrived THEN one decode step for everyone THEN evict what finished
def run_scheduler(requests: list, max_batch: int=16):
    queue=sorted(requests, key=lambda r: r.arrival)
    batch=None
    #One entry per decode step: (B, cache width T, pad fraction, step seconds)
    steps=[]
    t0=time.perf_counter()

    def now():
        return time.perf_counter()-t0

    while queue or batch is not None:
        #Admit every request that has arrived, while there is room
        #Requests that arrived but find the batch full wait in the queue. That wait counts in their TTFT
        while queue and queue[0].arrival<=now() and (batch is None or len(batch.reqs)<max_batch):
            req=queue.pop(0)
            #Prefill runs alone at B=1: every running request is stalled while it runs
            new=prefill_one(req)
            sync()
            req.t_first=now()
            if req.done():
                #Finished by its first token (EOS right away). Never joins the batch
                req.t_done=req.t_first
                continue
            batch=admit(batch, new)

        #Nothing running: idle until the next request arrives
        if batch is None:
            time.sleep(max(0.0, queue[0].arrival-now()))
            continue

        #One decode step: every running request gets one token
        B=len(batch.reqs)
        sync()
        start=time.perf_counter()
        decode_step(batch)
        sync()
        step_time=time.perf_counter()-start
        #Fraction of the [B, T] rectangle that is padding: wasted memory and attention work
        pad=1-batch.mask.sum().item()/batch.mask.numel()
        steps.append((B, batch.mask.shape[1], pad, step_time))

        #Evict what finished on this step then trim columns nobody uses
        t=now()
        batch, finished=evict(batch)
        for r in finished:
            r.t_done=t

    return steps, now()





if __name__=="__main__":
    #Warm-up so MPS one-time set-up is not counted
    run_scheduler(make_workload(4, rate=100.0, seed=1))

    requests=make_workload(n=40, rate=8.0, mean_len=100, spread=80, seed=0)
    steps, makespan=run_scheduler(requests, max_batch=16)

    #Correctness check: a request must produce the same tokens as when it runs alone,
    #no matter who it shared the batch with or how much padding it got
    n_check=8
    n_match=0
    for r in requests[:n_check]:
        alone=Request(r.rid, r.prompt, r.max_new_tokens)
        b=prefill_one(alone)
        while not alone.done():
            decode_step(b)
        n_match+=alone.tokens==r.tokens
    print(f"\n{n_match}/{n_check} requests match their run-alone output")



