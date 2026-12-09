from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
import torch
import torch.nn.functional as F
import time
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


#Move to MPS
device=torch.device("mps" if torch.backends.mps.is_available() else "cpu")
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


#One decode step for the whole batch. Wefeed each row's pending token [B, 1], get the next one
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



