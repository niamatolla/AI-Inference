from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
import torch
import time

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
model.eval()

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

#Stack + pad B prompts into one batch tensor
def make_batch(B: int):
    batch_prompts=[prompts[i % len(prompts)] for i in range(B)]
    enc=tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
    #input_ids: [B, T_max], attention_mask: [B, T_max] (1 = real token, 0 = pad)
    return batch_prompts, enc.input_ids, enc.attention_mask

#Batched decode loop with KV cache
#Every tensor carries the batch on dim 0, so one forward pass advances all B sequences by one token
def run_batched(max_new_tokens: int, input_ids: torch.Tensor, attention_mask: torch.Tensor, temperature: float):
    times=[]
    B=input_ids.shape[0]
    cache=DynamicCache()

    #Position ids. GPT-2 uses learned absolute positions, so a left-padded row must still
    #start at position 0 on its first REAL token. Count real tokens with cumsum over the mask
    #Pad slots get position 0; they are masked out, so their value doesn't matter
    position_ids=(attention_mask.cumsum(dim=-1)-1).clamp(min=0)

    for i in range(max_new_tokens):
        if i==0:
            #Prefill the whole padded prompt block [B, T_max]
            model_input=input_ids
        else:
            #Decode one new token per row [B, 1]
            model_input=next_token
            #Each row's next position is its own last position + 1
            position_ids=position_ids[:, -1:]+1
            #The cache just grew by one column for every row, so the mask does too (all real tokens)
            attention_mask=torch.cat(
                [attention_mask, attention_mask.new_ones((B, 1))], dim=1
            )

        sync()
        start_time=time.perf_counter()
        with torch.no_grad():
            outputs=model(
                model_input,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
            )
            #Logits for the last position of every row: [B, vocab]
            next_token_logits=outputs.logits[:, -1, :]/temperature
            #Cache keeps all B sequences aligned: each layer holds [B, heads, T, head_dim]
            cache=outputs.past_key_values
            #Greedy: one token per row: [B, 1]
            next_token=torch.argmax(next_token_logits, dim=-1, keepdim=True)

        #Sync before stopping the clock
        sync()
        end_time=time.perf_counter()
        times.append(end_time-start_time)

        #Keep the full sequences so we can decode the text afterwards
        input_ids=torch.cat([input_ids, next_token], dim=1)

    return times, input_ids, cache

#Decode only the generated part of each row (drop the padded prompt block)
def generated_text(ids: torch.Tensor, prompt_len: int):
    return tokenizer.batch_decode(ids[:, prompt_len:], skip_special_tokens=True)


if __name__=="__main__":
    B=len(prompts)
    check_tokens=30

    #Warm-up runs so MPS one-time set-up is not counted
    _, warm_ids, warm_mask=make_batch(B)
    run_batched(5, warm_ids, warm_mask, temperature)

    #Batched run: all B prompts at once
    batch_prompts, ids, mask=make_batch(B)
    T_max=ids.shape[1]
    times, out_ids, cache=run_batched(check_tokens, ids, mask, temperature)
    batched_text=generated_text(out_ids, T_max)
    print(f"\nBatch of B={B}, padded prompt length {T_max}, "
          f"cache layer 0 keys: {tuple(cache.layers[0].keys.shape)}  [B, heads, T, head_dim]")

    #Correctness check. Each row of the batch must produce the same tokens as that prompt run alone
    #(B=1, no padding). If padding / mask / positions were wrong, the shorter prompts would diverge.
    n_match=0
    for b, p in enumerate(batch_prompts):
        single_ids=tokenizer(p, return_tensors="pt").input_ids.to(device)
        single_mask=torch.ones_like(single_ids)
        _, single_out, _=run_batched(check_tokens, single_ids, single_mask, temperature)
        single_text=generated_text(single_out, single_ids.shape[1])[0]
        match=single_text==batched_text[b]
        n_match+=match
        print(f"\n[{b}] prompt tokens={single_ids.shape[1]:>2}  match={match}")
        print(f"     prompt : {p.strip()[:70]}")
        print(f"     batched: {batched_text[b].strip()[:70]!r}")
        if not match:
            print(f"     single : {single_text.strip()[:70]!r}")
    print(f"\n{n_match}/{B} rows match their single-prompt run")

    decode_times=times[1:]
    #Compute median decode step time (TPOT), instead of mean so a single slow step from the OS or a GPU hiccup doesn't skew the result
    tpot=sorted(decode_times)[len(decode_times)//2]
    print(f"Prefill {times[0]*1e3:.1f} ms | median decode step (TPOT) {tpot*1e3:.2f} ms "
          f"| throughput {B/tpot:.0f} tok/s")
