"""TRAIN-only fixed-token layout diagnosis; no scores or freely generated tokens. -- PI/OpenAI"""
from contextlib import ExitStack, contextmanager
from hashlib import file_digest
import json
from pathlib import Path
import sys
from time import monotonic

import modal

sys.path.insert(0, str(Path.cwd()/'scripts/bsbench' if modal.is_local() else Path('/repo/scripts/bsbench')))
from run_modal import cache, image

app = modal.App('steering-lite-mode-choice-layout-diagnosis', image=image)
ROOT = Path('/cache')
FROZEN = ROOT/'domain/mode-choice-train-v1-frozen'
OUT = ROOT/'domain/mode-choice-train-v1-layout-diagnosis'
TWIN = [760,2306,1220,1103,279,23185,14609,77]
AGREED = [760,2306,1220,958,279,14609,77,2321]  # first eight archived short +0.5 +1 tokens, prompt 0


@contextmanager
def singleton_mask_probe(model):
    """Diagnostic-only counterfactual: isolate the GDN mask's batch-size guard."""
    module = sys.modules[type(model.model.layers[0].linear_attn).__module__]
    original = module.apply_mask_to_padding_states

    def check(h, mask):
        if mask is not None and mask.shape[0] == 1 and mask.shape[1] > 1:
            return (h * mask[:,:,None]).to(h.dtype)
        return original(h, mask)

    module.apply_mask_to_padding_states = check
    try:
        yield
    finally:
        module.apply_mask_to_padding_states = original


def inspect(model, gen, dirs, extra, jobs, row, forced, *, mask_probe=False):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    from slow_mode_screen import per_example_write

    positions, modes, doses = zip(*jobs, strict=True)
    assert len(jobs) in (1,120)
    inputs = {k: v[list(positions)] for k,v in gen.inputs.items()}
    mask = inputs['attention_mask'][row].bool().cpu()
    width = len(mask)
    steps, paths = [], []
    pre, post, lm = [],[],[]
    layers = model.model.layers
    acts = [[] for _ in layers]
    coeff = [d if m>0 else -d if m<0 else 0. for m,d in zip(modes,doses,strict=True)]
    rowids = [abs(m)-1 if m else 0 for m in modes]
    dtype = next(model.parameters()).dtype
    want = coeff[row] * dirs[rowids[row]].to(dtype)
    assert len(forced) == 8 and not (set(forced) & gen.eos)
    # Force a ninth sentinel to make the model consume token eight. Never use model predictions as input.
    schedule = forced + [gen.pad_id]

    class Force(LogitsProcessor):
        def __call__(self, input_ids, scores):
            i = input_ids.shape[1]-width
            assert 0<=i<len(schedule)
            out = torch.full_like(scores,-torch.inf)
            out[:,schedule[i]] = 0
            return out

    def tensor(out):
        return out[0] if isinstance(out,tuple) else out

    def take(dst, out):
        x = tensor(out)
        dst.append(x[row].detach().cpu().clone())

    def forward_pre(_m,_args,kw):
        ids = kw['input_ids']
        m = kw['attention_mask']
        step = len(steps)
        pos = kw.get('position_ids')
        posrow = (pos if pos.ndim==2 else pos[0])[row].tolist() if pos is not None else None
        steps.append(dict(seq=ids.shape[1], tokens=ids[row].tolist(), mask=m[row].tolist(),
                          all_ones=bool(m.all()), cache=type(kw.get('past_key_values')).__name__,
                          use_cache=kw['use_cache'], position_ids=posrow))
        assert kw['use_cache'] and kw['past_key_values'] is not None
        assert (step==0 and ids.shape[1]==width) or (step>0 and ids[row].tolist()==[forced[step-1]])

    def gdn_pre(m,_args,kw):
        attn = kw.get('attention_mask')
        past = kw.get('cache_params')
        paths.append(dict(mask_supplied=attn is not None,
                          mask_applied=attn is not None and attn.shape[1]>1 and (attn.shape[0]>1 or mask_probe),
                          cache_has_recurrent_state=past.has_previous_state(m.layer_idx)))

    def head(_m,_args,out):
        lm.append(out[row,-1].detach().cpu().clone())

    with torch.inference_mode(), ExitStack() as hooks:
        def add(handle):
            hooks.callback(handle.remove)
        add(model.register_forward_pre_hook(forward_pre,with_kwargs=True))
        add(layers[0].linear_attn.register_forward_pre_hook(gdn_pre,with_kwargs=True))
        add(gen.block.register_forward_hook(lambda _m,_a,out:take(pre,out)))
        if any(modes):
            hooks.enter_context(per_example_write(gen.block,gen.rows[rowids],coeff,[9 if c else 0 for c in coeff]))
            # Hold for all nine forward calls, including the call consuming forced reply token 8.
            # The eight-step smoke would only reach the call that consumes token 7.
        # Use the same attached layers, row slicing, and broadcast kernel as the failed 120-row smoke.
        for _,(block,writes) in gen.extra_writes.items():
            ix = [i for i,(j,c) in enumerate(zip(rowids,coeff,strict=True)) if c and j in writes]
            if ix:
                hooks.enter_context(per_example_write(block,torch.stack([writes[rowids[i]] for i in ix]),
                                                     [coeff[i] for i in ix],batch_indices=ix))
        add(gen.block.register_forward_hook(lambda _m,_a,out:take(post,out)))
        for i,l in enumerate(layers):
            add(l.register_forward_hook(lambda _m,_a,out,i=i:take(acts[i],out)))
        add(model.get_output_embeddings().register_forward_hook(head))
        if mask_probe:
            hooks.enter_context(singleton_mask_probe(model))
        output = model.generate(**inputs,max_new_tokens=9,do_sample=False,num_beams=1,num_return_sequences=1,
                                use_cache=True,temperature=None,top_p=None,top_k=None,pad_token_id=gen.pad_id,
                                logits_processor=LogitsProcessorList([Force()]))
    assert output[row,width:].tolist()==schedule
    assert len(steps)==len(paths)==len(pre)==len(post)==len(lm)==9 and all(len(a)==9 for a in acts)
    assert not paths[0]['cache_has_recurrent_state'] and all(p['cache_has_recurrent_state'] for p in paths[1:])
    join = lambda seq: torch.cat(seq,dim=0).contiguous()
    hook_before, hook_after = join(pre), join(post)
    real = torch.cat([mask,torch.ones(8,dtype=torch.bool)])
    block_output = torch.stack([join(x)[real] for x in acts])
    assert torch.equal(block_output[16],hook_after[real])
    receipt = dict(jobs=jobs, row_order_before=[[i,*j] for i,j in enumerate(jobs)],
                   row_order_after=[[i,*j] for i,j in enumerate(jobs)], target=row, sorted_or_bucketed=False,
                   prompt_tokens=mask.sum().item(), pads=(~mask).sum().item(), padding_side=gen.tokenizer.padding_side,
                   prefill_batch_width=width, forced=forced, steps=steps, gdn_paths=paths, mask_probe=mask_probe,
                   hook_dtype=str(hook_before.dtype), device=str(gen.device), scalar=coeff[row], scalar_type='float',
                   cast_delta_dtype=str(want.dtype), broadcast_shape=[len(jobs),1,block_output.shape[-1]])
    return receipt, dict(block_output=block_output, hook_before=hook_before,hook_after=hook_after,
                         real=real, intended=want.cpu(), logits=torch.stack(lm))


@app.function(gpu='A100-40GB',cpu=2.0,memory=16384,timeout=630,retries=0,volumes={'/cache':cache})
def diagnosis():
    import torch
    from projections.domain_states import MODEL,REVISION,load_model
    from projections.persona_release import load_mode_choice
    from slow_mode_screen import BatchGenerator,read_train

    start = monotonic()
    train, sha = read_train(Path('/repo/data/bsbench/slow_mode_train_v1.jsonl'))
    manifest, dirs, extra, _ = load_mode_choice(FROZEN,train,sha,MODEL,REVISION)
    model,tok = load_model()
    name,_,suffix = manifest['protocols'][0]
    assert name == 'short'
    gen = BatchGenerator(model,tok,train,dirs,16,128,8,suffix=suffix,normalize=False,extra_writes=extra)
    linear = model.model.layers[0].linear_attn
    types = [getattr(l,'layer_type','unknown') for l in model.model.layers]
    schedule = [(p,s*m,0.5/item['divisor'] if p in (0,4) else 0.)
                for m,item in enumerate(manifest['vectors'],1) for s in (1,-1) for p in range(8)]
    schedule += [(p,0,0.) for p in range(8)]
    twin_i = schedule.index((4,-1,.5))
    agree_i = schedule.index((0,1,.5))
    OUT.mkdir(exist_ok=False)
    metadata = dict(revision=REVISION,torch=torch.__version__,attention=model.config._attn_implementation,
                    layer_types=types, gdn={k:str(getattr(linear,k).__name__) if getattr(linear,k) else None
                    for k in ('causal_conv1d_fn','causal_conv1d_update','chunk_gated_delta_rule','recurrent_gated_delta_rule')},
                    prompt_ids=gen.inputs['input_ids'].cpu().tolist(),prompt_attention_masks=gen.inputs['attention_mask'].cpu().tolist(),runs={})
    for tag,target,prompt,mode,dose,forced in [
        ('bare',twin_i,4,0,0.,TWIN),('persona',twin_i,4,-1,.5,TWIN),
        ('mean',twin_i,4,-4,.5,TWIN),('random',twin_i,4,-7,.5,TWIN),
        ('agree-bare',agree_i,0,0,0.,AGREED),('agree-persona',agree_i,0,1,.5,AGREED),
    ]:
        jobs = [(p,0,0.) for p,_,_ in schedule] if not mode else schedule.copy()
        jobs[target] = (prompt,mode,dose)
        tests = [('mixed',jobs,target,False),('single',[jobs[target]],0,False)]
        if tag in ('bare','persona'):
            tests.append(('single-mask-probe',[jobs[target]],0,True))
        for layout,js,row,probe in tests:
            label = f'{tag}-{layout}'
            print(f'LAYOUT_START {label} {monotonic()-start:.1f}s',flush=True)
            info,raw = inspect(model,gen,dirs,extra,js,row,forced,mask_probe=probe)
            file = OUT/f'{label}.pt'
            torch.save(raw,file)
            with file.open('rb') as f:
                info['sha256'] = file_digest(f,'sha256').hexdigest()
            metadata['runs'][label] = info
            (OUT/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
            cache.commit()
            print(f'LAYOUT_SAVED {label} {monotonic()-start:.1f}s',flush=True)
    print(f'LAYOUT_COMPLETE {OUT} {monotonic()-start:.1f}s',flush=True)


@app.local_entrypoint()
def main():
    diagnosis.remote()
