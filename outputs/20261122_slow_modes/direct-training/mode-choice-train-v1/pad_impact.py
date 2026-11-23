"""Matched old/fixed hook diagnostic on fixed TRAIN reply tokens. No free generation. -- PI/OpenAI"""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import monotonic

import modal

sys.path.insert(0, str(Path.cwd()/'scripts/bsbench' if modal.is_local() else Path('/repo/scripts/bsbench')))
from run_modal import cache, image

app = modal.App('steering-lite-mode-choice-pad-impact', image=image)
OUT = Path('/cache/domain/mode-choice-train-v1-pad-impact')
FROZEN = Path('/cache/domain/mode-choice-train-v1-frozen')
METHODS = {1:'persona-held', 4:'mean-held', 7:'random-held'}


def capture(gen,jobs,prefixes,tag,*,fixed):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    from slow_mode_screen import per_example_write, real_token_mask

    indices,modes,doses=zip(*jobs,strict=True)
    inputs={k:v[list(indices)] for k,v in gen.inputs.items()}
    real=inputs['attention_mask'].bool().cpu()
    width=real.shape[1]
    target=torch.tensor([[*prefixes[p],gen.pad_id] for p in indices],device=gen.device)
    assert target.shape==(len(jobs),9)
    coef=[d if m>0 else -d if m<0 else 0. for m,d in zip(modes,doses,strict=True)]

    class Force(LogitsProcessor):
        def __call__(self,input_ids,scores):
            i=input_ids.shape[1]-width
            return torch.full_like(scores,-torch.inf).scatter_(1,target[:,i,None],0.)

    model=gen.model
    layers=model.model.layers
    acts=[[None]*9 for _ in layers]; calls=[0]*len(layers); lm=[]; pad={}

    def save_act(layer,output):
        x = output[0] if isinstance(output,tuple) else output
        i=calls[layer]; calls[layer]+=1
        acts[layer][i]=x.detach().cpu().clone()

    pad_pre=[]
    with torch.inference_mode(),ExitStack() as hooks:
        def add(h): hooks.callback(h.remove)
        token_mask=hooks.enter_context(real_token_mask(model,inputs['attention_mask'],gen.pad_id)) if fixed else None
        if any(modes):
            def before(_m,_a,out):
                if not pad_pre:
                    pad_pre.append(out.detach().cpu().clone())
            def after(_m,_a,out):
                if not pad:
                    pre=pad_pre[0]; post=out.detach().cpu()
                    changed=(pre.view(torch.int16)!=post.view(torch.int16)).any(-1)
                    pad['pad_positions_changed']=((~real)&changed).sum(1).tolist()
                    if fixed:
                        assert not any(pad['pad_positions_changed'])
            add(gen.block.register_forward_hook(before))
            hooks.enter_context(per_example_write(gen.block,gen.rows[[abs(m)-1 for m in modes]],coef,token_mask=token_mask))
            add(gen.block.register_forward_hook(after))
        for i,l in enumerate(layers):
            add(l.register_forward_hook(lambda _m,_a,o,i=i:save_act(i,o)))
        add(model.get_output_embeddings().register_forward_hook(lambda _m,_a,o:lm.append(o[:,-1,:].detach().cpu().clone())))
        out=model.generate(**inputs,max_new_tokens=9,do_sample=False,num_beams=1,num_return_sequences=1,
                           use_cache=True,temperature=None,top_p=None,top_k=None,pad_token_id=gen.pad_id,
                           logits_processor=LogitsProcessorList([Force()]))
    assert torch.equal(out[:,width:],target) and calls==[9]*len(layers) and len(lm)==9,tag
    return dict(acts=acts,lm=lm,real=real,pad=pad.get('pad_positions_changed',[0]*len(jobs)))


def compare(a,b,jobs,ix,selected):
    import torch
    L=len(a['acts']); n=len(jobs)
    assert torch.equal(a['real'],b['real'][ix])
    rows=[]
    for j,(pid,mode,dose) in enumerate(jobs):
        rows.append(dict(prompt_index=pid,signed_mode=mode,magnitude=dose,pad=int((~a['real'][j]).sum()),
                         old_pad_writes=a['pad'][j],fixed_pad_writes=b['pad'][ix[j]],
                         kind='selected' if mode and dose==selected[str(mode)] else ('low' if mode else 'bare'),
                         layers=[], logits=[]))
    for l,(ax,bx) in enumerate(zip(a['acts'],b['acts'],strict=True)):
        # Store every layer and real position's L∞ error, then discard the comparison tensors.
        for t,(x,y) in enumerate(zip(ax,bx,strict=True)):
            y=y[ix]
            d=(x.float()-y.float()).abs().amax(-1)
            assert len(d)==n
            for j,row in enumerate(rows):
                if t==0:
                    row['layers'].append(d[j,a['real'][j]].tolist())
                else:
                    row['layers'][l].append(float(d[j,0]))
    for t,(x,y) in enumerate(zip(a['lm'],b['lm'],strict=True)):
        x,y=x.float(),y[ix].float()
        delta=(x-y).abs()
        at=x.topk(20).indices; bt=y.topk(20).indices
        top=delta.gather(1,torch.cat((at,bt),dim=1)).amax(1)
        ma=delta.amax(1)
        for j,row in enumerate(rows):
            row['logits'].append(dict(position=t,top20=float(top[j]),vocabulary=float(ma[j]),
                                      a_argmax=int(at[j,0]),b_argmax=int(bt[j,0])))
    return rows


@app.function(gpu='A100-40GB',cpu=2.0,memory=16384,timeout=630,retries=0,volumes={'/cache':cache})
def remote(prefixes,selected):
    import torch
    from projections.domain_states import MODEL,REVISION,load_model
    from projections.persona_release import load_mode_choice
    from slow_mode_screen import BatchGenerator,read_train
    t=monotonic()
    torch.set_num_threads(2)
    train,sha=read_train(Path('/repo/data/bsbench/slow_mode_train_v1.jsonl'))
    data,dirs,_,_=load_mode_choice(FROZEN,train,sha,MODEL,REVISION)
    model,tok=load_model()
    gen=BatchGenerator(model,tok,train,dirs,16,128,9,suffix=data['protocols'][0][2],normalize=False)
    assert len(prefixes)==8 and all(len(p)==8 and not set(p)&gen.eos for p in prefixes)
    assert set(selected)=={'1','-1','4','-4','7','-7'}
    jobs=[(p,m,d) for mode in METHODS for m in (-mode,mode) for d in (.5,selected[str(m)]) for p in range(8)]
    assert len(jobs)==96
    old=capture(gen,jobs,prefixes,'old',fixed=False)
    print('PAD_OLD_CAPTURED',monotonic()-t,flush=True)
    new=capture(gen,jobs,prefixes,'fixed',fixed=True)
    measured=compare(old,new,jobs,list(range(len(jobs))),selected)
    del old,new
    wide=[(p,0,0.) for p in range(8)]*12
    small=[(p,0,0.) for p in range(8)]
    b0=capture(gen,wide,prefixes,'bare 96',fixed=True)
    b1=capture(gen,small,prefixes,'bare 8',fixed=True)
    yardstick=compare(b1,dict(acts=[[z[:8] for z in layer] for layer in b0['acts']],lm=[z[:8] for z in b0['lm']],
                             real=b0['real'][:8],pad=b0['pad'][:8]),small,list(range(8)),selected)
    lengths=gen.inputs['attention_mask'].sum(1).tolist()
    assert min(lengths)!=max(lengths)
    OUT.mkdir(exist_ok=False)
    (OUT/'pad-impact.json').write_text(json.dumps(dict(selected=selected,prefixes=prefixes,lengths=lengths,
                         model=MODEL,revision=REVISION,hook_shape=96,bare_shapes=[8,96],rows=measured,yardstick=yardstick,
                         seconds=monotonic()-t),separators=(',',':'))+'\n')
    cache.commit()
    print('PAD_IMPACT_COMPLETE',OUT,monotonic()-t,flush=True)


@app.local_entrypoint()
def main():
    p=Path(__file__).resolve().parent.parent/'persona-coordinate-release'
    archived=json.loads((p/'persona-release-train-v1/short-bare.json').read_text())
    scores=json.loads((p/'judge/train-scores.json').read_text())['cells']
    prefixes=[r['reply_ids'][:8] for r in archived['replies']]
    best={str(sign*i):max((r for r in scores if r['protocol']=='short' and r['method']==name
                          and r['sign']==sign and r['other']<=1.25), key=lambda r:r['effect'])['dose']
          for i,name in METHODS.items() for sign in (-1,1)}
    remote.remote(prefixes,best)
