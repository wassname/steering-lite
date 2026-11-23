"""TRAIN-only paired held/release curves with exact-prefix clean-cache controls. — PI/OpenAI"""
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch
from loguru import logger
from safetensors import safe_open

from data import GEN
from slow_mode_screen import BatchGenerator
from steering_lite import Vector
from .heldout_replay import save
from .long_protocol import SUFFIX, long_reply
from .text_replay import read_text

BASIS_SHA = '8e23f2b9bededd6ead09b02a3e189ac900c41026f51dd53428d2ec49cbea14c6'
GRID = tuple(sorted({.5, 1., 2., 8., 32.} | {2**(k/6) for k in (10, 14, 22, 26, 34, 38)}))
METHODS = (('persona-held', 1, None), ('persona-r64', 1, 64), ('mean-held', 2, None),
           ('mean-r32', 2, 32), ('mean-r64', 2, 64), ('random-held', 3, None), ('random-r64', 3, 64))


@torch.inference_mode()
def clean_continuations(gen, items, prefix):
    """Fresh prefill on the same prompt and exact forced prefix; no activation hook."""
    results = [None] * len(items)
    eligible = [(i, r) for i,r in enumerate(items) if len(r['reply_ids']) >= prefix]
    if not eligible:
        return results
    seqs = [r['prompt_ids'] + r['reply_ids'][:prefix] for _,r in eligible]
    width = max(map(len, seqs))
    ids = torch.tensor([[gen.pad_id]*(width-len(s))+s for s in seqs], device=gen.device)
    mask = torch.tensor([[0]*(width-len(s))+[1]*len(s) for s in seqs], device=gen.device)
    ans = gen.model.generate(input_ids=ids, attention_mask=mask, do_sample=False, use_cache=True,
                            temperature=None, top_p=None, top_k=None, pad_token_id=gen.pad_id,
                            max_new_tokens=gen.limit-prefix)
    assert torch.equal(ans[:,:width],ids)
    for (i,r),new in zip(eligible,ans[:,width:].tolist(),strict=True):
        end = next((j for j,t in enumerate(new) if t in gen.eos),len(new))
        tok = new[:end]
        results[i] = dict(prefix_ids=r['reply_ids'][:prefix], continuation_ids=tok,
                          ended_eos=end<len(new), text=gen.tokenizer.decode(tok,skip_special_tokens=True))
    return results


def load_inputs(basis, mean, random):
    assert sha256(basis.read_bytes()).hexdigest() == BASIS_SHA
    with safe_open(basis, framework='pt') as f:
        persona=f.get_tensor('layer_16.write_unit_rows')[0]
        read=f.get_tensor('layer_16.read_covectors')[0]
    dirs=[persona.bfloat16()]
    for path in (mean, random):
        vec=Vector.load(str(path)); row=vec.stacked[16]['v']
        assert row.shape==(1,len(persona)) and vec.cfg.dtype==torch.bfloat16
        dirs.append(row[0].to(vec.cfg.dtype))
    return torch.stack(dirs), read


def run_train(model, tokenizer, train, dirs, read, out: Path, checkpoint, *, grid=GRID, protocols=None):
    if protocols is None:
        protocols=(('short',GEN['max_new_tokens'],GEN['suffix']),('long',512,SUFFIX))
    out.mkdir(parents=True,exist_ok=False)
    n, started=len(train),monotonic()
    for name,cap,suffix in protocols:
        gen=BatchGenerator(model,tokenizer,train,dirs,16,128,cap,suffix=suffix,normalize=False)
        baseline=gen([(i,0,0.) for i in range(2*n)])
        axes_by_dir = (torch.stack((read, dirs[0].float()),dim=1),
                       dirs[1].float()[:,None],dirs[2].float()[:,None])
        refs = [[read_text(model,b,{16:axes}) for b in baseline[:n]] for axes in axes_by_dir]
        save(out/f'{name}-bare.json',dict(train=train, replies=baseline, cap=cap, suffix=suffix))
        for idx,dose in enumerate(grid):
            settings=[(m,j,stop,sgn) for m,j,stop in METHODS for sgn in (1,-1)]
            answers=gen([(i,sgn*j,dose) for m,j,stop,sgn in settings for i in range(2*n)],
                        [cap if stop is None else stop for m,j,stop,sgn in settings for i in range(2*n)])
            cells={(m,s):answers[k*2*n:(k+1)*2*n] for k,(m,_,_,s) in enumerate(settings)}
            records=[]
            for method,j,stop,sign in settings:
                replies=cells[method,sign]
                rec=dict(method=method,sign=sign,dose=dose,stop=stop,replies=replies)
                if stop is not None:
                    held=cells[method.split('-')[0]+'-held',sign]
                    mismatch=[i for i,(r,h) in enumerate(zip(replies,held,strict=True)) if r['reply_ids'][:stop]!=h['reply_ids'][:stop]]
                    rec['prefix_mismatches']=mismatch
                    rec['written_emission_steps']=[min(stop,len(r['reply_ids'])+int(r['ended_eos'])) for r in replies]
                    if mismatch:
                        logger.warning('Released prefix differs from held: protocol={} dose={} method={} sign={} questions={}',name,dose,method,sign,mismatch)
                    if method.startswith('mean-'):
                        rec['clean_cache']=clean_continuations(gen,replies,stop)
                axes=axes_by_dir[j-1]
                bare_reads=refs[j-1]
                shifted=[]
                for b,r in zip(bare_reads,replies[:n],strict=True):
                    y=read_text(model,r,{16:axes}); n_common=min(len(y),len(b))
                    lo=stop or 0
                    shifted.append(dict(common_tokens=n_common, full_shift=(y[:n_common]-b[:n_common]).mean(0).tolist() if n_common else None,
                        after_release_shift=(y[lo:n_common]-b[lo:n_common]).mean(0).tolist() if n_common>lo else None,
                        late_shift=(y[255:n_common]-b[255:n_common]).mean(0).tolist() if n_common>255 else None))
                rec['readback']=shifted
                records.append(rec)
            save(out/f'{name}-dose-{idx:02d}.json',records)
            checkpoint()
            logger.info('PERSONA_RELEASE_TRAIN protocol={} signed_cells={} dose={} seconds={:.1f}',name,len(records),dose,monotonic()-started)
    save(out/'complete.json',dict(cohort='train',protocols=protocols,grid=list(grid),seconds=monotonic()-started))
    checkpoint()
