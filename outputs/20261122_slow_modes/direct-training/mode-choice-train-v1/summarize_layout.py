"""Validate exact layout traces and render the per-position/layer diagnostics. -- PI/OpenAI"""
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

import torch


def main(src, out):
    meta = json.loads((src/'metadata.json').read_text())
    expected = 14
    assert len(meta['runs']) == expected, meta['runs'].keys()
    data = {}
    for key, run in meta['runs'].items():
        p=src/f'{key}.pt'
        with p.open('rb') as f:
            assert file_digest(f,'sha256').hexdigest()==run['sha256']
        data[key]=torch.load(p,weights_only=True,map_location='cpu')
    detail = dict(conditions={},mask_probe={})
    text=[]

    def pos(p,nprompt):
        return f'P{p+1}' if p<nprompt else f'R{p-nprompt+1}'

    def difference(m,s):
        m,s=m.float(),s.float()
        d=m-s
        a=d.abs().amax(-1)
        return a, a/s.abs().amax(-1).clamp_min(1e-20), d.norm(dim=-1)/s.norm(dim=-1).clamp_min(1e-20)

    def compare_logits(m,s):
        result=[]
        for i,(x,y) in enumerate(zip(m.float(),s.float(),strict=True)):
            d=(x-y).abs()
            top=x.topk(20).indices
            ytop=y.topk(20).indices
            union=torch.cat((top,ytop)).unique()
            result.append(dict(position='P-last' if i==0 else f'R{i}', top20_union_n=len(union),
                               top20_union_max=float(d[union].max()), all_max=float(d.max()),
                               full_vocab_argmax_diff_token=int(d.argmax()),
                               top20_union_mean=float(d[union].mean()), all_rms=float(d.square().mean().sqrt()),
                               mixed_argmax=int(x.argmax()), singleton_argmax=int(y.argmax())))
        return result

    def hook(key,writer):
        raw,r=data[key],meta['runs'][key]
        n=r['prompt_tokens']
        pre,post=raw['hook_before'],raw['hook_after']
        want=raw['intended']
        d=post.float()-pre.float()
        mag=d.norm(dim=1)
        norm=want.float().norm()
        eq=(post == pre+want).all(dim=1)
        cos=(d@want.float())/(mag*norm) if norm else torch.full_like(mag,float('nan'))
        ratios=mag/norm if norm else torch.full_like(mag,float('nan'))
        assert len(d)==r['pads']+n+8
        result={}
        for group,ix in [('pad',slice(0,r['pads'])),('prompt',slice(r['pads'],r['pads']+n)),('reply',slice(r['pads']+n,None))]:
            if len(mag[ix])==0: continue
            result[group]=dict(positions=len(mag[ix]),nonzero=int(mag[ix].count_nonzero()),
                               delta_norm_min=float(mag[ix].min()), delta_norm_max=float(mag[ix].max()),
                               rounded_add_exact=int(eq[ix].sum()),
                               cosine=[float(cos[ix].min()),float(cos[ix].max())] if norm else None,
                               norm_ratio=[float(ratios[ix].min()),float(ratios[ix].max())] if norm else None)
            i0=ix.start
            for j,(a,b,c,e) in enumerate(zip(mag[ix],cos[ix],ratios[ix],eq[ix],strict=True)):
                pp = f'pad{j+1}' if group=='pad' else pos(i0+j-r['pads'],n)
                writer.writerow([key,group,pp,float(a),float(b) if norm else '',float(c) if norm else '',bool(e)])
        return result

    with (out/'layout-position-differences.csv').open('w') as lf, (out/'layout-hook-positions.csv').open('w') as hf, (out/'layout-logit-positions.csv').open('w') as gf:
        lw=csv.writer(lf); hw=csv.writer(hf); gw=csv.writer(gf)
        lw.writerow(['condition','block','position','max_abs_delta','relative_linf','relative_l2'])
        hw.writerow(['run','region','position','delta_norm','cosine','norm_ratio','exact_BF16_add'])
        fields = ['position','top20_union_n','top20_union_max','all_max','full_vocab_argmax_diff_token','top20_union_mean','all_rms','mixed_argmax','singleton_argmax']
        gw.writerow(['condition',*fields])
        base={}
        for cond in ('bare','persona','mean','random','agree-bare','agree-persona','bare-mask-probe','persona-mask-probe'):
            probe=cond.endswith('-mask-probe')
            name=cond.removesuffix('-mask-probe')
            km,ks=f'{name}-mixed',f'{name}-single'+('-mask-probe' if probe else '')
            m,s=data[km],data[ks]
            mr,sr=meta['runs'][km],meta['runs'][ks]
            assert mr['forced']==sr['forced'] and mr['pads']==sr['pads'] and mr['prompt_tokens']==sr['prompt_tokens']
            step_keys = ('seq','tokens','mask','cache','use_cache','position_ids')
            assert all(all(ms[k]==ss[k] for k in step_keys) for ms,ss in zip(mr['steps'],sr['steps'],strict=True))
            assert torch.equal(m['real'],s['real'])
            n=mr['prompt_tokens']
            a,ri,r2=difference(m['block_output'],s['block_output'])
            logits=compare_logits(m['logits'],s['logits'])
            summary=dict(first_nonzero=None,first_gt_bare=None,layer0_max=float(a[0].max()),all_layers_max=float(a.max()),
                         final_block_max=float(a[-1].max()),logits=logits,
                         prehook_max=float((m['hook_before'].float()-s['hook_before'].float()).abs()[m['real']].max()))
            ix=(a>0).nonzero()
            if ix.numel():
                j,p=ix[0].tolist()
                summary['first_nonzero']=[j,pos(p,n),float(a[j,p])]
            if cond in ('bare','agree-bare'):
                base[cond]=a
            if cond in ('persona','mean','random','agree-persona'):
                b=base['agree-bare' if cond.startswith('agree') else 'bare']
                assert torch.equal(a[:6],b[:6]), 'Block <6 changes when only layers >=6 are written'
                ix=(a>b).nonzero()
                if ix.numel():
                    j,p=ix[0].tolist()
                    summary['first_gt_bare']=[j,pos(p,n),float(a[j,p]),float(b[j,p])]
                if cond in ('persona','mean','random','agree-persona'):
                    ix=((a>b)&(torch.arange(len(a))[:,None]>=16)).nonzero()
                    if ix.numel():
                        j,p=ix[0].tolist()
                        summary['first_gt_bare_at_or_after16']=[j,pos(p,n),float(a[j,p]),float(b[j,p])]
            for j in range(a.shape[0]):
                for p,(d,r,u) in enumerate(zip(a[j],ri[j],r2[j],strict=True)):
                    lw.writerow([cond,j,pos(p,n),float(d),float(r),float(u)])
            for r in logits:
                gw.writerow([cond,*(r[k] for k in fields)])
            summary['hook']={k:hook(k,hw) for k in (km,ks)}
            detail['conditions'][cond]=summary
            if probe: continue
            text += [f'##### {cond}', '', '| Block / logits | Max Δ∞ | Max relative Δ∞ | Max relative Δ₂ | Position of max Δ∞ / top-20 union Δ∞ |',
                     '|:--|--:|--:|--:|:--|']
            for j in range(a.shape[0]):
                text.append(f'| {j} | {a[j].max():.6g} | {ri[j].max():.4g} | {r2[j].max():.4g} | {pos(int(a[j].argmax()),n)} |')
            for r in logits:
                text.append(f'| Logits {r["position"]} | {r["all_max"]:.6g} | — | — | {r["top20_union_max"]:.6g} |')
            text.append('')
    (out/'layout-summary.json').write_text(json.dumps(detail,indent=2)+'\n')
    (out/'layout-tables.md').write_text('\n'.join(text).rstrip()+'\n')
    print('LAYOUT_SUMMARY_PASS', len(data),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
