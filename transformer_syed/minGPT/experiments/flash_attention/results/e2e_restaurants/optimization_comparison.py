"""Explicit default, individual and joint measurements; original snapshots stay immutable."""
import argparse
import gc
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics as st
import sys
import matrix as m
from protocol import SEEDS, WORKLOADS, materialize, uid
s=m.s
HERE=Path(__file__).resolve().parent

# Retained CLI rank/alpha/LR/batch defaults, with the E2E pipeline's length and targets.
DEFAULT_LORA=dict(method='lora',rank=4,scale=2.,lr=1e-3,targets='attention',dropout=0.,weight_decay=0.,batch=4,microbatch=4,length=256)
DEFAULT_ATTENTION=dict(backend='fa1',bm=16,bn=32,warps=4,cache_mode='off')
EAGER=dict(backend='eager',bm=16,bn=32,warps=4,cache_mode='off')
CASES=[('baseline_untuned','Full tuning / eager / no cache: fixed defaults'),
       ('baseline','Full tuning / eager / no cache: study control'),
       ('lora_untuned','LoRA only: fixed defaults'),('attention_untuned','Attention only: fixed 16/32/4 tiles'),
       ('cache_untuned','Cache only: fixed dynamic cache'),('all_untuned','All three: fixed defaults'),
       ('lora_tuned','LoRA only: Ax-selected'),('attention_tuned','Attention only: individually selected'),
       ('cache_tuned','Cache only: individually selected'),
       ('all_individual','All three: carry over standalone selections'),
       ('all_conditional','All three: select serving factors individually on LoRA'),
       ('all_joint','All three: jointly selected serving factors on LoRA')]

def cases(picks,workload):
    off=next(p for p in picks if p['lora']=='off' and p['workload']==workload)
    best=next(p for p in picks if p['lora']=='best' and p['workload']==workload)
    def chosen(p,a,c):return materialize(dict(lora='best',attention=a,cache=c),p)
    return dict(baseline_untuned=('default_full',dict(EAGER)),baseline=('off',dict(EAGER)),
        lora_untuned=('default_lora',dict(EAGER)),attention_untuned=('off',dict(DEFAULT_ATTENTION)),
        cache_untuned=('off',dict(EAGER,cache_mode='dynamic')),
        all_untuned=('default_lora',dict(DEFAULT_ATTENTION,cache_mode='dynamic')),
        lora_tuned=('best',dict(EAGER)),attention_tuned=('off',chosen(off,'best','off')),
        cache_tuned=('off',chosen(off,'off','best')),all_individual=('best',chosen(off,'best','best')),
        all_conditional=('best',chosen(best,'best','best')),all_joint=('best',best['joint']['best']))

def verify(run):
    from runner import integrity
    integrity(run)
    manifest=json.loads((HERE/'COMPARISON_SOURCE_SHA256.json').read_text())
    repo=HERE.parents[3]
    for name,digest in manifest.items():
        assert hashlib.sha256((repo/name).read_bytes()).hexdigest()==digest,name
    spec=json.loads((HERE/'COMPARISON_SPEC.json').read_text())
    assert spec['default_lora']==DEFAULT_LORA
    assert spec['cases']==[key for key,_ in CASES]

def prepare(run):
    out=run/'comparison';out.mkdir(exist_ok=True)
    results=[]
    for label,cfg in [('default_full',dict(DEFAULT_LORA,method='full')),('default_lora',DEFAULT_LORA)]:
        for seed in SEEDS:
            r=s.trial(out,cfg,9600,seed)
            r['checkpoint_sha256']=hashlib.sha256(Path(r['checkpoint']).read_bytes()).hexdigest()
            s.write(out/'trials'/s.uid(dict(config=cfg,examples=9600,seed=seed))/'result.json',r)
            results.append(dict(label=label,**r))
    s.write(out/'default_training.json',dict(complete=True,results=results))

def load(run,label,seed):
    if label in ('off','best'):return m.load_model(run,label,seed).eval()
    cfg=dict(DEFAULT_LORA,method='full' if label=='default_full' else 'lora')
    out=run/'comparison'
    r=json.loads((out/'trials'/s.uid(dict(config=cfg,examples=9600,seed=seed))/'result.json').read_text())
    assert hashlib.sha256(Path(r['checkpoint']).read_bytes()).hexdigest()==r['checkpoint_sha256']
    return s.selected_model(out,cfg,seed).eval()

def measure(run,shard):
    seed=SEEDS[shard//3];batch=(1,4,8)[shard%3];out=run/'comparison'
    path=out/f'measurements-{shard}.json';rows=m.read(path) if path.exists() else [];done={r['id'] for r in rows}
    picks=m.read(run/'serving_selection.json');assert picks['frozen_before_confirmation']
    # Identical held-out synthetic prompts for every case, distinct from calibration.
    for wi,w in enumerate(WORKLOADS):
        if w['batch']!=batch:continue
        options=cases(picks['selections'],w)
        order=list(options);random.Random(92117+seed+wi).shuffle(order)
        prompt=s.torch.randint(0,50257,(batch,w['prompt_tokens']),generator=s.torch.Generator().manual_seed(987+wi)).cuda()
        for key in order:
            identity=uid(dict(case=key,seed=seed,workload=w))
            if identity in done:continue
            label,cfg=options[key]
            if cfg is None:cell=dict(config=None,status='unavailable',wall_ms=None,samples=[])
            else:
                model=load(run,label,seed)
                ref=m.reference(model,prompt,w)
                cell=m.measure(model,prompt,w,cfg,ref,7)
                del model,ref;gc.collect();s.torch.cuda.empty_cache()
            rows.append(dict(id=identity,case=key,label=label,seed=seed,workload=w,
                job=__import__('os').environ.get('SLURM_JOB_ID'),gpu=s.torch.cuda.get_device_name(),**cell))
            s.write(path,rows)
        del prompt

def quality(run,shard):
    import task
    seed=SEEDS[shard];out=run/'comparison';path=out/f'quality-{shard}.json'
    rows=m.read(path) if path.exists() else [];done={r['case'] for r in rows}
    canonical=dict(batch=1,prompt_tokens=128,new_tokens=32)
    options=cases(m.read(run/'serving_selection.json')['selections'],canonical)
    for key,(label,cfg) in options.items():
        if key in done:continue
        if cfg is None:r=dict(case=key,label=label,seed=seed,status='unavailable',metrics=None)
        else:
            model=load(run,label,seed);m.configure(model,cfg,canonical)
            nll=s.nll(model,s.data(256,'validation'))
            metrics,outputs=task.evaluate(model,s.load_rows(s.data_path('test')),s.tokenizer,s.torch,config=cfg,configure=m.configure)
            r=dict(case=key,label=label,seed=seed,config=cfg,status='measured',validation_nll=nll,metrics=metrics,outputs=outputs)
            del model;gc.collect();s.torch.cuda.empty_cache()
        rows.append(r);s.write(path,rows)

def aggregate(rows):
    result=[]
    for w in WORKLOADS:
        group=[r for r in rows if r['workload']==w]
        baseline={r['seed']:r for r in group if r['case']=='baseline'}
        for key,_ in CASES:
            rr=[r for r in group if r['case']==key]
            if not rr:continue
            passing=[r for r in rr if r['status']=='ok' and r.get('logits_pass') and r.get('tokens_equal')
                     and len(r.get('samples',[]))==7 and r.get('wall_ms',0)>0]
            complete=len(rr)==3 and len(passing)==3 and {r['seed'] for r in rr}==set(SEEDS)
            ratios=[baseline[r['seed']]['wall_ms']/r['wall_ms'] for r in passing
                    if r['seed'] in baseline and baseline[r['seed']]['status']=='ok'
                    and baseline[r['seed']].get('logits_pass') and baseline[r['seed']].get('tokens_equal')
                    and len(baseline[r['seed']].get('samples',[]))==7]
            result.append(dict(case=key,**w,passing_seeds=len(passing),measured_seeds=len(rr),
                median_ms=st.median(r['wall_ms'] for r in rr if r.get('wall_ms') is not None) if any(r.get('wall_ms') is not None for r in rr) else None,
                peak_MiB=st.median(st.median(x['peak_allocated_bytes'] for x in r['samples']) for r in rr if r.get('samples'))/2**20 if any(r.get('samples') for r in rr) else None,
                speedup=st.median(ratios) if complete and len(ratios)==3 else None))
    return result

def interactions(rows):
    result=[]
    for w in WORKLOADS:
        for seed in SEEDS:
            group={r['case']:r for r in rows if r['workload']==w and r['seed']==seed}
            a,b=group.get('all_individual'),group.get('all_joint')
            if a is None or b is None:continue
            valid=all(r['status']=='ok' and r.get('logits_pass') and r.get('tokens_equal') and len(r.get('samples',[]))==7 and r.get('wall_ms',0)>0 for r in (a,b))
            result.append(dict(seed=seed,**w,passing=valid,individual_ms=a.get('wall_ms'),joint_ms=b.get('wall_ms'),
                individual_over_joint=a['wall_ms']/b['wall_ms'] if valid else None,
                settings_differ=a['config']!=b['config'],individual_config=json.dumps(a['config'],sort_keys=True),joint_config=json.dumps(b['config'],sort_keys=True)))
    return result

def report(root):
    from comparison_report import build
    return build(root)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','measure','quality','confirm','report'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--shard',type=int,default=0);a=p.parse_args();run=a.out.resolve()
    verify(run)
    if a.stage=='report':
        report(run.parent)
        assert m.read(run/'comparison/STATUS.json')['status']=='COMPLETE'
        return
    plan=m.read(run/'search_plan.json');s.TASK='e2e';s.PRECISION=plan['precision'];s.setup();m.install_capacity_cache()
    if a.stage=='prepare':prepare(run)
    elif a.stage=='measure':measure(run,a.shard)
    elif a.stage=='confirm':
        for shard in [a.shard,a.shard+3,a.shard+6]:measure(run,shard)
        quality(run,a.shard)
    else:quality(run,a.shard)
if __name__=='__main__':main()
