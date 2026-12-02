"""Ax training search followed by the full frozen optimization comparison matrix."""
import argparse
import gc
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MATRIX=ROOT/'experiments/optimization_matrix'
sys.path.insert(0,str(HERE))
from policy import POLICY,accepts_norms,config as to_config
spec=importlib.util.spec_from_file_location('matrix_extension',MATRIX/'study.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
s=m.s
# matrix inserts its own engine paths; this module uses explicit imports for Ax/report helpers.


def install_reference(model):
    import mingpt.tiled_attention as original
    torch=s.torch
    def accurate(q,k,v,past=0):
        with torch.autocast('cuda',enabled=False):
            nq,nk=q.size(2),k.size(2)
            mask=torch.arange(nk,device=q.device)[None,:] <= past+torch.arange(nq,device=q.device)[:,None]
            scores=(q.double()@k.double().transpose(-2,-1))*q.size(-1)**-.5
            return (scores.masked_fill(~mask,-torch.inf).softmax(-1)@v.double()).to(q.dtype)
    original.tiled_attention_fp32=accurate
    model.set_attention_backend('tiled_fp32')
    return accurate


def numerical(got,reference):
    torch=s.torch
    a,b=got.float(),reference.float()
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:return dict(finite=False,relative_l2=None,scaled_max=None,passed=False)
    error=a-b
    relative_l2=float(torch.linalg.vector_norm(error)/torch.linalg.vector_norm(b).clamp_min(1.))
    scaled_max=float(error.abs().max()/b.abs().max().clamp_min(1.))
    passed=accepts_norms('fp16',relative_l2,scaled_max,finite) if s.PRECISION=='fp16' else bool(torch.allclose(a,b,atol=POLICY['fp32_model_atol'],rtol=POLICY['fp32_model_rtol']))
    return dict(finite=finite,relative_l2=relative_l2,scaled_max=scaled_max,passed=passed)


def reference(model,prompt,workload):
    from experiments.kv_cache.benchmark import timed_generate
    m.configure(model,dict(m.ATTENTION[0],cache_mode='off'),workload)
    with s.torch.inference_mode():
        eager=model(prompt,last_token_only=True)[0].detach().clone()
        output,_=timed_generate(model,prompt,workload['new_tokens'],False)
        install_reference(model)
        accurate=model(prompt,last_token_only=True)[0].detach().clone()
    return accurate,output.detach().clone(),eager


_original_measure=m.measure

def measure(model,prompt,workload,configuration,ref,repeats):
    # Existing timing checks still require exact tokens. Numerical eligibility uses
    # the predeclared FP64-attention reference instead of eager FP16 intermediates.
    cell=_original_measure(model,prompt,workload,configuration,ref,repeats)
    if cell.get('wall_ms') is None:return cell
    try:
        m.configure(model,configuration,workload)
        with s.torch.inference_mode():
            got=model(prompt,last_token_only=True)[0]
            audit=numerical(got,ref[0])
            cell['legacy_logits_pass']=bool(s.torch.allclose(got,ref[2],atol=3e-4,rtol=3e-4))
            cell['numerical']=audit
            cell['logits_pass']=audit['passed']
            cell['status']='ok' if audit['passed'] and cell['tokens_equal'] else 'parity_failed'
    finally:
        import cache
        cache.enable(model,False)
    return cell


def kernel_audit(out):
    torch=s.torch
    import attention
    records=[]
    dtype=torch.float16 if s.PRECISION=='fp16' else torch.float32
    # Calibration and independent check seeds; tolerance constants never fitted.
    for seed in (20261116,314159):
        torch.manual_seed(seed)
        for bm,bn,warps in itertools.product((16,32),(32,64),(4,8)):
            s.configure_attention('fa1',bm,bn,warps)
            for nq,past in ((35,0),(1,35),(7,35),(1,895)):
                for scale in (.25,1.,2.):
                    q=torch.randn(1,2,nq,64,device='cuda',dtype=dtype)*scale
                    k=torch.randn(1,2,nq+past,64,device='cuda',dtype=dtype)*scale
                    v=torch.randn_like(k)
                    mask=torch.arange(nq+past,device='cuda')[None,:]<=past+torch.arange(nq,device='cuda')[:,None]
                    ref=((q.double()@k.double().transpose(-2,-1))*.125).masked_fill(~mask,-torch.inf).softmax(-1)@v.double()
                    got=attention.attention(q,k,v,past)
                    atol=POLICY[s.PRECISION+'_kernel_atol'];rtol=POLICY[s.PRECISION+'_kernel_rtol']
                    passed=bool(torch.allclose(got.double(),ref,atol=atol,rtol=rtol))
                    records.append(dict(seed=seed,bm=bm,bn=bn,warps=warps,nq=nq,past=past,scale=scale,
                        max_abs_error=float((got.double()-ref).abs().max()),passed=passed))
    # A deliberately corrupted output must fail the acceptance rule.
    bad=ref+1.
    negative_rejected=not bool(torch.allclose(bad,ref,atol=atol,rtol=rtol))
    # Whole-model policy must also reject a material output perturbation.
    norm_negative_rejected=not numerical(s.torch.ones(1,10,device='cuda')*1.1,s.torch.ones(1,10,device='cuda'))['passed']
    # Real pretrained model activations and end-to-end prefill logits are audited
    # before any Ax selection. This does not tune thresholds from these outcomes.
    model=s.build(m.read(out/'plan.json')['configs']['best'],42).eval()
    model_checks=[]
    for length in (39,128,896):
        x=torch.randint(0,50257,(1,length),device='cuda')
        install_reference(model)
        with torch.inference_mode():reference_logits=model(x,last_token_only=True)[0].detach().clone()
        for configuration in m.ATTENTION:
            m.configure(model,dict(configuration,cache_mode='off'),dict(batch=1,prompt_tokens=length,new_tokens=8))
            with torch.inference_mode():got_logits=model(x,last_token_only=True)[0]
            model_checks.append(dict(length=length,config=configuration,**numerical(got_logits,reference_logits)))
        del reference_logits,x,got_logits
    del model;gc.collect();torch.cuda.empty_cache()
    result=dict(complete=True,policy=POLICY,checks=records,model_checks=model_checks,
        passed=all(r['passed'] for r in records) and all(r['passed'] for r in model_checks),
        negative_control_rejected=negative_rejected and norm_negative_rejected)
    m.write(out/'numerical_audit.json',result)
    assert result['passed'] and result['negative_control_rejected'],'Predeclared numerical gate failed; do not launch tuning'


def client(name,initialization):
    from ax.api.client import Client
    from ax.api.configs import ChoiceParameterConfig,RangeParameterConfig
    c=Client(random_seed=20261116)
    choices=lambda name,values,kind:ChoiceParameterConfig(name=name,values=values,parameter_type=kind)
    c.configure_experiment(name=name,parameters=[
        choices('rank',[2,4,8,16,32],'int'),choices('scale',[1.,2.,4.],'float'),
        RangeParameterConfig(name='lr',bounds=(1e-4,1e-3),parameter_type='float',scaling='log'),
        choices('targets',['attention','all'],'str'),choices('batch',[4,8,16] if name.endswith('_screen') else [4,8,16,32],'int'),
        RangeParameterConfig(name='dropout',bounds=(0.,.1),parameter_type='float'),
        RangeParameterConfig(name='weight_decay',bounds=(0.,.1),parameter_type='float')])
    c.configure_optimization(objective='-validation_nll')
    c.configure_generation_strategy(initialization_budget=initialization,initialize_with_center=False,
        use_existing_trials_for_initialization=True)
    return c


def run_search(out,name,count,budget,warm=None):
    from ax.api.client import Client
    state=out/f'ax_{name}.json';ledger=out/f'ax_{name}_trials.json'
    if state.exists():c=Client.load_from_json_file(filepath=str(state))
    else:
        c=client(f'{out.name}_{name}',min(16,count) if not warm else 0)
        c.save_to_json_file(filepath=str(state))
    rows=m.read(ledger) if ledger.exists() else []
    # Journal the Ax suggestion before GPU work. A resumed job evaluates the same trial.
    pending=out/f'ax_{name}_pending.json'
    if pending.exists():
        item=m.read(pending)
        committed=next((r for r in rows if r['index']==item['index']),None)
        if committed is not None:
            # Completion is idempotent only after checking the saved trial status.
            status=c._experiment.trials[item['index']].status
            if not status.is_completed and not status.is_failed:
                if committed['complete']:
                    c.complete_trial(trial_index=item['index'],raw_data={'validation_nll':committed['validation_nll']})
                else:c.mark_trial_failed(trial_index=item['index'])
            c.save_to_json_file(filepath=str(state));pending.unlink()
    while len(rows)<count:
        if pending.exists():item=m.read(pending);index=item['index'];parameters=item['parameters']
        else:
            if warm and len(rows)<len(warm):
                parameters={k:warm[len(rows)]['config'][k] for k in ('rank','scale','lr','targets','batch','dropout','weight_decay')}
                index=c.attach_trial(parameters=parameters)
            else:index,parameters=next(iter(c.get_next_trials(max_trials=1).items()))
            m.write(pending,dict(index=index,parameters=parameters))
            c.save_to_json_file(filepath=str(state))
        cfg=to_config(parameters)
        try:
            r=s.trial(out,cfg,budget,42)
            if not c._experiment.trials[index].status.is_completed:
                c.complete_trial(trial_index=index,raw_data={'validation_nll':r['validation_nll']})
            record=dict(index=index,parameters=parameters,config=cfg,complete=True,validation_nll=r['validation_nll'],examples=budget,
                median_step_ms=r['median_step_ms'],peak_training_bytes=r['peak_training_bytes'])
        except s.torch.cuda.OutOfMemoryError:
            c.mark_trial_failed(trial_index=index)
            record=dict(index=index,parameters=parameters,config=cfg,complete=False,status='oom',examples=budget)
            gc.collect();s.torch.cuda.empty_cache()
        rows.append(record)
        # Save client and ledger together through a recovery marker. If interrupted
        # after completion, reconstruct from persisted completed-trial data below.
        m.write(ledger,rows)
        c.save_to_json_file(filepath=str(state))
        pending.unlink()
        print('AX',name,len(rows),count,record.get('validation_nll',record.get('status')),flush=True)
    return rows


def search(out):
    assert m.read(out/'numerical_audit.json')['passed']
    screen=run_search(out,'screen',90,1200)
    warm=sorted([r for r in screen if r['complete']],key=lambda r:r['validation_nll'])[:9]
    full=run_search(out,'full',25,9600,warm)
    successful=[r for r in full if r['complete']]
    assert len(successful)>=3
    unique={m.uid(r['config']):r for r in successful}
    ordered=sorted(unique.values(),key=lambda r:r['validation_nll'])
    confirmation=[]
    for row in ordered[:3]:
        cfg=row['config'];rr=[s.trial(out,cfg,9600,seed) for seed in m.SEEDS]
        confirmation.append(dict(config=cfg,mean_validation_nll=statistics.mean(r['validation_nll'] for r in rr),
            sd_validation_nll=statistics.stdev(r['validation_nll'] for r in rr)))
    confirmation.sort(key=lambda r:r['mean_validation_nll'])
    choices=dict(off=m.read(out/'plan.json')['configs']['off'],best=confirmation[0]['config'],poor=ordered[-1]['config'])
    m.write(out/'ax_selection.json',dict(frozen_before_test=True,configs=choices,confirmed_finalists=confirmation,
        poor_selection='Worst observed seed-42 full-budget NLL',search_budget=dict(screen=90,full=25),
        note='Continuous regularization and log learning-rate search; padded sequence length fixed at 128'))


def active_plan(out):
    plan=m.read(out/'plan.json')
    if (out/'ax_selection.json').exists():plan['configs']=m.read(out/'ax_selection.json')['configs']
    return plan


_original_load=m.load_model

def load_model(out,label,seed):
    cfg=active_plan(out)['configs'][label]
    r=m.read(out/'trials'/s.uid(dict(config=cfg,examples=9600,seed=seed))/'result.json')
    assert hashlib.sha256(Path(r['checkpoint']).read_bytes()).hexdigest()==r['checkpoint_sha256']
    return s.selected_model(out,cfg,seed)


def prepare(out):
    rr=[]
    for label,cfg in active_plan(out)['configs'].items():
        for seed in m.SEEDS:
            r=s.trial(out,cfg,9600,seed)
            r['checkpoint_sha256']=hashlib.sha256(Path(r['checkpoint']).read_bytes()).hexdigest()
            m.write(out/'trials'/s.uid(dict(config=cfg,examples=9600,seed=seed))/'result.json',r)
            rr.append(dict(label=label,**r))
    m.write(out/'training.json',dict(complete=True,results=rr))


def task_reference(out,shard):
    # Evaluate eager/off task reference with identical trained checkpoint, so quality
    # gates can compare all serving states without conflating different LoRA models.
    # Matrix quality already includes this exact reference state for every label.
    m.quality(out,shard)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','search','prepare','calibrate','select','confirm','quality','report'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--shard',type=int,default=0)
    args=p.parse_args();out=args.out.resolve();m.manifest_check(out)
    import importlib.metadata
    expected=m.read(HERE/'runtime_versions.json')
    for package,version in expected.items():
        assert importlib.metadata.version(package)==version, f'Runtime package changed: {package}'
    plan=m.read(out/'plan.json');s.TASK=plan['task'];s.PRECISION=plan['precision']
    m.reference=reference;m.measure=measure;m.load_model=load_model
    if args.stage=='report':
        spec=importlib.util.spec_from_file_location('ax_report',HERE/'report_ax.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r);r.build(out,active_plan(out));return
    if args.stage=='select':m.select(out);return
    s.setup();m.install_capacity_cache()
    if args.stage=='smoke':
        import preflight
        preflight.run(s,out);kernel_audit(out)
        m.write(out/'matrix_smoke.json',dict(complete=True,policy=POLICY))
        # Exercise the actual Ax API, including model-based generation and round-trip persistence.
        c=client(out.name+'_api_smoke',2)
        for i in range(4):
            index,params=next(iter(c.get_next_trials(max_trials=1).items()))
            c.complete_trial(trial_index=index,raw_data={'validation_nll':float((math.log10(params['lr'])+3.5)**2+params['dropout'])})
        c.save_to_json_file(filepath=str(out/'ax_api_smoke.json'))
    elif args.stage=='search':search(out)
    elif args.stage=='prepare':prepare(out)
    elif args.stage=='calibrate':m.calibrate(out,args.shard)
    elif args.stage=='confirm':m.confirm(out,args.shard)
    elif args.stage=='quality':task_reference(out,args.shard)


if __name__=='__main__':main()
