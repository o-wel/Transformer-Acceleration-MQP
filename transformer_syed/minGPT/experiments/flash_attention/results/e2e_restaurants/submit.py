"""Freeze a complete E2E experiment, then serialize FP32 -> FP16 with afterok gates."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]

def write(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)
def freeze(out):
    out.mkdir(parents=True,exist_ok=False)
    repo=out/'snapshot/repo';repo.mkdir(parents=True)
    files=list((ROOT/'mingpt').glob('*.py'))+[ROOT/'lora_experiment.py',ROOT/'sports_experiment.py',ROOT/'experiments/kv_cache/benchmark.py',ROOT/'experiments/sports/scoring.py']
    files+=list(HERE.glob('*.py'))+[HERE/'run_gpu.sh',HERE/'README.md',HERE/'REPORT_DEPENDENCIES.json']
    files+=list((HERE/'data').glob('*'))+list((HERE/'vendor').glob('*'))
    hashes={}
    for source in files:
        if not source.is_file():continue
        dest=repo/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
        hashes[str(dest.relative_to(repo))]=hashlib.sha256(dest.read_bytes()).hexdigest()
    frozen=repo/HERE.relative_to(ROOT)
    for precision in ['fp32','fp16']:
        run=out/f'e2e_{precision}';run.mkdir();(run/'logs').mkdir()
        plan=dict(task='e2e',precision=precision,screen_examples=1200,full_examples=9600,seeds=[42,43,44],
            screen_grid=dict(rank=[2,4,8,16,32],scale=[1,2,4],lr=[1e-4,3e-4,1e-3],targets=['attention','all']),
            regularization=dict(dropout=[0,.05,.1],weight_decay=[0,.01,.1]),
            batch=[4,8,16,32],microbatch=[1,2,4,8],length=[256,384,512],
            optimizer='AdamW',pretrained_dropout=0.1,adapter_dropout_grid=[0,.05,.1],tf32=False,selection='Three-seed mean validation answer-token NLL; held-out test never selects',
            priorities='Pareto validation NLL / total update compute / peak allocated memory; serving latency and memory separate',
            semantic_metric='Pinned upstream E2E semantic error including missing/added/wrong/repeated slots',
            diagnostic_gates=dict(fp32_serving_atol=3e-4,fp32_serving_rtol=3e-4,exact_greedy_parity=True),
            generation_tokens=96,calibration_repetitions=3,confirmation_repetitions=7,warmups=2,
            precision_order='FP16 smoke depends on successful COMPLETE FP32 report',
            report_complete_means='All expected measurements exist, not that all numerical gates passed')
        write(run/'search_plan.json',plan)
        path=frozen/'search_plans'/f'{run.name}.json';path.parent.mkdir(exist_ok=True);shutil.copy2(run/'search_plan.json',path)
        hashes[str(path.relative_to(repo))]=hashlib.sha256(path.read_bytes()).hexdigest()
    write(out/'SNAPSHOT_SHA256.json',hashes);write(out/'jobs.json',[])
    return frozen

def submit(out,frozen):
    jobs=json.loads((out/'jobs.json').read_text());assert not jobs,'Do not duplicate partial submissions'
    previous=None
    for precision in ['fp32','fp16']:
        run=out/f'e2e_{precision}'
        def job(stage,dependency,array=None,hours='24:00:00'):
            env=dict(os.environ,MQP_RUN=str(run),MQP_E2E=str(frozen),MQP_REPORT_DEPS=str(HERE/'.report_deps'))
            command=['sbatch','--parsable','--kill-on-invalid-dep=yes',f'--job-name=e2e-{precision}-{stage}',f'--time={hours}',f'--output={run}/logs/{stage}-%A_%a.log']
            if dependency:command+=['--dependency=afterok:'+dependency]
            if array:command+=['--array='+array]
            command+=[str(frozen/'run_gpu.sh'),stage]
            ident=subprocess.check_output(command,env=env,text=True).strip().split(';')[0]
            assert ident.isdigit(),ident
            jobs.append(dict(precision=precision,stage=stage,job=ident,dependency=dependency,array=array))
            write(out/'jobs.json',jobs);print(precision,stage,ident,flush=True)
            return ident
        previous=job('smoke',previous,hours='00:45:00')
        previous=job('screen',previous,array='0-2%2')
        for stage in ['refine','regularize','batch','confirm_training','freeze','prepare']:
            previous=job(stage,previous,hours='00:10:00' if stage=='freeze' else '24:00:00')
        previous=job('calibrate',previous,array='0-2%2',hours='48:00:00')
        previous=job('select',previous,hours='00:10:00')
        previous=job('confirm',previous,array='0-8%2',hours='48:00:00')
        previous=job('quality',previous,array='0-2%2',hours='48:00:00')
        previous=job('report',previous,hours='00:30:00')
        from reporting import build
        build(run)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=a.out.resolve();frozen=freeze(out);submit(out,frozen)
if __name__=='__main__':main()
