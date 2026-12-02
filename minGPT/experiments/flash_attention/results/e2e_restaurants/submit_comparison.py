"""Add separately frozen comparison measurements without restarting the Ax study."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from submit import HERE,write
from optimization_comparison import CASES,DEFAULT_LORA,DEFAULT_ATTENTION


def freeze(root):
    dest=root/'comparison_source/repo';assert not dest.exists()
    shutil.copytree(root/'snapshot/repo',dest)
    source=dest/'experiments/flash_attention/results/e2e_restaurants'
    for name in ['optimization_comparison.py','comparison_report.py','comparison_gpu.sh','test_optimization_comparison.py','submit_comparison.py','COMPARISON_PROTOCOL.md']:
        shutil.copy2(HERE/name,source/name)
    write(source/'COMPARISON_SPEC.json',dict(default_lora=DEFAULT_LORA,default_attention=DEFAULT_ATTENTION,
        default_cache='dynamic',cases=[k for k,_ in CASES],seeds=[42,43,44],repeats=7,warmups=2,
        joint_scope='Serving pair conditional on Ax-selected LoRA; standalone pair transfers from full control',
        data_policy='Same pinned splits and numerical gates; quality measured separately'))
    manifest={str(f.relative_to(dest)):hashlib.sha256(f.read_bytes()).hexdigest() for f in dest.rglob('*') if f.is_file()}
    write(source/'COMPARISON_SOURCE_SHA256.json',manifest)
    write(root/'comparison_source/SHA256.json',manifest)
    return source


def submit(root,source):
    records=[];jobs=json.loads((root/'jobs.json').read_text())
    assert not (root/'comparison_jobs.json').exists(), 'Do not duplicate a partial submission'
    for precision in ['fp32','fp16']:
        run=root/f'e2e_{precision}';(run/'comparison/logs').mkdir(parents=True,exist_ok=True)
        original_quality=next(j['job'] for j in jobs if j['precision']==precision and j['stage']=='quality')
        original_report=next(j for j in jobs if j['precision']==precision and j['stage']=='report')
        previous=original_quality
        for stage,array,time in [('prepare',None,'12:00:00'),('confirm','0-2%2','48:00:00'),('report',None,'00:30:00')]:
            env=dict(os.environ,MQP_RUN=str(run),MQP_COMPARISON=str(source),MQP_REPORT_DEPS=str(HERE/'.report_deps'),
                MQP_PYTHON=str(HERE.parents[3]/'experiments/ax_optimization/.venv/bin/python'))
            cmd=['sbatch','--parsable','--kill-on-invalid-dep=yes',f'--job-name=e2e-comparison-{precision}-{stage}',
                '--dependency=afterok:'+previous,f'--time={time}',f'--output={run}/comparison/logs/{stage}-%A_%a.log']
            if array:cmd+=['--array='+array]
            cmd += [str(source/'comparison_gpu.sh'),stage]
            ident=subprocess.check_output(cmd,env=env,text=True).strip().split(';')[0];assert ident.isdigit()
            records.append(dict(precision=precision,stage=stage,job=ident,dependency=previous,array=array));write(root/'comparison_jobs.json',records)
            print(precision,stage,ident,flush=True);previous=ident
        dependency=original_quality+':'+previous
        subprocess.run(['scontrol','update','JobId='+original_report['job'],'Dependency=afterok:'+dependency],check=True)
        original_report['original_dependency']=original_report['dependency'];original_report['dependency']=dependency
        write(root/'jobs.json',jobs)
        write(root/'comparison_gates.json',{p:next(j for j in jobs if j['precision']==p and j['stage']=='report') for p in ['fp32','fp16']})
    active=json.loads((HERE/'ACTIVE_RUN.json').read_text());active.update(comparison_pdf=str(root/'optimization comparison.pdf'),comparison_jobs=str(root/'comparison_jobs.json'))
    write(HERE/'ACTIVE_RUN.json',active)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.out.resolve()
    source=freeze(root)
    shutil.copy2(HERE/'COMPARISON_PROTOCOL.md',root/'COMPARISON_PROTOCOL.md')
    submit(root,source)
if __name__=='__main__':main()
