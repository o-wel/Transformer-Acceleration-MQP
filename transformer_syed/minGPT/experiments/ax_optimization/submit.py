"""Freeze and submit the Ax follow-up without altering prior experiments."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
MATRIX=HERE.parent/'optimization_matrix'
spec=importlib.util.spec_from_file_location('matrix_submit',MATRIX/'submit.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
sys.path.insert(0,str(HERE))
from policy import POLICY
SBATCH='/cm/shared/apps/slurm/current/bin/sbatch'


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--smoke-only',action='store_true')
    args=p.parse_args();out=args.out.resolve();matrix=base.freeze(out)
    repo=out/'snapshot/repo';source=repo/'experiments/ax_optimization';source.mkdir()
    manifest=json.loads((out/'SNAPSHOT_SHA256.json').read_text())
    for f in list(HERE.glob('*.py'))+[HERE/'run.sh',HERE/'README.md',HERE/'runtime_versions.json']:
        dest=source/f.name;shutil.copy2(f,dest);manifest[str(dest.relative_to(repo))]=hashlib.sha256(dest.read_bytes()).hexdigest()
    for run in out.glob('*_fp*'):
        plan=json.loads((run/'plan.json').read_text());plan.update(ax_version='1.3.1',numerical_policy=POLICY,
            screen_trials=90,full_trials=25,search_method='Ax adaptive Sobol + model-based Bayesian optimization')
        base.write(run/'plan.json',plan)
        dest=matrix/'plans'/f'{run.name}.json';shutil.copy2(run/'plan.json',dest)
        manifest[str(dest.relative_to(repo))]=hashlib.sha256(dest.read_bytes()).hexdigest()
    base.write(out/'SNAPSHOT_SHA256.json',manifest)
    jobs=[];previous=None
    for task,precision in [('basketball','fp16'),('basketball','fp32'),('spam','fp16'),('spam','fp32')]:
        run=out/f'{task}_{precision}'
        env=dict(os.environ,MQP_RUN=str(run),MQP_AX_SOURCE=str(source),MQP_AX_PYTHON=str(HERE/'.venv/bin/python'))
        def submit(stage,dependency=None,array=None,time='24:00:00',after='afterok'):
            cmd=[SBATCH,'--parsable','--kill-on-invalid-dep=yes',f'--time={time}',
                f'--job-name=ax-{task}-{precision}-{stage}',f'--output={run}/logs/{stage}-%A_%a.log']
            if dependency:cmd+=['--dependency='+after+':'+dependency]
            if array:cmd+=['--array='+array]
            cmd+=[str(source/'run.sh'),stage]
            job=subprocess.check_output(cmd,env=env,text=True).strip().split(';')[0]
            jobs.append(dict(task=task,precision=precision,stage=stage,job=job,dependency=dependency,dependency_type=after,array=array,run=str(run)))
            base.write(out/'jobs.json',jobs);print(task,precision,stage,job,flush=True);return job
        smoke=submit('smoke',previous,time='01:00:00')
        if args.smoke_only:previous=smoke;continue
        search=submit('search',smoke)
        prepare=submit('prepare',search,time='08:00:00')
        calibrate=submit('calibrate',prepare,array='0-2%2')
        select=submit('select',calibrate,time='00:10:00')
        confirm=submit('confirm',select,array='0-8%2')
        quality=submit('quality',confirm,array='0-2%2')
        previous=submit('report',quality,time='00:20:00',after='afterany')
    base.write(out/'LAUNCH_STATUS.json',dict(status='SUBMITTED',jobs=len(jobs),numerical_policy=POLICY))
    shutil.copy2(HERE/'README.md',out/'PROTOCOL.md')


if __name__=='__main__':main()
