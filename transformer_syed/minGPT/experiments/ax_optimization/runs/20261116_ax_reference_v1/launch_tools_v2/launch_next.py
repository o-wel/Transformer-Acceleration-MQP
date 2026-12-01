"""Submit one remaining study after the previous report frees its queue slots."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(sys.argv[1]).resolve();index=int(sys.argv[2])
here=Path(__file__).resolve().parent
expected=json.loads((here/'SHA256.json').read_text())
for name,digest in expected.items():assert hashlib.sha256((here/name).read_bytes()).hexdigest()==digest
source=root/'snapshot/repo/experiments/ax_optimization'
python=Path(os.environ['MQP_AX_PYTHON'])
jobs=json.loads((root/'jobs.json').read_text())
task,precision=[('basketball','fp16'),('basketball','fp32'),('spam','fp16'),('spam','fp32')][index]
assert not any(not r.get('superseded') and r['task']==task and r['precision']==precision for r in jobs),'Partial submission already exists; inspect jobs.json'
run=root/f'{task}_{precision}'
env=dict(os.environ,MQP_RUN=str(run),MQP_AX_SOURCE=str(source),MQP_AX_PYTHON=str(python))
def write(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def submit(stage,dependency=None,array=None,time='24:00:00',after='afterok'):
    cmd=['/cm/shared/apps/slurm/current/bin/sbatch','--parsable','--kill-on-invalid-dep=yes',f'--time={time}',
         f'--job-name=ax-{task}-{precision}-{stage}',f'--output={run}/logs/{stage}-%A_%a.log']
    if dependency:cmd+=['--dependency='+after+':'+dependency]
    if array:cmd+=['--array='+array]
    cmd += [str(source/'run.sh'),stage]
    job=subprocess.check_output(cmd,env=env,text=True).strip().split(';')[0]
    jobs.append(dict(task=task,precision=precision,stage=stage,job=job,dependency=dependency,dependency_type=after,array=array,run=str(run)))
    write(root/'jobs.json',jobs);print(task,precision,stage,job,flush=True);return job
smoke=submit('smoke',time='01:00:00')
search=submit('search',smoke)
prepare=submit('prepare',search,time='08:00:00')
calibrate=submit('calibrate',prepare,array='0-2%2')
selection=submit('select',calibrate,time='00:10:00')
confirm=submit('confirm',selection,array='0-8%2')
quality=submit('quality',confirm,array='0-2%2')
report=submit('report',quality,time='00:20:00',after='afterany')
if index<3:
    cmd=['/cm/shared/apps/slurm/current/bin/sbatch','--parsable','--kill-on-invalid-dep=yes',
         '--dependency=afterany:'+report,f'--output={root}/launch-next-{index+1}-%j.log',str(here/'launch_next.sh'),str(root),str(index+1)]
    job=subprocess.check_output(cmd,env=env,text=True).strip().split(';')[0]
    old=json.loads((root/'launch_jobs.json').read_text());old.append(dict(job=job,task_index=index+1,dependency=report));write(root/'launch_jobs.json',old)
write(root/'LAUNCH_STATUS.json',dict(status='SUBMITTED_SEQUENTIALLY',latest_study=f'{task}_{precision}',active_recorded_jobs=sum(not r.get('superseded') for r in jobs),numerical_policy=json.loads((run/'plan.json').read_text())['numerical_policy']))
