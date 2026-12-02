"""Freeze a new E2E Ax study; never modify an existing measurement snapshot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from submit import freeze, write, HERE, ROOT

PYTHON=ROOT/'experiments/ax_optimization/.venv/bin/python'

def prepare(out,source):
    frozen=freeze(out)
    manifest=json.loads((out/'SNAPSHOT_SHA256.json').read_text())
    extras=[HERE/'AX_PROTOCOL.md',ROOT/'experiments/ax_optimization/runtime_versions.json',HERE/'compare_gpu.sh']
    for src in extras:
        dest=frozen/('AX_RUNTIME.json' if src.name=='runtime_versions.json' else src.name)
        shutil.copy2(src,dest)
        manifest[str(dest.relative_to(out/'snapshot/repo'))]=hashlib.sha256(dest.read_bytes()).hexdigest()
    for precision in ['fp32','fp16']:
        run=out/f'e2e_{precision}'
        plan=json.loads((run/'search_plan.json').read_text())
        plan.update(search_method='Ax',ax_version='1.3.1',screen_grid_role='90 measured initialization trials',
            screen_model_based_attempts=30,full_retrained_initialization=9,full_model_based_attempts=16,
            joint_parameters=['rank','scale','lr','targets','dropout','weight_decay','batch'],
            fixed_microbatch='min(batch,8)',fixed_length=256,diagnostics='Post-selection microbatch and padding only')
        write(run/'search_plan.json',plan)
        target=frozen/'search_plans'/f'{run.name}.json';shutil.copy2(run/'search_plan.json',target)
        manifest[str(target.relative_to(out/'snapshot/repo'))]=hashlib.sha256(target.read_bytes()).hexdigest()
    write(out/'SNAPSHOT_SHA256.json',manifest)
    old=json.loads((source/'SNAPSHOT_SHA256.json').read_text())
    # Check all common runtime training/model/tokenizer/scoring/data sources, excluding only orchestration/reporting.
    exclude={'runner.py','submit.py','reporting.py','plots.py','matrix_report.py','compare.py','test_protocol.py','README.md','run_gpu.sh'}
    compatible=[name for name in old if Path(name).name not in exclude and '/search_plans/' not in name]
    for name in compatible: assert old[name]==manifest[name], 'Incompatible imported trial source: '+name
    migration=dict(source=str(source),compatibility_files=compatible,method='90 grid initialization + Ax adaptive proposals',
        source_screen_dependency=next(j['job'] for j in json.loads((source/'jobs.json').read_text()) if j['precision']=='fp32' and j['stage']=='screen'),original_results_preserved=True)
    write(out/'AX_MIGRATION.json',migration)
    # Freeze the import provenance, not merely its path in mutable output metadata.
    dest=frozen/'AX_MIGRATION.json';write(dest,migration)
    manifest[str(dest.relative_to(out/'snapshot/repo'))]=hashlib.sha256(dest.read_bytes()).hexdigest()
    write(out/'SNAPSHOT_SHA256.json',manifest)
    shutil.copy2(HERE/'AX_PROTOCOL.md',out/'PROTOCOL.md')
    return frozen

def launch(out,frozen,dependency):
    jobs=json.loads((out/'jobs.json').read_text());assert not jobs
    previous=dependency
    for precision in ['fp32','fp16']:
        run=out/f'e2e_{precision}'
        stages=[('smoke',None,'00:45:00'),('ax_search',None,'48:00:00'),('ax_diagnostics',None,'08:00:00'),
            ('freeze',None,'00:10:00'),('prepare',None,'08:00:00'),('calibrate','0-2%2','48:00:00'),
            ('select',None,'00:10:00'),('confirm','0-8%2','48:00:00'),('quality','0-2%2','48:00:00'),('report',None,'00:30:00')]
        for stage,array,hours in stages:
            env=dict(os.environ,MQP_RUN=str(run),MQP_E2E=str(frozen),MQP_PYTHON=str(PYTHON),MQP_REPORT_DEPS=str(HERE/'.report_deps'))
            command=['sbatch','--parsable','--kill-on-invalid-dep=yes',f'--job-name=e2e-ax-{precision}-{stage}',
                     f'--time={hours}',f'--output={run}/logs/{stage}-%A_%a.log']
            if previous:command+=['--dependency=afterok:'+previous]
            if array:command+=['--array='+array]
            command += [str(frozen/'run_gpu.sh'),stage]
            job=subprocess.check_output(command,env=env,text=True).strip().split(';')[0];assert job.isdigit()
            jobs.append(dict(precision=precision,stage=stage,job=job,dependency=previous,array=array))
            write(out/'jobs.json',jobs);print(precision,stage,job,flush=True);previous=job
        from reporting import build
        build(run)
    from compare import build
    build(out)
    summary=[]
    for precision in ['fp32','fp16']:
        report=next(j['job'] for j in jobs if j['precision']==precision and j['stage']=='report')
        cmd=['sbatch','--parsable','--kill-on-invalid-dep=yes','--dependency=afterok:'+report,
             '--job-name=e2e-ax-summary-'+precision,f'--output={out}/summary-{precision}-%j.log',
             str(frozen/'compare_gpu.sh'),str(frozen),str(out)]
        job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        summary.append(dict(precision=precision,stage='cross_precision_summary',job=job,dependency=report))
        write(out/'report_jobs.json',summary)
    write(HERE/'ACTIVE_RUN.json',dict(run=str(out),search_method='Ax',
        fp32_final_report=next(j['job'] for j in jobs if j['precision']=='fp32' and j['stage']=='report'),
        first_fp16_job=next(j['job'] for j in jobs if j['precision']=='fp16'),summary_jobs=[j['job'] for j in summary]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--dependency',required=True);a=p.parse_args()
    out=a.out.resolve();source=a.source.resolve();frozen=prepare(out,source);launch(out,frozen,a.dependency)
if __name__=='__main__':main()
