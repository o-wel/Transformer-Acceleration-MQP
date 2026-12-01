"""Ax progress and explicitly separated numerical, token, and task-quality gates."""
import collections
import csv
import importlib.util
import json
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
MATRIX=HERE.parent/'optimization_matrix'
sys.path.insert(0,str(MATRIX))
sys.path.insert(0,str(HERE))
from policy import POLICY
spec=importlib.util.spec_from_file_location('matrix_report',MATRIX/'report.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)


def build(out,active):
    base.build(out)
    read=lambda p:json.loads(p.read_text())
    quality=sum([read(f) for f in out.glob('quality-*.json')],[])
    metric='spam_f1' if active['task']=='spam' else 'primary_correct'
    references={(r['state']['lora'],r['seed']):r for r in quality if r['state']['attention']=='off' and r['state']['cache']=='off'}
    grouped=collections.defaultdict(list)
    for r in quality:grouped[tuple(r['state'][k] for k in ('lora','attention','cache'))].append(r)
    gates=[]
    for key,rr in grouped.items():
        paired=[]
        for r in rr:
            ref=references.get((r['state']['lora'],r['seed']))
            if not ref or not r.get('metrics'):continue
            drop=ref['metrics'][metric]-r['metrics'][metric]
            delta=r['validation_nll']-ref['validation_nll']
            paired.append(dict(seed=r['seed'],metric_drop=drop,nll_increase=delta,
                passed=drop<=POLICY['task_metric_drop_max'] and delta<=POLICY['validation_nll_increase_max']))
        passed=len(paired)==3 and all(r['passed'] for r in paired)
        gates.append(dict(lora=key[0],attention=key[1],cache=key[2],passed=passed,
            max_metric_drop=max((r['metric_drop'] for r in paired),default=None),
            max_validation_nll_increase=max((r['nll_increase'] for r in paired),default=None),paired_seeds=len(paired)))
    base.csv_write(out/'QUALITY_GATES.csv',gates)
    gate_by_state={tuple(r[k] for k in ('lora','attention','cache')):r['passed'] for r in gates}
    eligible=[]
    if (out/'COMPARISONS.csv').exists():
        with (out/'COMPARISONS.csv').open() as f:
            for r in csv.DictReader(f):
                passed=gate_by_state.get(tuple(r[k] for k in ('lora','attention','cache')),False)
                r['task_quality_gate']=passed
                r['eligible_for_same_checkpoint_quality_claim']=passed and int(r['passing_seeds'])==3
                if not r['eligible_for_same_checkpoint_quality_claim']:r['all_seeds_passing_speed_ratio']=''
                eligible.append(r)
        base.csv_write(out/'ELIGIBLE_COMPARISONS.csv',eligible)
    numerical=[]
    for f in out.glob('confirmation-*.json'):
        for r in read(f):
            numerical.append(dict(seed=r['seed'],**r['state'],**r['workload'],status=r['status'],
                legacy_logits_pass=r.get('legacy_logits_pass'),exact_tokens=r.get('tokens_equal'),**r.get('numerical',{})))
    base.csv_write(out/'NUMERICAL_GATES.csv',numerical)
    screen=read(out/'ax_screen_trials.json') if (out/'ax_screen_trials.json').exists() else []
    full=read(out/'ax_full_trials.json') if (out/'ax_full_trials.json').exists() else []
    audit=read(out/'numerical_audit.json') if (out/'numerical_audit.json').exists() else {}
    status=read(out/'REPORT_STATUS.json')
    status.update(ax_screen_attempts=len(screen),ax_full_attempts=len(full),
        numerical_audit_passed=audit.get('passed',False),quality_gate_passing_states=sum(r['passed'] for r in gates))
    if len(screen)!=90 or len(full)!=25 or not audit.get('passed') or not (out/'ax_selection.json').exists():status['status']='PARTIAL'
    (out/'REPORT_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
    header=[f'# Ax optimization: {active["task"]} / {active["precision"]}',f'Status: {status["status"]}', '',
        'Ax 1.3.1: 90 screening attempts at 1,200 examples and 25 full-budget attempts at 9,600 examples.',
        'Top three full-budget candidates are confirmed across seeds 42/43/44 before held-out evaluation.',
        'Batch 32 is available at the full budget; screening batches 4/8/16 divide 1,200 exactly.',
        'Search uses continuous dropout/decay and log learning rate. Padded sequence length stays 128.',
        'Each proposal, result, optimizer state and source/data/policy hash is retained. Failed trials consume attempt budget.',
        '', '## Numerical policy (frozen before tuning)',json.dumps(POLICY,sort_keys=True),
        'FP64 attention uses the same quantized Q/K/V, with output cast to the operand dtype.',
        'The FP16 whole-model limits are normalized norms, not elementwise allclose tolerances.',
        'The reference covers prefill logits; exact full greedy-token equality remains required for serving eligibility.',
        'The old eager/logit 3e-4 test is preserved separately in NUMERICAL_GATES.csv.',
        'Kernel audit includes independent seeds, tile geometries, irregular lengths, decode offsets, scales, and negative controls.',
        'These engineering thresholds are not universal error guarantees. No test outcome changes them.',
        '', '## Task quality',
        'For each trained checkpoint, every serving state is compared to its eager/no-cache state.',
        'Every seed must stay within 0.01 absolute primary metric loss and 0.01 validation-NLL increase.',
        'These are descriptive acceptance margins, not statistical noninferiority confidence bounds.',
        'Existing held-out splits are reused. No fresh-data generalization claim is made.',
        'ELIGIBLE_COMPARISONS.csv suppresses ratios when numerical/token or task-quality gates fail.',
        'All-off uses a different full-tuned checkpoint: its speed ratio alone does not establish equal task quality.',
        '', '## Ax-selected training configurations']
    for name,c in active['configs'].items():header.append(name+': '+json.dumps(c,sort_keys=True))
    header+=['','## Coverage',json.dumps(status,sort_keys=True),'','## Quality acceptance by state']
    for r in gates:header.append(json.dumps(r,sort_keys=True))
    # The inherited detail is descriptive and its original numerical-policy line is replaced.
    lines=(out/'PERFORMANCE_REVIEW.md').read_text().splitlines()
    lines=[line.replace('Strict parity is checked against each checkpoint on eager/no-cache, not between different trained checkpoints.',
        'Numerical eligibility uses the FP64-attention reference and exact eager/no-cache tokens; legacy logits are diagnostic.') for line in lines]
    start=lines.index('## Frozen training configurations') if '## Frozen training configurations' in lines else None
    end=next((i for i,line in enumerate(lines) if line.startswith('## Task quality')),None)
    if start is not None and end is not None:lines=lines[:start]+lines[end:]
    combined=header+['','## Detailed coverage and descriptive measurements']+lines
    (out/'PERFORMANCE_REVIEW.md').write_text('\n'.join(combined)+'\n');base.pdf(out/'PERFORMANCE_REVIEW.pdf',combined)
    import html
    (out/'PERFORMANCE_REVIEW.html').write_text('<!doctype html><meta charset="utf-8"><pre>'+html.escape('\n'.join(combined))+'</pre>')
    # Updated overview must read this amended status, not the inherited pre-amendment one.
    spec=importlib.util.spec_from_file_location('matrix_overview',MATRIX/'overview.py')
    overview=importlib.util.module_from_spec(spec);spec.loader.exec_module(overview);overview.build(out.parent)
    print(json.dumps(status),flush=True)
