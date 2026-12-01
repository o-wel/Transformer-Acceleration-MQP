"""Compile the requested PDF from independently confirmed measurements only."""
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import statistics as st
import sys
import textwrap
from optimization_comparison import CASES, DEFAULT_LORA, DEFAULT_ATTENTION, aggregate, interactions
from protocol import WORKLOADS, SEEDS, uid
from matrix_report import csv_write


def read(path,default=None):return json.loads(path.read_text()) if path.exists() else default

def collect(out,pattern):return [r for p in sorted(out.glob(pattern)) for r in read(p,[])]

def coverage(rows,quality,training):
    expected={uid(dict(case=k,seed=s,workload=w)) for k,_ in CASES for s in SEEDS for w in WORKLOADS}
    actual=[uid(dict(case=r['case'],seed=r['seed'],workload=r['workload'])) for r in rows]
    qexpected={(k,s) for k,_ in CASES for s in SEEDS}
    qactual=[(r['case'],r['seed']) for r in quality]
    texpected={(label,s) for label in ['default_full','default_lora'] for s in SEEDS}
    tactual=[(r['label'],r['seed']) for r in training]
    repeats=all(r['status'] in ('oom','unavailable') or len(r.get('samples',[]))==7 for r in rows)
    complete=(set(actual)==expected and len(actual)==len(expected) and set(qactual)==qexpected and len(qactual)==len(qexpected)
        and set(tactual)==texpected and len(tactual)==len(texpected) and all(r.get('complete') for r in training) and repeats)
    return dict(status='COMPLETE' if complete else 'PARTIAL',measurements=len(rows),expected_measurements=len(expected),
                natural_quality=len(quality),expected_natural_quality=len(qexpected),default_training=len(training),expected_default_training=6,
                repetitions_ok=repeats)

def training_rows(run,default):
    original=read(run/'training.json',{}).get('results',[])
    rows=[]
    for name,full,lora in [('Fixed defaults',[r for r in default if r['label']=='default_full'],[r for r in default if r['label']=='default_lora']),
                          ('Selected configurations',[r for r in original if r['label']=='off'],[r for r in original if r['label']=='best'])]:
        left={r['seed']:r for r in full};right={r['seed']:r for r in lora}
        if set(left)!=set(SEEDS) or set(right)!=set(SEEDS):continue
        for seed in SEEDS:
            a,b=left[seed],right[seed]
            rows.append(dict(comparison=name,seed=seed,full_update_seconds=sum(a['step_ms'])/1000,lora_update_seconds=sum(b['step_ms'])/1000,
                training_speedup=sum(a['step_ms'])/sum(b['step_ms']),trajectory_speedup=a['elapsed_seconds']/b['elapsed_seconds'],
                memory_ratio=a['peak_training_bytes']/b['peak_training_bytes'],full_nll=a['validation_nll'],lora_nll=b['validation_nll'],
                full_config=json.dumps(a['config'],sort_keys=True),lora_config=json.dumps(b['config'],sort_keys=True)))
    return rows

def f(value):return '--' if value is None else f'{value:.3f}'

def render_pdf(path,pages,figures):
    sys.path.insert(0,os.environ.get('MQP_REPORT_DEPS',str(Path(__file__).parent/'.report_deps')))
    os.environ.setdefault('MPLCONFIGDIR',str(path.parent/'comparison-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as output:
        for title,lines in pages:
            expanded=[v for line in lines for v in textwrap.wrap(line,115,replace_whitespace=False) or ['']]
            for start in range(0,len(expanded),52):
                fig=plt.figure(figsize=(11.7,8.3));fig.text(.045,.94,title,fontsize=16,color='#19344d',weight='bold')
                fig.text(.045,.88,'\n'.join(expanded[start:start+52]),va='top',family='monospace',fontsize=8.3,linespacing=1.25)
                fig.text(.045,.025,'E2E restaurants | measured comparisons | >1x means faster; <1x means slower',fontsize=8)
                output.savefig(fig);plt.close(fig)
        for precision,rows in figures:
            canonical=[r for r in rows if r['batch']==1 and r['prompt_tokens']==128 and r['new_tokens']==32 and r['speedup'] is not None]
            if not canonical:continue
            fig,ax=plt.subplots(figsize=(11.7,8.3));ax.barh([r['case'] for r in canonical],[r['speedup'] for r in canonical],color='#287b87')
            ax.axvline(1,color='#a44b3f',linestyle='--');ax.set(xlabel='Paired baseline / case latency (median across 3 seeds)',title=precision.upper()+' | B1 / prompt 128 / output 32 | strict parity passing only')
            fig.text(.04,.02,'LoRA comparisons change checkpoints. See natural quality and training costs before choosing a configuration.',fontsize=9)
            fig.tight_layout(rect=(0,.05,1,.97));output.savefig(fig);plt.close(fig)


def build(root):
    root=Path(root);pages=[];markdown=[];figures=[];statuses={};all_summary=[]
    intro=['Status: PARTIAL until both precision extensions have complete coverage.',
        'Questions: How fast is each optimization with fixed defaults? How fast after individual tuning? Does carrying standalone settings into the combination work as well as selecting serving settings together?',
        'Speedup = same-allocation baseline latency / case latency, paired by seed and workload. >1x is faster; <1x is slower. All 3 seeds and 7 measured repeats per seed must pass strict logits and complete greedy-token parity for a reported speedup.',
        'Baseline = task-adapted full fine-tuning, eager attention, cache off. It is not untouched GPT-2. A second full-tuning baseline uses fixed default training settings for the matched untuned LoRA training comparison.',
        'Untuned means an explicitly fixed nominal configuration, not the worst observed configuration. Defaults were fixed for this extension after earlier study work; this is not a prospective independent dataset replication.',
        'LoRA selects training settings using validation NLL. Attention/cache select serving settings using calibration latency. Joint serving search is conditional on the selected LoRA checkpoint: it is not global joint optimization of LoRA rank/LR and serving latency.',
        'Standalone attention/cache settings come from the full-tuning control. The transfer combination applies those exact settings to the Ax-selected LoRA model. Conditional individual settings are recalibrated separately on that LoRA model. Joint settings are the best observed pair on that same model.',
        'All combinations are directly timed; individual speedups are never multiplied. This study uses LoRA during training and attention/cache during serving. Combined training speedup is the LoRA training comparison; no combined attention-training speedup is claimed.',
        'Training quality, training update time, total trajectory time, inference latency and peak memory remain separate. Across-checkpoint speed ratios do not establish equal quality; natural held-out semantic metrics and validation NLL are shown alongside them.',
        'Synthetic prompt lengths isolate serving workloads. Natural descriptions use at most 96 output tokens; synthetic timing ratios are not natural-description end-to-end timing measurements. Human fluency/fact audits remain unreviewed.',
        'No speed ranking is a global optimality or statistical significance claim. Confirmation can reverse calibration rankings. Failed parity cells remain diagnostics. Timing repeats and three model seeds do not establish independent hardware replications.',
        'Reproducibility: comparison_source/SHA256.json and COMPARISON_PROTOCOL.md record the separately frozen extension. The main source/data manifest remains SNAPSHOT_SHA256.json. Raw measurements and exact serving choices are in each precision comparison/ directory.',
        'Fixed LoRA: '+json.dumps(DEFAULT_LORA,sort_keys=True),
        'Fixed attention: '+json.dumps(DEFAULT_ATTENTION,sort_keys=True)+'; fixed cache: dynamic.']
    pages.append(('Optimization comparison: design and interpretation',intro))
    for precision in ['fp32','fp16']:
        run=root/f'e2e_{precision}';out=run/'comparison';out.mkdir(parents=True,exist_ok=True)
        rows=collect(out,'measurements-*.json');quality=collect(out,'quality-*.json')
        default=read(out/'default_training.json',{}).get('results',[])
        status=coverage(rows,quality,default);statuses[precision]=status;(out/'STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
        summary=aggregate(rows);paired=interactions(rows);training=training_rows(run,default)
        # Always replace CSVs, including an empty header, to avoid stale claims on rebuild.
        for name,data in [('SPEEDUPS.csv',summary),('INDIVIDUAL_VS_JOINT.csv',paired),('TRAINING_SPEEDUPS.csv',training)]:
            dest=out/name
            if dest.exists():dest.unlink()
            csv_write(dest,data)
        for r in summary:all_summary.append(dict(precision=precision,**r))
        csv_write(out/'EXACT_SERVING_CONFIGS.csv',[dict(case=r['case'],seed=r['seed'],**r['workload'],status=r['status'],config=json.dumps(r['config'],sort_keys=True)) for r in rows])
        lines=['Coverage: '+json.dumps(status,sort_keys=True),'',
            'Case                               | valid workloads | median paired speedup across workloads']
        for key,_ in CASES:
            rr=[r for r in summary if r['case']==key and r['speedup'] is not None]
            lines.append(f"{key:34} | {len(rr):2}/24           | {f(st.median(r['speedup'] for r in rr) if rr else None)}x")
        lines+=['','Each workload is equally weighted in this descriptive median; partial workload coverage must not be presented as a general speedup.','',
                'Matched training costs: median across three paired model seeds']
        for name in ['Fixed defaults','Selected configurations']:
            rr=[r for r in training if r['comparison']==name]
            if not rr:lines.append(name+': awaiting measurements');continue
            lines.append(f"{name}: update-compute speedup {st.median(r['training_speedup'] for r in rr):.3f}x; trajectory speedup {st.median(r['trajectory_speedup'] for r in rr):.3f}x; full/LoRA peak-memory ratio {st.median(r['memory_ratio'] for r in rr):.3f}x")
        lines+=['Selected training comparisons change hyperparameters and update counts; fixed-default pairs hold those settings fixed. Training time excludes hyperparameter-search cost.','',
                'Does the combination need different settings?']
        different=[r for r in paired if r['settings_differ']];valid=[r for r in paired if r['passing']]
        lines.append(f"Selected settings differ in {len(different)}/{len(paired)} available seed/workload pairs.")
        lines.append('Individual / joint latency ratio: '+f(st.median(r['individual_over_joint'] for r in valid) if valid else None)+'x across '+str(len(valid))+' passing pairs (partial coverage is descriptive).')
        lines.append('>1 favors the joint-selected pair; <1 favors carrying standalone settings over. The raw CSV preserves reversals and exact configurations. This is confirmation of calibration-selected pairs, not selection by confirmation timings.')
        lines+=['','Natural task quality at canonical serving settings: mean +/- sample SD across model seeds',
                'Case                               | seeds | semantic exact | slot error | validation NLL']
        for key,_ in CASES:
            rr=[r for r in quality if r['case']==key and r.get('metrics')]
            def metric(k):
                values=[r[k] if k=='validation_nll' else r['metrics'][k] for r in rr]
                return '--' if not values else f'{st.mean(values):.4f} +/- {st.stdev(values) if len(values)>1 else 0:.4f}'
            lines.append(f"{key:34} | {len(rr)}/3   | {metric('semantic_exact')} | {metric('slot_error_rate')} | {metric('validation_nll')}")
        lines+=['','Study training configs (off = selected full control, best = selected LoRA):',json.dumps(read(run/'plan.json',{}).get('configs',{}),sort_keys=True)]
        pages.append((precision.upper()+': individual and combined results',lines));figures.append((precision,summary))
        for w in WORKLOADS:
            rr=[r for r in summary if all(r[k]==v for k,v in w.items())]
            if not rr:continue
            detail=['Case                               | pass/seeds | request ms | peak MiB | baseline speedup']
            for r in rr:
                detail.append(f"{r['case']:34} | {r['passing_seeds']}/{r['measured_seeds']}        | {f(r['median_ms']):>10} | {f(r['peak_MiB']):>9} | {f(r['speedup'])}x")
            detail+=['','Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.',
                'Exact tiles/warps/cache modes by seed and workload: '+str(out/'EXACT_SERVING_CONFIGS.csv')]
            pages.append((f"{precision.upper()} | batch {w['batch']}, prompt {w['prompt_tokens']}, output {w['new_tokens']}",detail))
    complete=all(s['status']=='COMPLETE' for s in statuses.values())
    pages[0][1][0]='Status: '+('COMPLETE' if complete else 'PARTIAL - measurements pending; no missing result is estimated.')
    for title,lines in pages:markdown += ['# '+title,'',*lines,'']
    text='\n'.join(markdown);(root/'OPTIMIZATION_COMPARISON.md').write_text(text)
    (root/'OPTIMIZATION_COMPARISON.html').write_text('<!doctype html><meta charset="utf-8"><title>Optimization comparison</title><pre>'+html.escape(text)+'</pre>')
    render_pdf(root/'OPTIMIZATION_COMPARISON.pdf',pages,figures)
    shutil.copy2(root/'OPTIMIZATION_COMPARISON.pdf',root/'optimization comparison.pdf')
    csv_write(root/'OPTIMIZATION_SPEEDUPS.csv',all_summary)
    (root/'COMPARISON_STATUS.json').write_text(json.dumps(dict(status='COMPLETE' if complete else 'PARTIAL',studies=statuses),indent=2)+'\n')
    return statuses
