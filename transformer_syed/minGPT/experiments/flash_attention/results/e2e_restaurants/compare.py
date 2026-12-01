"""Report-only cross-precision summary; never changes measurements or selection."""
import collections,csv,hashlib,json,statistics as st,sys
from pathlib import Path
from matrix_report import pdf,csv_write

def read(path):return json.loads(path.read_text())
def trials(run):return [read(p) for p in (run/'trials').glob('*/result.json') if read(p).get('complete')]
def key(r):return json.dumps([r['config'],r['examples'],r['seed'],r['gpu'],r['torch'],r['cuda'],r['sample_sha256']],sort_keys=True)
def build(root):
    lines=['# E2E matched precision and tuning findings','',
        'FP32 precedes FP16. Findings are conditional on this finite search and this dataset subset.',
        'Integration of established methods is the contribution; improvements, severe degradation and universally best settings are not assumed.',
        'No poster is produced by this study. These reports support a later D-term presentation.','']
    reports={p:read(root/f'e2e_{p}/REPORT_STATUS.json') for p in ['fp32','fp16']}
    complete=all(r['status']=='COMPLETE' for r in reports.values())
    lines.insert(2,'Status: '+('COMPLETE' if complete else 'PARTIAL'))
    pairs=[];patterns=[]
    a=trials(root/'e2e_fp32');b=trials(root/'e2e_fp16');lookup={key(r):r for r in a}
    for r in b:
        if key(r) not in lookup:continue
        q=lookup[key(r)]
        pairs.append(dict(config=json.dumps(r['config'],sort_keys=True),examples=r['examples'],seed=r['seed'],gpu=r['gpu'],
            fp32_nll=q['validation_nll'],fp16_nll=r['validation_nll'],nll_difference=r['validation_nll']-q['validation_nll'],
            fp32_over_fp16_update_compute=sum(q['step_ms'])/sum(r['step_ms']),
            fp32_over_fp16_peak_memory=q['peak_training_bytes']/r['peak_training_bytes']))
    csv_write(root/'PRECISION_PAIRS.csv',pairs)
    lines+=['## Fixed-configuration precision contrasts',
        'Pairs require identical config, example budget, seed, flattened sample stream, GPU class, Torch and CUDA versions. Different allocations remain a limitation.']
    for budget in [1200,9600]:
        rows=[r for r in pairs if r['examples']==budget and json.loads(r['config'])['method']=='lora']
        if rows:lines.append(f"{budget} examples: {len(rows)} matched LoRA pairs; median FP32/FP16 training-compute ratio {st.median(r['fp32_over_fp16_update_compute'] for r in rows):.3f}; median FP16-minus-FP32 validation NLL {st.median(r['nll_difference'] for r in rows):.6g}.")
    for precision,rows in [('fp32',a),('fp16',b)]:
        lines+=['',f'## {precision}: conditional hyperparameter patterns']
        for budget in [1200,9600]:
            for dimension in ['lr','rank','scale','targets','dropout','weight_decay','batch','microbatch','length']:
                groups=collections.defaultdict(list)
                unique={key(r):r for r in rows if r['config']['method']=='lora' and r['seed']==42 and r['examples']==budget}
                for r in unique.values():
                    config={k:v for k,v in r['config'].items() if k!=dimension}
                    group=json.dumps([config,r['gpu'],r['torch'],r['cuda'],r['sample_sha256']],sort_keys=True)
                    groups[group].append(r)
                contrasts=[]
                for group,rr in groups.items():
                    if len({json.dumps(r['config'][dimension]) for r in rr})<2:continue
                    best=min(rr,key=lambda r:r['validation_nll']);worst=max(rr,key=lambda r:r['validation_nll'])
                    row=dict(precision=precision,examples=budget,dimension=dimension,controls=group,
                        candidates=len(rr),best_value=json.dumps(best['config'][dimension]),
                        best_nll=best['validation_nll'],worst_nll=worst['validation_nll'],
                        nll_spread=worst['validation_nll']-best['validation_nll'],nll_ratio=worst['validation_nll']/best['validation_nll'])
                    contrasts.append(row);patterns.append(row)
                if contrasts:lines.append(f"{budget} examples, {dimension}: {len(contrasts)} matched groups; median worst/best NLL {st.median(r['nll_ratio'] for r in contrasts):.3f}; best-value frequencies {dict(collections.Counter(r['best_value'] for r in contrasts))}.")
        lines+=['These conditional patterns hold the remaining recorded settings fixed. Selected full-budget candidates are selected, sparse and often correlated; missing contrasts do not establish irrelevance. Seeds 43/44 confirm finalists rather than every hyperparameter effect.',
            f'Per-precision results: e2e_{precision}/PERFORMANCE_REVIEW.md',
            f'User-priority tradeoffs: e2e_{precision}/TRAINING_PARETO.csv and PRIORITY_PROFILES.csv',
            f'Independent versus joint serving choices: e2e_{precision}/JOINT_VS_INDIVIDUAL.csv']
    csv_write(root/'CONDITIONAL_PATTERNS.csv',patterns)
    lines+=['','## Held-out generation quality: frozen choices',
        'These independently tuned configurations include training/configuration changes; they are not pure casting comparisons. Means and sample SD share the same held-out MRs.']
    for precision in ['fp32','fp16']:
        quality=[r for p in sorted((root/f'e2e_{precision}').glob('quality-*.json')) for r in read(p)]
        for label in ['off','best','poor']:
            rr=[r for r in quality if r['state']==dict(lora=label,attention='off',cache='off') and r.get('metrics')]
            if len(rr)!=3:continue
            summary={metric:dict(mean=st.mean(r['metrics'][metric] for r in rr),seed_sd=st.stdev(r['metrics'][metric] for r in rr)) for metric in ['semantic_exact','slot_error_rate','slot_coverage','termination_rate']}
            lines.append(precision+' '+label+': '+json.dumps(summary,sort_keys=True))
    lines+=['','Semantic scoring is heuristic; human audit sheets remain unreviewed. Strict serving parity failures are retained and excluded from preserving-output speed claims. Training update compute, trajectory wall time, inference latency and memory are separate objectives. Best/worst NLL ratios are not accuracy multipliers.',
        'Raw measurements and source/data fingerprints are preserved in the study. Report-only extension source hashes: report_source/SHA256.json.']
    text='\n'.join(lines)+'\n';(root/'PERFORMANCE_REVIEW.md').write_text(text);pdf(root/'PERFORMANCE_REVIEW.pdf',lines)
    (root/'REPORT_STATUS.json').write_text(json.dumps(dict(status='COMPLETE' if complete else 'PARTIAL',studies=reports),indent=2)+'\n')
if __name__=='__main__':build(Path(sys.argv[1]).resolve())
