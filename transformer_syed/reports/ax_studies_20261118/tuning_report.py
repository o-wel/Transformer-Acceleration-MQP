"""Source-derived figures and a concise hyperparameter-focused reading edition.

No experiment artifacts are modified. Selection labels are frozen calibration /
validation choices; confirmation minima are diagnostic, never new selections.
"""
import csv
import json
from statistics import mean, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from readable_report import ReadingEdition, rows

SEEDS = (42, 43, 44)
BATCHES = (1, 4, 8)
PROMPTS = (32, 128, 512, 896)
OUTPUTS = (32, 64)
MAIN = (1, 896, 64)
OFF = ('off', 'off', 'off')
IND = ('best', 'best', 'best')
JOINT = ('best', 'joint_best', 'joint_best')
JPOOR = ('best', 'joint_poor', 'joint_poor')
TEAL = '#087F83'
ORANGE = '#CA8322'
GRAY = '#81909F'
NAVY = '#172D46'
LEVELS = ('off', 'best', 'poor')
LEVEL_LABELS = ('Off / full control', 'Best tested', 'Worst tested')
CONFIG_KEYS = ('backend', 'bm', 'bn', 'warps', 'cache_mode')


def state(row):
    return tuple(row[k] for k in ('lora', 'attention', 'cache'))


def workload(row):
    return tuple(int(row[k]) for k in ('batch', 'prompt_tokens', 'new_tokens'))


def write_csv(path, records):
    assert records
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def config_text(config, cache=True):
    if config['backend'] == 'eager':
        attention = 'eager'
    else:
        attention = f'{config["bm"]}×{config["bn"]}, {config["warps"]} warps'
    return attention + (f' / {config["cache_mode"]}' if cache else '')


def lora_text(config):
    if config['method'] == 'full':
        return 'Full fine-tuning\nNo adapters'
    return (f'r={config["rank"]}, α={config["rank"]*config["scale"]:g}; LR={config["lr"]:.3g}\n'
            f'batch/micro={config["batch"]}/{config["microbatch"]}; {config["targets"]}\n'
            f'drop={config["dropout"]:.3g}; decay={config["weight_decay"]:.3g}')


def format_ratio(value):
    return 'Not eligible' if value is None else f'{value:.3f}×'


class Study:
    def __init__(self, title, folder):
        self.title = title
        self.folder = folder
        self.precision = 'FP16' if 'FP16' in title else 'FP32'
        self.task = 'Basketball' if 'Basketball' in title else 'SMS' if 'SMS' in title else 'E2E'
        self.training = rows(folder/'TRAINING.csv')
        self.quality = rows(folder/'QUALITY.csv')
        self.comparisons = rows(folder/'COMPARISONS.csv')
        self.raw = rows(folder/'CONFIRMATION.csv')
        self.cells = {(workload(r), state(r)): r for r in self.comparisons}
        self.measurements = {(workload(r), state(r), int(r['seed'])): r for r in self.raw}
        self.plan = json.loads((folder/'plan.json').read_text())
        # Ax run plans retain inherited configs; use actual confirmed training rows.
        self.configs = {}
        for level in LEVELS:
            group = self.group(level)
            configs = []
            for r in group:
                config = {k: r[k] for k in ('method','targets')}
                config.update({k:int(r[k]) for k in ('rank','batch','microbatch','length')})
                config.update({k:float(r[k]) for k in ('scale','lr','dropout','weight_decay')})
                configs.append(config)
            assert configs[0] == configs[1] == configs[2]
            self.configs[level] = configs[0]
        self.selections = {((int(r['workload']['batch']), int(r['workload']['prompt_tokens']), int(r['workload']['new_tokens'])), r['lora']):r
                           for r in json.loads((folder/'serving_selection.json').read_text())['selections']}
        self.gates = {}
        if (folder/'QUALITY_GATES.csv').exists():
            self.gates = {state(r):r['passed'] == 'True' for r in rows(folder/'QUALITY_GATES.csv')}
        self.metric = 'primary_correct' if self.task == 'Basketball' else 'accuracy' if self.task == 'SMS' else 'semantic_exact'
        self.metric_label = 'primary correct' if self.task == 'Basketball' else 'accuracy' if self.task == 'SMS' else 'semantic exact'
        assert len(self.cells) == 24*31

    def group(self, label):
        group = [r for r in self.training if r['label'] == label]
        assert len(group) == 3
        return group

    def natural(self, s):
        group = [r for r in self.quality if state(r) == s]
        assert len(group) == 3
        return mean(float(r[self.metric]) for r in group)

    def cell(self, s, w=MAIN):
        return self.cells[(w, s)]

    def eligible(self, s, w=MAIN):
        return int(self.cell(s, w)['passing_seeds']) == 3 and self.gates.get(s, True)

    def raw_config(self, s, w=MAIN, seed=42):
        return {k:self.measurements[(w,s,seed)][k] for k in CONFIG_KEYS}

    def paired(self, a, b, w):
        # a/b > 1 favors b; require complete numerical/token and available quality gates.
        if not self.eligible(a,w) or not self.eligible(b,w):
            return []
        return [float(self.measurements[(w,a,seed)]['wall_ms_median']) /
                float(self.measurements[(w,b,seed)]['wall_ms_median']) for seed in SEEDS]

    def tuning_rows(self):
        result=[]
        for component in ('LoRA', 'Attention', 'KV cache'):
            for level in LEVELS:
                if component == 'LoRA':
                    s=(level,'off','off')
                    values=[float(r['validation_nll']) for r in self.group(level)]
                    metric_value=mean(values)
                    metric='validation_nll'
                else:
                    s=('off', level, 'off') if component == 'Attention' else ('off','off',level)
                    values=[float(self.measurements[(MAIN,s,seed)]['wall_ms_median']) for seed in SEEDS]
                    metric_value=float(self.cell(s)['median_ms'])
                    metric='request_ms'
                r=self.cell(s)
                result.append(dict(study=self.title, component=component, level=level,
                                   metric=metric, value=metric_value, seed_values=json.dumps(values),
                                   passing_seeds=int(r['passing_seeds']), eligible=self.eligible(s),
                                   serving_ms=float(r['median_ms']), peak_MiB=float(r['peak_MiB']),
                                   serving_speedup=r['all_seeds_passing_speed_ratio'] if self.eligible(s) else '',
                                   natural_metric=self.metric, natural_mean=self.natural(s),
                                   state='/'.join(s), batch=1,prompt_tokens=896,new_tokens=64))
        return result

    def joint_rows(self):
        result=[]
        for w in sorted({workload(r) for r in self.comparisons}):
            ratios=self.paired(IND,JOINT,w)
            candidates=[r for r in self.comparisons if workload(r)==w and r['lora']=='best' and self.eligible(state(r),w)]
            fastest=min(candidates,key=lambda r:float(r['median_ms'])) if candidates else None
            independent=self.cell(IND,w); joint=self.cell(JOINT,w)
            min_ms=float(fastest['median_ms']) if fastest else None
            def is_minimum(s):
                return self.eligible(s,w) and min_ms is not None and abs(float(self.cell(s,w)['median_ms'])-min_ms)<1e-8
            config_ind=self.raw_config(IND,w)
            config_joint=self.raw_config(JOINT,w)
            result.append(dict(study=self.title,batch=w[0],prompt_tokens=w[1],new_tokens=w[2],
                               eligible_pair=bool(ratios),independent_over_joint=median(ratios) if ratios else '',
                               paired_seed_ratios=json.dumps(ratios),
                               independent_ms=independent['median_ms'],joint_ms=joint['median_ms'],
                               independent_passing_seeds=independent['passing_seeds'],joint_passing_seeds=joint['passing_seeds'],
                               settings_differ=config_ind!=config_joint,
                               independent_config=json.dumps(config_ind,sort_keys=True),joint_config=json.dumps(config_joint,sort_keys=True),
                               eligible_states=len(candidates),confirmation_min_state='/'.join(state(fastest)) if fastest else '',
                               confirmation_min_ms=min_ms if min_ms is not None else '',
                               independent_is_confirmation_min=is_minimum(IND),joint_is_confirmation_min=is_minimum(JOINT)))
        return result


def save_figure(fig, path):
    fig.savefig(path, dpi=200, facecolor='white')
    fig.savefig(path.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)


def set_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.titlesize':15,
                         'axes.labelsize':13,'xtick.labelsize':12,'ytick.labelsize':13,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#B4C0CB','text.color':NAVY,'axes.labelcolor':NAVY,
                         'xtick.color':NAVY,'ytick.color':NAVY,'pdf.fonttype':42})


def individual_figure(study, path):
    fig,axes=plt.subplots(3,1,figsize=(10,5.6))
    fig.subplots_adjust(left=.22,right=.985,top=.94,bottom=.07,hspace=.64)
    data=study.tuning_rows()
    for ax,component in zip(axes,('LoRA','Attention','KV cache')):
        group=[r for r in data if r['component']==component]
        values=[r['value'] for r in group]
        vmax=max(max(json.loads(r['seed_values'])) for r in group)
        for y,r in enumerate(group):
            color=(GRAY,TEAL,ORANGE)[y]
            diagnostic=component!='LoRA' and not r['eligible']
            ax.barh(y,r['value'],height=.6,color='#F5DDAD' if diagnostic else color,
                    edgecolor=ORANGE if diagnostic else color,hatch='///' if diagnostic else None,alpha=.92)
            points=json.loads(r['seed_values'])
            ax.scatter(points,np.full(3,y)+np.array([-.1,0,.1]),s=19,c=NAVY,zorder=3,alpha=.75)
            if component=='LoRA':
                label=f'{r["value"]:.4f} NLL'
            else:
                ratio=f'{float(r["serving_speedup"]):.2f}×' if r['serving_speedup'] else 'diagnostic'
                label=f'{r["value"]:,.1f} ms  |  {ratio}  |  {r["passing_seeds"]}/3'
            ax.text(vmax*1.035,y,label,ha='left',va='center',fontsize=12.5)
        title={'LoRA':'LoRA — validation NLL (lower is better)',
               'Attention':'FA1-derived attention — request latency (cache off)',
               'KV cache':'KV cache — request latency (eager attention)'}[component]
        ax.set_title(title,loc='left',pad=7,fontweight='bold')
        ax.set_yticks(range(3),LEVEL_LABELS if component=='LoRA' else ('Off (eager)' if component=='Attention' else 'Off (disabled)', 'Best tested', 'Worst tested'))
        ax.set_ylim(2.55,-.55)
        ax.set_xlim(0,vmax*(1.63 if component=='LoRA' else 1.95))
        ax.tick_params(axis='both',length=0)
        ax.grid(axis='x',color='#DCE5EB',alpha=.6,zorder=0)
        ax.set_axisbelow(True)
    save_figure(fig,path)


def joint_figure(studies, records, path):
    fig,axes=plt.subplots(2,1,figsize=(10,5.1))
    fig.subplots_adjust(left=.10,right=.99,top=.91,bottom=.12,hspace=.94)
    for ax,study in zip(axes,studies):
        grid=np.full((3,8),np.nan)
        data=[r for r in records if r['study']==study.title]
        for r in data:
            if r['eligible_pair']:
                col=PROMPTS.index(r['prompt_tokens'])*2+OUTPUTS.index(r['new_tokens'])
                grid[BATCHES.index(r['batch']),col]=float(r['independent_over_joint'])
        colors=plt.get_cmap('BrBG').copy();colors.set_bad('#E9EDF0')
        ax.imshow(grid,cmap=colors,norm=TwoSlopeNorm(vmin=.93,vcenter=1,vmax=1.07),aspect='auto')
        for y in range(3):
            for x in range(8):
                value=grid[y,x]
                color='white' if np.isfinite(value) and abs(value-1)>.045 else NAVY
                ax.text(x,y,f'{value:.3f}×' if np.isfinite(value) else '—',ha='center',va='center',fontsize=12,color=color)
        ax.set_yticks(range(3),[f'B{b}' for b in BATCHES])
        ax.set_xticks(range(8),[f'{p}/{n}' for p in PROMPTS for n in OUTPUTS],fontsize=12)
        ax.set_xlabel('Prompt / output tokens',labelpad=4)
        ax.set_title(study.precision+' — independent latency / joint latency',loc='left',fontweight='bold',pad=9)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.tick_params(length=0)
    save_figure(fig,path)


def search_records(study):
    if (study.folder/'TRIALS.csv').exists():
        result=[]
        for r in rows(study.folder/'TRIALS.csv'):
            if r['method']=='lora' and r['examples']=='9600' and r['seed']=='42':
                result.append(dict(study=study.title,rank=int(r['rank']),lr=float(r['lr']),validation_nll=float(r['validation_nll']),budget=9600))
        return result
    data=json.loads((study.folder/'ax_full_trials.json').read_text())
    return [dict(study=study.title,rank=int(r['config']['rank']),lr=float(r['config']['lr']),validation_nll=float(r['validation_nll']),budget=9600)
            for r in data if r.get('complete') and r.get('validation_nll') is not None]


def search_figure(studies, records, path):
    fig,axes=plt.subplots(3,2,figsize=(10,6.2))
    fig.subplots_adjust(left=.10,right=.97,top=.94,bottom=.09,hspace=.95,wspace=.32)
    # One task per row and one precision per column.
    ordered=[s for task in ('Basketball','E2E','SMS') for s in studies if s.task==task]
    for ax,study in zip(axes.flat,ordered):
        data=[r for r in records if r['study']==study.title]
        assert data,study.title
        ax.scatter([r['lr'] for r in data],[r['validation_nll'] for r in data],c=[r['rank'] for r in data],cmap='viridis',vmin=2,vmax=32,s=37,alpha=.85,edgecolors='white',linewidths=.3)
        ax.set_xscale('log')
        ax.set_xlim(8e-5,1.3e-3)
        ax.set_xticks([1e-4,3e-4,1e-3],['1e−4','3e−4','1e−3'])
        ax.set_title(study.task+' '+study.precision,loc='left',fontweight='bold')
        ax.set_ylabel('Val. NLL ↓')
        ax.tick_params(axis='both',labelsize=12,length=2)
        ax.grid(alpha=.18)
    fig.text(.53,.008,'Learning rate (log scale) • darker points = lower rank; lighter = higher rank',ha='center',fontsize=12)
    save_figure(fig,path)


def extension_figure(folder, path):
    fig,axes=plt.subplots(1,2,figsize=(10,4.1))
    fig.subplots_adjust(left=.26,right=.98,top=.88,bottom=.13,wspace=.38)
    cases=[('baseline','Full/eager/off'),('lora_tuned','LoRA only'),('attention_tuned','Attention only'),('cache_tuned','Cache only'),
           ('all_untuned','All, fixed defaults'),('all_individual','All, standalone transfer'),('all_conditional','All, conditional'),('all_joint','All, joint serving')]
    for ax,precision in zip(axes,('fp32','fp16')):
        data={r['case']:r for r in rows(folder/f'e2e_{precision}'/'comparison/SPEEDUPS.csv') if workload(r)==MAIN}
        for y,(key,label) in enumerate(cases):
            r=data[key]
            if r['speedup']:
                value=float(r['speedup'])
                ax.barh(y,value,color=TEAL if key=='all_joint' else GRAY,height=.65)
                ax.text(value+.045,y,f'{value:.2f}×',va='center',fontsize=12)
            else:
                ax.text(.06,y,f'Not eligible ({r["passing_seeds"]}/3)',va='center',fontsize=11,color='#9D641B')
        ax.axvline(1,color=ORANGE,ls='--',lw=1)
        ax.set_title(precision.upper(),fontweight='bold')
        ax.set_yticks(range(len(cases)),[label for _,label in cases] if precision=='fp32' else [])
        ax.set_ylim(len(cases)-.4,-.7)
        ax.set_xlim(0,6.8)
        ax.set_xlabel('Baseline speedup ↑')
        ax.grid(axis='x',alpha=.15)
        ax.set_axisbelow(True)
    save_figure(fig,path)


def build_tuning_edition(output, sources, overview):
    set_style()
    studies=[Study(title,folder) for title,folder,stem in sources if stem=='PERFORMANCE_REVIEW']
    assert len(studies)==6
    comparison_folder=next(folder for _,folder,stem in sources if stem=='OPTIMIZATION_COMPARISON')
    figures=output/'figures';figures.mkdir(exist_ok=True)
    tuning=[r for s in studies for r in s.tuning_rows()]
    combined=[r for s in studies for r in s.joint_rows()]
    search=[r for s in studies for r in search_records(s)]
    exact=[]
    for s in studies:
        for w in sorted({workload(r) for r in s.comparisons}):
            for label in ('off','best','poor'):
                exact.append(dict(study=s.title,scope='training',state=label,batch=w[0],prompt_tokens=w[1],new_tokens=w[2],config=json.dumps(s.configs[label],sort_keys=True)))
            for st in [('off','best','off'),('off','poor','off'),('off','off','best'),('off','off','poor'),IND,JOINT,JPOOR]:
                for seed in SEEDS:
                    exact.append(dict(study=s.title,scope='serving',state='/'.join(st),batch=w[0],prompt_tokens=w[1],new_tokens=w[2],seed=seed,config=json.dumps(s.raw_config(st,w,seed),sort_keys=True)))
    write_csv(output/'TUNING_SUMMARY.csv',tuning)
    write_csv(output/'TUNING_JOINT.csv',combined)
    write_csv(output/'TUNING_CONFIGS.csv',exact)
    write_csv(output/'TUNING_SEARCH.csv',search)
    for s in studies:individual_figure(s,figures/f'{s.folder.name}_best_poor_off.png')
    for task in ('Basketball','E2E','SMS'):
        ablation_figure([s for s in studies if s.task==task],figures/f'{task.lower()}_combinations.png')
        joint_figure([s for s in studies if s.task==task],combined,figures/f'{task.lower()}_independent_vs_joint.png')
    search_figure(studies,search,figures/'lora_search_sensitivity.png')
    extension_figure(comparison_folder,figures/'e2e_standalone_transfer.png')

    edition=ReadingEdition()
    edition.page('Hyperparameters: what tuning changes', 'Best tested, worst tested and off • Basketball, E2E and SMS • both precisions')
    edition.callout('The independently selected best settings are not consistently the fastest combination. Joint serving selection helps in many workloads, but does not always win confirmation. The tests establish best observed settings, not a global optimum over all three methods.')
    edition.h('Define what is tuned before comparing performance')
    edition.table(['Method','Tuned hyperparameters / meaning','Off control'],[
        ['FA1-derived attention','Query tile BM = 16/32; key tile BN = 32/64; GPU warps = 4/8. Eight tiled-kernel choices.','Eager attention'],
        ['KV cache','Mode: dynamic growth; static_request capacity = prompt + output − 1; static_context capacity = 1,024.','Cache disabled'],
        ['LoRA','Rank r; α/r scale; learning rate; target projections; dropout; weight decay; effective batch. Microbatch adjusted separately.','Task-trained full fine-tuning'],
    ],[94,302,108])
    edition.p('“Optimal” means best tested, not globally optimal. Best/worst LoRA settings are selected by validation NLL; FA/cache settings by calibration latency among passing choices. The selection is frozen before confirmation. A worst-tested choice is not a nominal default. Best tested can lose on confirmation; failed choices remain diagnostics.')
    edition.h('Does combining the best settings give the best result?')
    summary=[]
    for s in studies:
        group=[r for r in combined if r['study']==s.title]
        paired=[v for r in group for v in json.loads(r['paired_seed_ratios'])]
        valid=[r for r in group if r['eligible_pair']]
        summary.append([s.task+' '+s.precision,f'{len(valid)}/24',format_ratio(median(paired) if paired else None),f'{sum(r["independent_is_confirmation_min"] for r in group)}/24',f'{sum(r["joint_is_confirmation_min"] for r in group)}/24'])
    edition.table(['Study','Valid pairs','Ind./joint ↑','Ind. fastest','Joint fastest'],summary,[132,80,100,96,96])
    edition.p('Ratios pair the same seeds; >1 favors joint serving. “Fastest” counts the minimum confirmation latency among 11 tested serving states on the selected LoRA model. It is a post-hoc diagnostic, not a new tuning choice or a significant-win claim.')
    edition.p('Pages 2–7: best/worst/off graphs and exact hyperparameters. Pages 8–9: Basketball combined tuning and ablations. Pages 10–11: E2E. Pages 12–13: SMS. Page 14: LoRA search and training cost. Page 15: baseline, defaults, single methods and exact standalone transfer for E2E.')

    for s in studies:
        edition.page(s.task+' '+s.precision+' — best, worst and off','Serving graphs: batch 1 / prompt 896 / 64 output tokens • three model seeds')
        edition.figure(figures/f'{s.folder.name}_best_poor_off.png',
                       'Dots: individual seeds. LoRA: mean validation NLL. Serving: median latency; ratios require 3/3 parity. Hatching: diagnostic. Calibration labels can reverse on confirmation. Lower is better.')
        edition.h('The actual selected hyperparameters')
        edition.table(['Method','Best tested','Worst tested','Off'],[
            ['LoRA',lora_text(s.configs['best']),lora_text(s.configs['poor']),'Full tuning\nNo adapters'],
            ['Attention',config_text(s.raw_config(('off','best','off')),False),config_text(s.raw_config(('off','poor','off')),False),'Eager'],
            ['KV cache',s.raw_config(('off','off','best'))['cache_mode'],s.raw_config(('off','off','poor'))['cache_mode'],'Disabled'],
        ],[64,170,170,100])
        quality=[100*s.natural((level,'off','off')) for level in ('best','poor','off')]
        edition.p(f'Natural {s.metric_label}: best LoRA {quality[0]:.1f}%, worst LoRA {quality[1]:.1f}%, full control {quality[2]:.1f}%. These are separate held-out evaluations, not quality on synthetic timing prompts. Training length: {s.configs["best"]["length"]}.')
        extra=' SMS is one-label classification; multi-token cache gains are synthetic serving results.' if s.task=='SMS' else ''
        edition.p('FA/cache panels hold the full-control checkpoint fixed and disable the other serving optimization. Their combined settings can differ on LoRA (pages 8–13). Full-precision parameters and AdamW state are retained under FP16 autocast.'+extra)
        edition.p(f'Sources: {s.folder.name} / TRAINING, COMPARISONS, CONFIRMATION and QUALITY CSVs; serving_selection.json. All actual settings and seeds: TUNING_CONFIGS.csv.')

    for task in ('Basketball','E2E','SMS'):
        task_studies=[s for s in studies if s.task==task]
        edition.page(task+' — individual versus joint tuning', 'Selected LoRA checkpoint held fixed • independent versus joint attention/cache selection')
        edition.figure(figures/f'{task.lower()}_independent_vs_joint.png',
                       'Each cell is the median of three seed-paired independent/joint latency ratios. >1: joint is faster; <1: independent is faster. Gray: incomplete parity or failed available quality gates. B = batch size.')
        edition.h('Actual settings at batch 1 / prompt 896 / output 64')
        settings=[]
        for s in task_studies:
            settings.append([s.precision,lora_text(s.configs['best']),config_text(s.raw_config(IND)),config_text(s.raw_config(JOINT))])
        edition.table(['Precision','Fixed LoRA training settings','Independent FA / cache','Joint FA / cache'],settings,[66,170,134,134])
        outcome=[]
        for study in task_studies:
            group=[r for r in combined if r['study']==study.title]
            valid=[r for r in group if r['eligible_pair']]
            wins=sum(float(r['independent_over_joint'])>1 for r in valid)
            changed=sum(r['settings_differ'] for r in group)
            if valid:
                outcome.append(f'{study.precision}: joint faster in {wins}/{len(valid)} valid workloads; serving settings differ in {changed}/24.')
            else:
                outcome.append(f'{study.precision}: no complete parity-passing pair; settings differ in {changed}/24 workloads.')
        edition.callout(' '.join(outcome))
        edition.p('Main-study independent tuning reselects FA/cache separately on LoRA. Joint tuning searches 24 FA/cache pairs on that fixed LoRA model; it does not jointly search LoRA rank/LR. Exact standalone transfer is tested only for E2E (page 15). Identical settings can differ in repeated timings; ratios are descriptive, not significant-win claims.')

        edition.page(task+' — combinations and removals', 'Batch 1 / prompt 896 / output 64 • baseline, each method, combinations and ablations')
        edition.figure(figures/f'{task.lower()}_combinations.png', 'Bars are baseline/case speed ratios paired by seed. >1 is faster. Missing bars fail numerical/token or available quality gates in at least one seed. The full baseline is task-trained full fine-tuning, not untouched GPT-2.')
        data=[]
        for label,st in ABLATIONS:
            values=[]
            for study in task_studies:
                r=study.cell(st)
                values.append(f'{float(r["median_ms"]):.1f} | {r["passing_seeds"]}/3')
            data.append([label]+values)
        edition.table(['Configuration','FP32 ms | parity','FP16 ms | parity'],data,[236,134,134])
        edition.p('Partial-parity timings are diagnostic. Removing FA/cache holds the selected checkpoint fixed; replacing LoRA substitutes a trained full-control checkpoint and its settings, so equal task quality is not implied. Best/worst selections use calibration; confirmation is never reused to select them.')
        if task=='SMS':
            edition.p('SMS is one-label classification. These synthetic 64-token generation ratios do not establish a classification speedup. Held-out label quality and all seed measurements remain in the source CSVs.')

    edition.page('LoRA: search sensitivity and training cost', 'Full-budget seed-42 trials • 9,600 examples • other hyperparameters vary')
    edition.figure(figures/'lora_search_sensitivity.png','Each point is one completed LoRA candidate. Rank is shown by color (2–32). Other parameters also vary: these plots show associations, not an isolated causal effect of learning rate. Screening and full-budget losses are not pooled.')
    edition.table(['Study','Update seconds: full / best / worst','Peak MiB: full / best / worst'],[
        [s.task+' '+s.precision,
         ' / '.join(f'{median(float(r["training_update_seconds"]) for r in s.group(level)):.1f}' for level in ('off','best','poor')),
         ' / '.join(f'{median(float(r["peak_training_bytes"])/2**20 for r in s.group(level)):.0f}' for level in ('off','best','poor'))] for s in studies
    ],[132,186,186])
    edition.p('Update seconds sum successful training updates and exclude tuning, evaluation and checkpoint overhead. Full and LoRA search budgets differ. Peak memory includes FP32 parameters/gradients/AdamW state in both policies; FP16 autocast does not halve stored model weights. KV caching is inference-only.')

    edition.page('E2E: standalone settings versus combined tuning', 'Exact transfer extension • batch 1 / prompt 896 / output 64')
    edition.figure(figures/'e2e_standalone_transfer.png','Fixed defaults are nominal unoptimized settings, not the worst observed choice. Standalone transfer carries full-control FA/cache settings onto LoRA; conditional reselects them separately on LoRA; joint selects the pair on that same LoRA model.')
    comparison_text=(comparison_folder/'OPTIMIZATION_COMPARISON.md').read_text()
    fixed=json.loads(next(line for line in comparison_text.splitlines() if line.startswith('Fixed LoRA: ')).split(': ',1)[1])
    edition.p('Fixed LoRA defaults: '+lora_text(fixed).replace('\n','; ')+'. Selected LoRA training settings are on pages 4–5.')
    edition.h('Actual combined serving settings (seed 42, this workload)')
    data=[]
    export=[]
    for precision in ('fp32','fp16'):
        folder=comparison_folder/f'e2e_{precision}'/'comparison'
        configs={r['case']:json.loads(r['config']) for r in rows(folder/'EXACT_SERVING_CONFIGS.csv') if workload(r)==MAIN and r['seed']=='42'}
        data.append([precision.upper(),config_text(configs['all_untuned']),config_text(configs['all_individual']),config_text(configs['all_joint'])])
        for r in rows(folder/'INDIVIDUAL_VS_JOINT.csv'):
            export.append(dict(study='E2E '+precision.upper(),**r))
    edition.table(['FP','Fixed defaults','Standalone transfer','Joint serving'],data,[44,146,157,157])
    write_csv(output/'E2E_TRANSFER.csv',export)
    edition.h('Does the joint choice win in every workload?')
    data=[]
    for precision in ('FP32','FP16'):
        group=[r for r in export if r['study']=='E2E '+precision]
        valid=[r for r in group if r['passing']=='True']
        data.append([precision,f'{len(valid)}/72',f'{sum(r["settings_differ"]=="True" for r in group)}/72',format_ratio(median(float(r['individual_over_joint']) for r in valid) if valid else None),str(sum(float(r['individual_over_joint'])<1 for r in valid)) if valid else 'Not eligible'])
    edition.table(['FP','Passing pairs','Settings differ','Transfer/joint ↑','Joint slower'],data,[44,100,112,128,120])
    edition.p('Ratios above 1 favor joint serving. Confirmation can reverse calibration rankings. Neither this extension nor the main study jointly searches LoRA training hyperparameters and serving latency; “best overall” is limited to measured candidates at a specified workload and quality requirement. FP16 failed pairs cannot substantiate output-preserving speedups.')
    assert len(edition.pages)==15
    edition.write(output)

ABLATIONS = [
    ('Baseline: full / eager / no cache',OFF),
    ('LoRA alone',('best','off','off')),
    ('Attention alone',('off','best','off')),
    ('KV cache alone',('off','off','best')),
    ('All three: independent best',IND),
    ('All three: joint best',JOINT),
    ('All three: joint worst',JPOOR),
    ('Remove FA (LoRA + cache)',('best','off','best')),
    ('Remove cache (LoRA + FA)',('best','best','off')),
    ('Replace LoRA with full tuning',('off','best','best')),
]


def ablation_figure(studies,path):
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    fig.subplots_adjust(left=.31,right=.98,top=.90,bottom=.13,wspace=.38)
    for ax,study in zip(axes,studies):
        for y,(_,st) in enumerate(ABLATIONS):
            r=study.cell(st)
            if study.eligible(st):
                value=float(r['all_seeds_passing_speed_ratio'])
                ax.barh(y,value,color=TEAL if st==JOINT else GRAY,height=.7)
                ax.text(value+.05,y,f'{value:.2f}×',va='center',fontsize=11)
            else:
                ax.text(.06,y,f'Failed ({r["passing_seeds"]}/3)',va='center',fontsize=11,color='#9D641B')
        ax.axvline(1,color=ORANGE,ls='--',lw=1)
        ax.set_title(study.precision,fontweight='bold')
        ax.set_yticks(range(len(ABLATIONS)),[label for label,_ in ABLATIONS] if study.precision=='FP32' else [],fontsize=12)
        ax.set_ylim(len(ABLATIONS)-.3,-.7)
        ax.set_xlim(0,7.4)
        ax.set_xlabel('Baseline speedup ↑')
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    save_figure(fig,path)
