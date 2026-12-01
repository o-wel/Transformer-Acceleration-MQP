"""Standalone measured sensitivity figures; no interpolation of missing results."""
import os,sys
from collections import defaultdict
from pathlib import Path

def build(out,trials,lr,interactions):
    sys.path.insert(0,os.environ.get('MQP_REPORT_DEPS',str(Path(__file__).resolve().parent/'.report_deps')))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import statistics as st
    import numpy as np
    os.environ.setdefault('MPLCONFIGDIR',str(out/'report-mpl'))
    paths=[]
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(out/(name+'.'+ext),dpi=160)
        plt.close(fig);paths.append(name+'.png')
    core=[r for r in trials if r['method']=='lora' and r['examples']==1200 and r['seed']==42]
    if core:
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,target in zip(axes,['attention','all']):
            image=[]
            for rank in [2,4,8,16,32]:
                image.append([st.median(vals) if (vals:=[r['validation_nll'] for r in core if r['targets']==target and r['rank']==rank and r['lr']==lr]) else np.nan for lr in [1e-4,3e-4,1e-3]])
            im=ax.imshow(image,aspect='auto');ax.set_xticks(range(3),['1e-4','3e-4','1e-3']);ax.set_yticks(range(5),[2,4,8,16,32]);ax.set(xlabel='AdamW learning rate',ylabel='LoRA rank',title=target+' projections')
            fig.colorbar(im,ax=ax,label='Median validation NLL across scales')
        save(fig,'core_sensitivity')
    full=[r for r in trials if r['method']=='lora' and r['examples']==9600 and r['seed']==42]
    if full:
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,metric,label in [(axes[0],'training_update_seconds','Total update compute (s)'),(axes[1],'peak_training_bytes','Peak allocated training memory (MiB)')]:
            ax.scatter([r[metric]/(2**20 if metric=='peak_training_bytes' else 1) for r in full],[r['validation_nll'] for r in full],c=[r['rank'] for r in full],cmap='viridis')
            ax.set(xlabel=label,ylabel='Validation NLL',title='Full-budget candidates, seed 42')
        save(fig,'quality_cost')
    if lr:
        fig,ax=plt.subplots(figsize=(8,4));ax.bar(range(len(lr)),[r['nll_ratio'] for r in lr]);ax.set(xlabel='Matched rank/scale/target group',ylabel='Worst / best validation NLL',title='Learning-rate sensitivity at fixed remaining settings');save(fig,'lr_sensitivity')
    valid=[r for r in interactions if r['passing']]
    if valid:
        fig,ax=plt.subplots(figsize=(8,4));ax.hist([r['independent_over_joint'] for r in valid],bins=15);ax.axvline(1,color='black',linestyle='--');ax.set(xlabel='Independent / joint selected latency',ylabel='Passing seed/workload comparisons',title='Joint tuning benefit or reversal on confirmation');save(fig,'joint_vs_individual')
    return paths
