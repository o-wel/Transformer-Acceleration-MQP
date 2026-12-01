"""Summarize Kineto traces and compiled SASS without inferring hardware counters."""
import argparse, collections, csv, gzip, json, re, shutil, subprocess
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args()
    summaries={}
    for trace in sorted(a.results.glob('*.trace.json.gz')):
        with gzip.open(trace,'rt') as f:events=json.load(f)['traceEvents']
        groups=collections.defaultdict(lambda:dict(count=0,total_gpu_us=0))
        launches=[]
        for event in events:
            if event.get('cat')!='kernel':continue
            row=groups[event['name']];row['count']+=1;row['total_gpu_us']+=event.get('dur',0)
            if event['name']=='_fwd':
                args=event.get('args',{})
                launches.append(dict(duration_us=event.get('dur'),grid=args.get('grid'),block=args.get('block'),
                                     registers_per_thread=args.get('registers per thread'),shared_bytes=args.get('shared memory')))
        groups=dict(sorted(groups.items(),key=lambda item:-item[1]['total_gpu_us']))
        summaries[trace.name]=dict(total_kernel_us=sum(x['total_gpu_us'] for x in groups.values()),
                                   kernels=groups,fa_launches=launches)
    (a.results/'trace_summary.json').write_text(json.dumps(summaries,indent=2))
    binary_tool=shutil.which('cuobjdump') or '/cm/shared/apps/cuda12.6/toolkit/12.6.3/bin/cuobjdump'
    resources=[]
    for metadata in sorted((a.results/'triton-cache').glob('*/_fwd.json')):
        d=json.loads(metadata.read_text());cubin=metadata.with_suffix('.cubin')
        if not cubin.exists():continue
        resource=subprocess.run([binary_tool,'--dump-resource-usage',str(cubin)],capture_output=True,text=True,check=True).stdout
        sass=subprocess.run([binary_tool,'--dump-sass',str(cubin)],capture_output=True,text=True,check=True).stdout
        row=dict(cache=str(metadata.parent),warps=d['num_warps'],shared_bytes=d['shared'],resources=resource,
                 local_load_instructions=len(re.findall(r'\bLDL\b',sass)),
                 local_store_instructions=len(re.findall(r'\bSTL\b',sass)),
                 fma_instructions=len(re.findall(r'\bFFMA\b',sass)),
                 tensor_instructions=len(re.findall(r'\b[HI]MMA\b',sass)))
        resources.append(row)
        (a.results/(metadata.parent.name+'.sass')).write_text(sass)
    (a.results/'compiled_resources.json').write_text(json.dumps(resources,indent=2))
    timings=json.loads((a.results/'timings.json').read_text())
    with (a.results/'timing_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['configuration','wall_ms','prefill_ms','decode_ms','peak_allocated_mib','tokens_equal'])
        writer.writeheader()
        for row in timings:
            t=row['medians'];writer.writerow(dict(configuration=row['name'],wall_ms=t['wall_ms'],
                prefill_ms=t['prefill_ms'],decode_ms=t['decode_ms'],
                peak_allocated_mib=t['peak_allocated_bytes']/2**20,tokens_equal=row['tokens_equal']))
    print((a.results/'timing_summary.csv').read_text())
    for name,summary in summaries.items():
        print(name,'total kernel ms',round(summary['total_kernel_us']/1000,3))
        for kernel,v in list(summary['kernels'].items())[:4]:print(' ',v['count'],round(v['total_gpu_us']/1000,3),kernel[:90])

if __name__=='__main__':main()
