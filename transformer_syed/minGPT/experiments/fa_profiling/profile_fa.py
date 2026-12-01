"""Read-only diagnostic of frozen basketball FP32 study; no training or edits to study."""
import argparse, csv, gc, gzip, hashlib, importlib.util, json, os, platform, shutil, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT/'experiments/ax_optimization/runs/20261116_ax_reference_v1'
FROZEN = STUDY/'snapshot/repo'
RUN = STUDY/'basketball_fp32'


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=str))


def setup():
    sys.path.insert(0, str(FROZEN/'experiments/ax_optimization'))
    spec = importlib.util.spec_from_file_location('profile_frozen_runner', FROZEN/'experiments/ax_optimization/runner.py')
    r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
    r.s.TASK='basketball'; r.s.PRECISION='fp32'
    r.s.setup(); r.m.install_capacity_cache()
    return r


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--kernel-only',action='store_true'); p.add_argument('--warps',type=int,default=8)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    r=setup(); torch=r.s.torch
    import attention
    device=torch.cuda.get_device_properties(0)
    meta=dict(host=platform.node(),job=os.environ.get('SLURM_JOB_ID'),torch=torch.__version__,
              cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),sm_count=device.multi_processor_count,
              precision='FP32; TF32 disabled',seed=42,study=str(RUN),frozen_source=str(FROZEN),
              kernel_source=attention.__file__,kernel_sha256=hashlib.sha256(Path(attention.__file__).read_bytes()).hexdigest())
    save(a.out/'environment.json',meta)
    print(json.dumps(meta),flush=True)
    if a.kernel_only:
        # Warm compile outside the Nsight capture range, then collect one launch.
        attention.BM,attention.BN,attention.WARPS=32,64,a.warps
        q=torch.randn(1,12,896,64,device='cuda'); k=torch.randn_like(q); v=torch.randn_like(q)
        with torch.inference_mode():
            for _ in range(3): attention.forward(q,k,v,0)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            attention.forward(q,k,v,0)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        return

    from experiments.kv_cache.benchmark import timed_generate
    workload=dict(batch=1,prompt_tokens=896,new_tokens=64)
    wi=r.m.WORKLOADS.index(workload)
    prompt=torch.randint(0,50257,(1,896),generator=torch.Generator().manual_seed(987+wi)).cuda()
    config_eager=dict(backend='eager',bm=16,bn=32,warps=4,cache_mode='off')
    config_fa=dict(backend='fa1',bm=32,bn=64,warps=8,cache_mode='off')
    config_poor=dict(config_fa,warps=4)
    cases=[('full_eager', 'off', config_eager),('full_fa8','off',config_fa),('full_fa4','off',config_poor),
           ('lora_cached_eager','best',dict(config_eager,cache_mode='dynamic')),
           ('lora_cached_fa8','best',dict(config_fa,cache_mode='dynamic'))]
    results=[]; refs={}; model=None; previous=None
    for name,label,config in cases:
        if label!=previous:
            if model is not None: del model; gc.collect(); torch.cuda.empty_cache()
            model=r.load_model(RUN,label,42).eval(); previous=label
        r.m.configure(model,config,workload)
        with torch.inference_mode():
            for _ in range(2): output,_=timed_generate(model,prompt,64,config['cache_mode']!='off')
            samples=[]
            for _ in range(3):
                output,sample=timed_generate(model,prompt,64,config['cache_mode']!='off'); samples.append(sample)
            if label not in refs: refs[label]=output.detach().clone()
            tokens_equal=bool(torch.equal(output,refs[label]))
            row=dict(name=name,label=label,configuration=config,tokens_equal=tokens_equal,samples=samples,
                     medians={k:statistics.median(x[k] for x in samples) for k in samples[0]})
            results.append(row);save(a.out/'timings.json',results)
            print('TIMING',name,json.dumps(row['medians']),'tokens_equal',tokens_equal,flush=True)
            # Tracing is separate from uninstrumented timing. Full 64-token request.
            if name in ('full_eager','full_fa8','lora_cached_eager','lora_cached_fa8'):
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                                            record_shapes=True,profile_memory=True) as prof:
                    with torch.profiler.record_function(name):
                        traced,_=timed_generate(model,prompt,64,config['cache_mode']!='off')
                    torch.cuda.synchronize()
                trace=a.out/(name+'.trace.json');prof.export_chrome_trace(str(trace))
                with trace.open('rb') as src,gzip.open(str(trace)+'.gz','wb') as dst:shutil.copyfileobj(src,dst)
                trace.unlink()
                events=[]
                for e in prof.key_averages():
                    events.append(dict(name=e.key,count=e.count,self_cpu_us=e.self_cpu_time_total,
                                       self_device_us=getattr(e,'self_device_time_total',0),
                                       device_us=getattr(e,'device_time_total',0)))
                save(a.out/(name+'.operators.json'),events)
                (a.out/(name+'.operators.txt')).write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=35))
                print('TRACE_COMPLETE',name,flush=True)
                del prof,traced;gc.collect()
    del model;gc.collect();torch.cuda.empty_cache()
    # Attention-only benchmark at the first and last uncached context lengths,
    # plus one-query cached decode. No model/MLP costs enter these timings.
    kernel_rows=[]
    for nq,nk,past in [(896,896,0),(959,959,0),(1,959,958)]:
        torch.manual_seed(42)
        q=torch.randn(1,12,nq,64,device='cuda');k=torch.randn(1,12,nk,64,device='cuda');v=torch.randn_like(k)
        mask=torch.arange(nk,device='cuda')[None,:]<=past+torch.arange(nq,device='cuda')[:,None]
        def eager():
            scores=(q@k.transpose(-2,-1))/8
            return scores.masked_fill(~mask,-torch.inf).softmax(-1)@v
        with torch.inference_mode():
            ref=eager()
            for mode in ['eager','fa8','fa4']:
                if mode!='eager':attention.BM,attention.BN,attention.WARPS=32,64,int(mode[-1])
                fn=eager if mode=='eager' else lambda:attention.forward(q,k,v,past)[0]
                for _ in range(5):out=fn()
                torch.cuda.synchronize();samples=[]
                for _ in range(15):
                    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    start.record();out=fn();end.record();end.synchronize();samples.append(start.elapsed_time(end))
                row=dict(mode=mode,nq=nq,nk=nk,past=past,event_ms_median=statistics.median(samples),samples=samples,
                         max_abs_error=float((out-ref).abs().max()),allclose=bool(torch.allclose(out,ref,atol=3e-4,rtol=3e-4)))
                if mode!='eager':
                    _,_,compiled=attention.forward(q,k,v,past)
                    row['kernel']=dict(grid=[12],warps=attention.WARPS,
                        n_regs=getattr(compiled,'n_regs',None),n_spills=getattr(compiled,'n_spills',None),
                        shared_bytes=getattr(compiled.metadata,'shared',None))
                    stem=f'{mode}_q{nq}_k{nk}'
                    for fmt in ['ptx','ttgir']:
                        if fmt in compiled.asm:(a.out/(stem+'.'+fmt)).write_text(compiled.asm[fmt])
                kernel_rows.append(row);save(a.out/'attention_only.json',kernel_rows)
                print('ATTENTION_ONLY',json.dumps({k:v for k,v in row.items() if k!='samples'}),flush=True)
    save(a.out/'complete.json',dict(complete=True,all_tokens_equal=all(r['tokens_equal'] for r in results),
                                  all_attention_close=all(r['allclose'] for r in kernel_rows)))
    print('PROFILE_COMPLETE',flush=True)

if __name__=='__main__':main()
