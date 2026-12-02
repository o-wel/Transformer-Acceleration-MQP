"""Warm-started Ax search; budgets have independent surrogate models and journals."""
import gc
import hashlib
import json
import statistics
from pathlib import Path

KEYS = ('rank', 'scale', 'lr', 'targets', 'dropout', 'weight_decay', 'batch')

def config(parameters):
    batch = int(parameters['batch'])
    return dict(method='lora', **parameters, microbatch=min(batch, 8), length=256)

def client(name):
    from ax.api.client import Client
    from ax.api.configs import ChoiceParameterConfig as Choice, RangeParameterConfig as Range
    c = Client(random_seed=20261116)
    c.configure_experiment(name=name, parameters=[
        Choice(name='rank', values=[2,4,8,16,32], parameter_type='int'),
        Choice(name='scale', values=[1.,2.,4.], parameter_type='float'),
        Range(name='lr', bounds=(1e-4,1e-3), parameter_type='float', scaling='log'),
        Choice(name='targets', values=['attention','all'], parameter_type='str', is_ordered=False),
        Range(name='dropout', bounds=(0.,.1), parameter_type='float'),
        Range(name='weight_decay', bounds=(0.,.1), parameter_type='float'),
        Choice(name='batch', values=[4,8,16] if name.endswith('_screen') else [4,8,16,32], parameter_type='int')])
    c.configure_optimization(objective='-validation_nll')
    # Each search is explicitly seeded by measured trials before first generation.
    c.configure_generation_strategy(initialization_budget=0, initialize_with_center=False,
                                    use_existing_trials_for_initialization=True)
    return c

def persist(s, out, name, c, rows, pending):
    temporary = out / f'.ax_{name}_client.json'
    c.save_to_json_file(filepath=str(temporary))
    s.write(out / f'ax_{name}.json', dict(client=json.loads(temporary.read_text()), rows=rows, pending=pending))
    temporary.unlink()

def run_search(s, out, name, warm, attempts, budget):
    from ax.api.client import Client
    state = out / f'ax_{name}.json'
    if state.exists():
        saved = json.loads(state.read_text())
        temporary = out / f'.ax_{name}_client.json'
        s.write(temporary, saved['client'])
        c = Client.load_from_json_file(filepath=str(temporary)); temporary.unlink()
        rows, pending = saved['rows'], saved['pending']
    else:
        c = client(out.name + '_' + name); rows = []; pending = None
        persist(s,out,name,c,rows,pending)
    # The entire optimizer + ledger + pending suggestion is one atomic transaction.
    # A restart therefore either repeats a cached trial or resumes the same suggestion.
    while len(rows) < len(warm) + attempts:
        if pending is None:
            if len(rows) < len(warm):
                parameters = {k:warm[len(rows)]['config'][k] for k in KEYS}
                index = c.attach_trial(parameters=parameters)
                origin = 'grid_initialization' if name == 'screen' else 'screen_finalist_retrained'
            else:
                index, parameters = next(iter(c.get_next_trials(max_trials=1).items()))
                origin = 'ax_model_based'
            pending = dict(index=index, parameters=parameters, origin=origin)
            persist(s,out,name,c,rows,pending)
        cfg = config(pending['parameters'])
        try:
            r = s.trial(out,cfg,budget,42)
            c.complete_trial(trial_index=pending['index'], raw_data={'validation_nll':r['validation_nll']})
            record = dict(pending, config=cfg, complete=True, examples=budget, validation_nll=r['validation_nll'])
        except s.torch.cuda.OutOfMemoryError:
            c.mark_trial_failed(trial_index=pending['index'])
            record = dict(pending, config=cfg, complete=False, examples=budget, status='oom')
            gc.collect(); s.torch.cuda.empty_cache()
        rows.append(record); pending = None
        persist(s,out,name,c,rows,pending)
        print('AX',name,len(rows),len(warm)+attempts,record.get('validation_nll',record.get('status')),flush=True)
    s.write(out/f'ax_{name}_trials.json',rows)
    return rows

def reuse_screen(s, out):
    migration = json.loads((out.parent/'AX_MIGRATION.json').read_text())
    frozen=Path(__file__).parent/'AX_MIGRATION.json'
    assert json.loads(frozen.read_text())==migration, 'Import provenance changed'
    source = Path(migration['source'])
    # Exact source/data hashes were verified before submission and are checked again.
    old = json.loads((source/'SNAPSHOT_SHA256.json').read_text())
    new = json.loads((out.parent/'SNAPSHOT_SHA256.json').read_text())
    for name in migration['compatibility_files']:
        assert old[name] == new[name], name
        assert hashlib.sha256((source/'snapshot/repo'/name).read_bytes()).hexdigest() == old[name], name
    reused = []
    if s.PRECISION == 'fp32':
        for f in sorted((source/'e2e_fp32/trials').glob('*/result.json')):
            r = json.loads(f.read_text())
            if not (r.get('complete') and r['examples']==1200 and r['seed']==42): continue
            assert r['task']=='e2e' and r['precision']=='fp32' and r['config'] in s.grid()
            checkpoint = Path(r['checkpoint'])
            assert checkpoint.is_file()
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            dest = out/'trials'/s.uid(dict(config=r['config'],examples=1200,seed=42))/'result.json'
            if not dest.exists(): s.write(dest,r)
            reused.append(dict(source=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),checkpoint_sha256=digest))
        assert len(reused)==90, f'Expected completed 90-grid initialization, found {len(reused)}'
    s.write(out/'AX_REUSED_TRIALS.json',reused)

def search(s, out):
    import importlib.metadata
    expected=json.loads((Path(__file__).parent/'AX_RUNTIME.json').read_text())
    for package,version in expected.items():
        assert importlib.metadata.version(package)==version, package
    reuse_screen(s,out)
    # FP16 retrains the identical initialization grid under its own precision.
    warm = [dict(config=c) for c in s.grid()]
    screen = run_search(s,out,'screen',warm,30,1200)
    successful = [r for r in screen if r['complete']]
    unique = {s.uid(r['config']):r for r in successful}
    warm_full = sorted(unique.values(),key=lambda r:r['validation_nll'])[:9]
    assert len(warm_full)==9
    full = run_search(s,out,'full',warm_full,16,9600)
    unique = {s.uid(r['config']):r for r in full if r['complete']}
    ordered = sorted(unique.values(),key=lambda r:r['validation_nll'])
    assert len(ordered)>=3
    groups=[]; confirmations=[]
    for r in ordered[:3]:
        rr=[s.trial(out,r['config'],9600,seed) for seed in [42,43,44]]
        confirmations += rr
        groups.append(dict(config=r['config'],mean_validation_nll=statistics.mean(x['validation_nll'] for x in rr),
                           stdev_validation_nll=statistics.stdev(x['validation_nll'] for x in rr)))
    groups.sort(key=lambda r:r['mean_validation_nll'])
    controls=[dict(groups[0]['config'],method='full',lr=lr) for lr in [1e-4,3e-4,1e-3]]
    full_control=[s.trial(out,c,9600,42) for c in controls]
    control=min(full_control,key=lambda r:r['validation_nll'])['config']
    full_control += [s.trial(out,control,9600,seed) for seed in [43,44]]
    s.write(out/'selection.json',dict(frozen_before_test=True,criterion='three-seed mean validation NLL',ranked=groups,
        winner=groups[0]['config'],full_control=control,note='Best observed in warm-started Ax search, not global optimum'))
    s.write(out/'confirm.json',confirmations+full_control)
    s.write(out/'AX_SEARCH_STATUS.json',dict(complete=True,screen_attempts=len(screen),full_attempts=len(full),
        screen_model_based_attempts=30,full_model_based_attempts=16,grid_initialization=90,
        full_retrained_initialization=9,objective='validation_nll',budgets_pooled=False))


def diagnostics(s,out):
    winner=json.loads((out/'selection.json').read_text())['winner']
    configs=[dict(winner,microbatch=n) for n in [1,2,4,8] if n<=winner['batch']]
    configs += [dict(winner,length=n) for n in [384,512]]
    s.write(out/'ax_diagnostics.json',[s.trial(out,c,9600,42) for c in configs])
