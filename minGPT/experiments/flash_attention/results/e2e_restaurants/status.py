import json,subprocess,sys
from pathlib import Path
out=Path(sys.argv[1]);jobs=json.loads((out/'jobs.json').read_text())
subprocess.run(['sacct','-j',','.join(j['job'] for j in jobs),'--format=JobID,JobName,State,ExitCode,Elapsed','-P'],check=True)
for run in sorted(out.glob('e2e_fp*')):
    completed=sum(json.loads(p.read_text()).get('complete',False) for p in (run/'trials').glob('*/result.json'))
    print(run.name,'completed training trials:',completed)
    if (run/'REPORT_STATUS.json').exists():print((run/'REPORT_STATUS.json').read_text())
