import csv
import json
from pathlib import Path
import tempfile
import unittest
from report_ax import build

class QualityReportTests(unittest.TestCase):
    def test_changed_task_predictions_disqualify_timing_claim(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            out=Path(directory)/'spam_fp16';out.mkdir();plan=dict(task='spam',precision='fp16',configs={})
            (out/'plan.json').write_text(json.dumps(plan));quality=[]
            for seed in (42,43,44):
                for attention in ('off','best'):
                    quality.append(dict(seed=seed,state=dict(lora='best',attention=attention,cache='off'),status='measured',
                        validation_nll=.1,metrics=dict(spam_f1=.9 if attention=='off' else .85)))
            (out/'quality-0.json').write_text(json.dumps(quality));build(out,plan)
            with (out/'QUALITY_GATES.csv').open() as stream:rows=list(csv.DictReader(stream))
            self.assertEqual(next(r for r in rows if r['attention']=='off')['passed'],'True')
            self.assertEqual(next(r for r in rows if r['attention']=='best')['passed'],'False')
            self.assertEqual(json.loads((out/'REPORT_STATUS.json').read_text())['status'],'PARTIAL')
            self.assertIn('FP64',(out/'PERFORMANCE_REVIEW.md').read_text())

if __name__=='__main__':unittest.main()
