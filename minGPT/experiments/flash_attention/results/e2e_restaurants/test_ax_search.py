import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import ax_search
import engine

@unittest.skipUnless(importlib.util.find_spec('ax'), 'Requires isolated Ax environment')
class AxRecovery(unittest.TestCase):
    def test_interruption_recovers_pending_trial_and_does_not_repeat_completed_work(self):
        warm=[dict(config=engine.grid()[i]) for i in [0,19,45,70]]
        failed=[False]; calls=[]
        def trial(out,cfg,budget,seed):
            calls.append(cfg)
            if len(calls)==3 and not failed[0]:
                failed[0]=True
                raise RuntimeError('Injected worker interruption')
            return dict(validation_nll=1+(cfg['lr']*1000-.3)**2+cfg['dropout']+.01*cfg['rank'])
        s=SimpleNamespace(write=engine.write,trial=trial,torch=__import__('torch'))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            with self.assertRaisesRegex(RuntimeError,'Injected'):
                ax_search.run_search(s,out,'screen',warm,1,1200)
            journal=json.loads((out/'ax_screen.json').read_text())
            self.assertEqual(len(journal['rows']),2)
            self.assertIsNotNone(journal['pending'])
            interrupted=calls[-1]
            calls.clear()
            rows=ax_search.run_search(s,out,'screen',warm,1,1200)
            self.assertEqual(calls[0],interrupted)
            self.assertEqual(len(calls),3)
            self.assertEqual(rows[-1]['origin'],'ax_model_based')
            calls.clear()
            self.assertEqual(ax_search.run_search(s,out,'screen',warm,1,1200),rows)
            self.assertFalse(calls)
            self.assertFalse(ax_search.client('independent_full')._experiment.trials)
