import unittest
from task import score,canonical,encode
class Correctness(unittest.TestCase):
    mr='name[The Eagle], food[Italian], priceRange[cheap], familyFriendly[no]'
    def test_paraphrases(self):
        for t in ['The Eagle serves cheap Italian food and is not family friendly.', 'For inexpensive Italian food, try The Eagle. It is adults only.']:
            self.assertEqual(score(self.mr,t)['semantic_exact'],1)
    def test_contradiction(self):
        self.assertGreater(score(self.mr,'The Eagle offers expensive Italian food and is family friendly.')['slot_error_rate'],0)
    def test_omission(self):
        self.assertGreater(score(self.mr,'The Eagle serves Italian food.')['missing'],0)
    def test_addition(self):
        self.assertGreater(score(self.mr,'The Eagle is by the river and serves cheap Italian food. Adults only.')['added'],0)
    def test_canonical_order(self):
        self.assertEqual(canonical('food[Italian], name[The Eagle]'),canonical('name[The Eagle], food[Italian]'))
    def test_no_reference_leak(self):
        from task import prompt
        self.assertNotIn('secret answer',prompt(dict(mr=self.mr,reference='secret answer')))
if __name__=='__main__':unittest.main()

class Reporting(unittest.TestCase):
    def test_partial_report_and_priority_profiles(self):
        import json,tempfile
        from pathlib import Path
        from reporting import build
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            for index,lr in enumerate([1e-4,3e-4,1e-3]):
                for examples in [1200,9600]:
                    config=dict(method='lora',rank=4,scale=2.,lr=lr,targets='all',dropout=0.,weight_decay=0.,batch=8,microbatch=8,length=256)
                    trial=dict(config=config,examples=examples,seed=42,gpu='test-fixture',complete=True,
                        sample_sha256='same-stream',validation_nll=[.6,.3,.9][index],median_step_ms=10.,step_ms=[10.,11.],
                        elapsed_seconds=1.,peak_training_bytes=100+index,selected_step=1)
                    p=out/'trials'/f'{examples}-{index}'/'result.json';p.parent.mkdir(parents=True);p.write_text(json.dumps(trial))
            build(out)
            self.assertEqual(json.loads((out/'REPORT_STATUS.json').read_text())['status'],'PARTIAL')
            self.assertTrue((out/'PRIORITY_PROFILES.csv').exists())
            self.assertIn('0.0003',(out/'LR_SENSITIVITY.csv').read_text())
    def test_pareto(self):
        from reporting import pareto
        a=dict(validation_nll=1,training_update_seconds=2,peak_training_bytes=3)
        b=dict(validation_nll=2,training_update_seconds=3,peak_training_bytes=4)
        c=dict(validation_nll=2,training_update_seconds=1,peak_training_bytes=3)
        self.assertEqual(pareto([a,b,c]),[a,c])


class AdaptiveReporting(unittest.TestCase):
    def test_different_dropout_is_not_a_matched_lr_contrast(self):
        import json,tempfile
        from pathlib import Path
        from reporting import build
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            for i,lr in enumerate([1e-4,3e-4,1e-3]):
                c=dict(method='lora',rank=4,scale=2.,lr=lr,targets='all',dropout=i*.01,weight_decay=0.,batch=8,microbatch=8,length=256)
                r=dict(config=c,examples=1200,seed=42,gpu='test',complete=True,sample_sha256='same',validation_nll=.5,
                       median_step_ms=10.,step_ms=[10.],elapsed_seconds=1.,peak_training_bytes=100,selected_step=1)
                path=out/'trials'/str(i)/'result.json';path.parent.mkdir(parents=True);path.write_text(json.dumps(r))
            build(out)
            self.assertFalse((out/'LR_SENSITIVITY.csv').exists())
