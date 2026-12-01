import unittest
from policy import POLICY,accepts_norms,config

class PolicyTests(unittest.TestCase):
    def test_small_rounding_error_allowed_material_error_rejected(self):
        self.assertTrue(accepts_norms('fp16',.001,.002))
        self.assertFalse(accepts_norms('fp16',.02,.002))
        self.assertFalse(accepts_norms('fp16',.001,.02))
        self.assertFalse(accepts_norms('fp16',.001,.002,finite=False))
        self.assertFalse(accepts_norms('fp16',float('nan'),.001))
        self.assertFalse(accepts_norms('fp16',.001,float('inf')))

    def test_screen_batches_and_accumulation_fit_budget(self):
        for batch in (4,8,16):
            c=config(dict(batch=batch,rank=8,scale=2,lr=.0003,targets='all',dropout=.05,weight_decay=.01))
            self.assertEqual(1200%c['batch'],0)
            self.assertEqual(c['batch']%c['microbatch'],0)
            self.assertEqual(c['length'],128)

    def test_token_and_quality_requirements_not_removed(self):
        self.assertTrue(POLICY['exact_greedy_tokens_required'])
        self.assertEqual(POLICY['task_metric_drop_max'],.01)
        self.assertEqual(POLICY['legacy_atol'],.0003)

if __name__=='__main__':unittest.main()
