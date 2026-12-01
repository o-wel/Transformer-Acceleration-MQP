import copy
import unittest
from optimization_comparison import cases,aggregate,interactions,EAGER
from comparison_report import coverage
from protocol import WORKLOADS,SEEDS

class ComparisonEvidence(unittest.TestCase):
    def cell(self,key,seed=42,status='ok',ms=10):
        return dict(case=key,seed=seed,workload=WORKLOADS[0],status=status,wall_ms=ms,logits_pass=True,tokens_equal=True,
                    config=dict(EAGER),samples=[dict(peak_allocated_bytes=1048576)]*7)
    def test_speedup_is_paired_and_requires_all_seeds(self):
        rows=[self.cell('baseline',seed,ms=20) for seed in SEEDS]+[self.cell('lora_tuned',seed,ms=10) for seed in SEEDS]
        row=next(r for r in aggregate(rows) if r['case']=='lora_tuned')
        self.assertEqual(row['speedup'],2)
        rows[-1]['status']='parity_failed'
        row=next(r for r in aggregate(rows) if r['case']=='lora_tuned')
        self.assertIsNone(row['speedup'])
        rows[-1]['status']='ok';rows[0]['tokens_equal']=False
        self.assertIsNone(next(r for r in aggregate(rows) if r['case']=='lora_tuned')['speedup'])
    def test_duplicates_do_not_establish_three_seed_evidence(self):
        rows=[self.cell('baseline',seed,ms=20) for seed in SEEDS]+[self.cell('lora_tuned') for _ in SEEDS]
        self.assertIsNone(next(r for r in aggregate(rows) if r['case']=='lora_tuned')['speedup'])
        self.assertEqual(coverage(rows,[],[])['status'],'PARTIAL')
    def test_transfer_uses_control_settings_and_joint_uses_lora_pair(self):
        def pick(label,bm,cache):
            a=dict(backend='fa1',bm=bm,bn=32,warps=4,cache_mode='off')
            return dict(lora=label,workload=WORKLOADS[0],attention=dict(best=a),cache=dict(best=dict(EAGER,cache_mode=cache)),joint=dict(best=dict(a,cache_mode=cache)))
        choices=cases([pick('off',16,'dynamic'),pick('best',32,'static_request')],WORKLOADS[0])
        self.assertEqual(choices['all_individual'][1]['bm'],16)
        self.assertEqual(choices['all_individual'][1]['cache_mode'],'dynamic')
        self.assertEqual(choices['all_conditional'][1]['bm'],32)
        self.assertEqual(choices['all_joint'][1]['cache_mode'],'static_request')
    def test_joint_gain_is_measured_and_can_reverse(self):
        rows=[self.cell('all_individual',ms=10),self.cell('all_joint',ms=20)]
        self.assertEqual(interactions(rows)[0]['individual_over_joint'],.5)
        rows[-1]['tokens_equal']=False
        self.assertIsNone(interactions(rows)[0]['individual_over_joint'])
