# Ax optimization: spam / fp16
Status: COMPLETE

Ax 1.3.1: 90 screening attempts at 1,200 examples and 25 full-budget attempts at 9,600 examples.
Top three full-budget candidates are confirmed across seeds 42/43/44 before held-out evaluation.
Batch 32 is available at the full budget; screening batches 4/8/16 divide 1,200 exactly.
Search uses continuous dropout/decay and log learning rate. Padded sequence length stays 128.
Each proposal, result, optimizer state and source/data/policy hash is retained. Failed trials consume attempt budget.

## Numerical policy (frozen before tuning)
{"exact_greedy_tokens_required": true, "fp16_kernel_atol": 0.005, "fp16_kernel_rtol": 0.01, "fp16_model_relative_l2": 0.005, "fp16_model_scaled_max": 0.01, "fp32_kernel_atol": 0.0003, "fp32_kernel_rtol": 0.0003, "fp32_model_atol": 0.0003, "fp32_model_rtol": 0.0003, "legacy_atol": 0.0003, "legacy_rtol": 0.0003, "reference": "FP64 attention on identical quantized Q/K/V; outputs cast to original operand dtype", "scope": "Engineering acceptance limits, not universal error bounds or statistical noninferiority guarantees", "task_metric_drop_max": 0.01, "validation_nll_increase_max": 0.01, "version": "fp64-attention-reference-v1"}
FP64 attention uses the same quantized Q/K/V, with output cast to the operand dtype.
The FP16 whole-model limits are normalized norms, not elementwise allclose tolerances.
The reference covers prefill logits; exact full greedy-token equality remains required for serving eligibility.
The old eager/logit 3e-4 test is preserved separately in NUMERICAL_GATES.csv.
Kernel audit includes independent seeds, tile geometries, irregular lengths, decode offsets, scales, and negative controls.
These engineering thresholds are not universal error guarantees. No test outcome changes them.

## Task quality
For each trained checkpoint, every serving state is compared to its eager/no-cache state.
Every seed must stay within 0.01 absolute primary metric loss and 0.01 validation-NLL increase.
These are descriptive acceptance margins, not statistical noninferiority confidence bounds.
Existing held-out splits are reused. No fresh-data generalization claim is made.
ELIGIBLE_COMPARISONS.csv suppresses ratios when numerical/token or task-quality gates fail.
All-off uses a different full-tuned checkpoint: its speed ratio alone does not establish equal task quality.

## Ax-selected training configurations
off: {"batch": 8, "dropout": 0.0, "length": 512, "lr": 0.0001, "method": "full", "microbatch": 8, "rank": 32, "scale": 2.0, "targets": "all", "weight_decay": 0.1}
best: {"batch": 32, "dropout": 0.08110983735680899, "length": 128, "lr": 0.0005303384497233827, "method": "lora", "microbatch": 8, "rank": 8, "scale": 1.0, "targets": "all", "weight_decay": 0.09278630930335736}
poor: {"batch": 4, "dropout": 0.07522406036482412, "length": 128, "lr": 0.0005147804353946623, "method": "lora", "microbatch": 4, "rank": 8, "scale": 1.0, "targets": "all", "weight_decay": 0.1}

## Coverage
{"actual": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "ax_full_attempts": 25, "ax_screen_attempts": 90, "confirmation_status": {"ok": 2217, "parity_failed": 15}, "expected": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "numerical_audit_passed": true, "quality_gate_passing_states": 31, "repetitions_ok": true, "status": "COMPLETE"}

## Quality acceptance by state
{"attention": "off", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.81161880493053e-05, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.81161880493053e-05, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.81161880493053e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.81161880493053e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.81161880493053e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.81161880493053e-05, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": -1.1454820632937623e-05, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": -1.1454820632937623e-05, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": -1.1454820632937623e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": -7.18510150909471e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": -7.18510150909471e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": -7.18510150909471e-05, "paired_seeds": 3, "passed": true}
{"attention": "joint_best", "cache": "joint_best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": -1.1454820632937623e-05, "paired_seeds": 3, "passed": true}
{"attention": "joint_poor", "cache": "joint_poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": -1.1454820632937623e-05, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0002383229136466991, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0002383229136466991, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0002383229136466991, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.00015115171670913863, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.00015115171670913863, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.00015115171670913863, "paired_seeds": 3, "passed": true}
{"attention": "joint_best", "cache": "joint_best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 5.7796239852914155e-05, "paired_seeds": 3, "passed": true}
{"attention": "joint_poor", "cache": "joint_poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.00015115171670913863, "paired_seeds": 3, "passed": true}

## Detailed coverage and descriptive measurements
# Optimization matrix: spam / fp16
Status: COMPLETE

Design: 27 off/best/poor combinations plus four jointly selected attention/cache cases.
Best and poor are observed finite-grid choices. Training configurations were fixed from prior validation.
Poor LoRA was selected by worst seed-42 full-budget validation loss, then retrained on three seeds.
Off LoRA means the selected full-fine-tuning control; this is not an unadapted pretrained model.
Attention/cache best and poor are calibrated independently per checkpoint and workload; joint cases use paired settings.
Calibration uses a distinct prompt stream and three timings; confirmation uses seven timings and three training seeds.
Numerical eligibility uses the FP64-attention reference and exact eager/no-cache tokens; legacy logits are diagnostic.
Failures remain diagnostic. Complete artifact coverage does not mean every optimization passed correctness.
Task quality uses natural held-out examples with canonical serving choices (batch 1, prompt 128, output 32).
SMS is a one-step label task; its cache benefit is assessed only by synthetic serving workloads.
Timing SD within an allocation and variation across model seeds are not independent hardware replications.
Original data splits are reused; full/LoRA inherited tuning search budgets are unequal.

Coverage: {"actual": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "confirmation_status": {"ok": 2217, "parity_failed": 15}, "expected": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "repetitions_ok": true, "status": "COMPLETE"}

## Task quality by state (mean across available seeds)

LoRA / Attention / Cache | seeds | metrics
best / best / best | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048635
best / best / off | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048635
best / best / poor | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048635
best / joint_best / joint_best | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048635
best / joint_poor / joint_poor | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048635
best / off / best | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048607
best / off / off | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048607
best / off / poor | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048607
best / poor / best | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048651
best / poor / off | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048651
best / poor / poor | 3/3 | accuracy=0.9853, balanced_accuracy=0.94989, spam_precision=0.97333, spam_recall=0.90323, spam_f1=0.93662, label_nll=0.048651
off / best / best | 3/3 | accuracy=0.99135, balanced_accuracy=0.97344, spam_precision=0.9779, spam_recall=0.94982, spam_f1=0.96365, label_nll=0.043204
off / best / off | 3/3 | accuracy=0.99135, balanced_accuracy=0.97344, spam_precision=0.9779, spam_recall=0.94982, spam_f1=0.96365, label_nll=0.043204
off / best / poor | 3/3 | accuracy=0.99135, balanced_accuracy=0.97344, spam_precision=0.9779, spam_recall=0.94982, spam_f1=0.96365, label_nll=0.043204
off / off / best | 3/3 | accuracy=0.99135, balanced_accuracy=0.97344, spam_precision=0.9779, spam_recall=0.94982, spam_f1=0.96365, label_nll=0.043266
off / off / off | 3/3 | accuracy=0.99135, balanced_accuracy=0.97344, spam_precision=0.9779, spam_recall=0.94982, spam_f1=0.96365, label_nll=0.043266
off / off / poor | 3/3 | accuracy=0.99135, balanced_accuracy=0.97344, spam_precision=0.9779, spam_recall=0.94982, spam_f1=0.96365, label_nll=0.043266
off / poor / best | 3/3 | accuracy=0.99135, balanced_accuracy=0.97344, spam_precision=0.9779, spam_recall=0.94982, spam_f1=0.96365, label_nll=0.043204
off / poor / off | 3/3 | accuracy=0.99135, balanced_accuracy=0.97344, spam_precision=0.9779, spam_recall=0.94982, spam_f1=0.96365, label_nll=0.043204
off / poor / poor | 3/3 | accuracy=0.99135, balanced_accuracy=0.97344, spam_precision=0.9779, spam_recall=0.94982, spam_f1=0.96365, label_nll=0.043204
poor / best / best | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045011
poor / best / off | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045011
poor / best / poor | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045011
poor / joint_best / joint_best | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045058
poor / joint_poor / joint_poor | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045073
poor / off / best | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045086
poor / off / off | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045086
poor / off / poor | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045086
poor / poor / best | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045073
poor / poor / off | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045073
poor / poor / poor | 3/3 | accuracy=0.99135, balanced_accuracy=0.98117, spam_precision=0.9612, spam_recall=0.96774, spam_f1=0.96434, label_nll=0.045073

## Confirmation by workload

Latency and peak memory are medians across seed medians. Speed ratio uses the all-off control.
Each row reports passing seeds; partial passing coverage cannot support a blanket speed claim.

Batch 1, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 402.824 | 806.036 | 0.646
best / best / off | 3/3 | 422.040 | 763.155 | 0.615
best / best / poor | 3/3 | 395.920 | 767.004 | 0.657
best / joint_best / joint_best | 3/3 | 395.277 | 767.004 | 0.658
best / joint_poor / joint_poor | 3/3 | 405.001 | 765.000 | 0.643
best / off / best | 3/3 | 418.839 | 806.036 | 0.621
best / off / off | 3/3 | 439.126 | 763.155 | 0.588
best / off / poor | 3/3 | 419.611 | 767.004 | 0.621
best / poor / best | 3/3 | 403.506 | 806.036 | 0.645
best / poor / off | 3/3 | 423.275 | 763.155 | 0.615
best / poor / poor | 3/3 | 395.259 | 767.004 | 0.660
off / best / best | 3/3 | 237.580 | 800.036 | 1.095
off / best / off | 3/3 | 237.465 | 757.780 | 1.093
off / best / poor | 3/3 | 226.026 | 761.629 | 1.151
off / off / best | 3/3 | 255.570 | 800.036 | 1.018
off / off / off | 3/3 | 260.234 | 757.780 | 1.000
off / off / poor | 3/3 | 256.487 | 761.629 | 1.015
off / poor / best | 3/3 | 237.778 | 800.036 | 1.094
off / poor / off | 3/3 | 237.801 | 757.780 | 1.094
off / poor / poor | 3/3 | 226.365 | 761.629 | 1.149
poor / best / best | 3/3 | 406.171 | 765.000 | 0.638
poor / best / off | 3/3 | 428.593 | 763.155 | 0.611
poor / best / poor | 3/3 | 397.929 | 767.004 | 0.652
poor / joint_best / joint_best | 3/3 | 395.828 | 767.004 | 0.655
poor / joint_poor / joint_poor | 3/3 | 405.411 | 765.000 | 0.636
poor / off / best | 3/3 | 418.834 | 765.000 | 0.616
poor / off / off | 3/3 | 443.852 | 763.155 | 0.585
poor / off / poor | 3/3 | 425.132 | 767.004 | 0.612
poor / poor / best | 3/3 | 408.104 | 765.000 | 0.636
poor / poor / off | 3/3 | 424.475 | 763.155 | 0.611
poor / poor / poor | 3/3 | 395.842 | 767.004 | 0.653

Batch 1, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 805.452 | 766.126 | 0.643
best / best / off | 3/3 | 840.131 | 763.438 | 0.617
best / best / poor | 3/3 | 787.550 | 769.255 | 0.660
best / joint_best / joint_best | 3/3 | 784.697 | 769.255 | 0.660
best / joint_poor / joint_poor | 3/3 | 805.690 | 766.126 | 0.646
best / off / best | 3/3 | 830.184 | 766.126 | 0.624
best / off / off | 3/3 | 880.599 | 763.438 | 0.587
best / off / poor | 3/3 | 835.940 | 769.255 | 0.620
best / poor / best | 3/3 | 804.643 | 766.126 | 0.645
best / poor / off | 3/3 | 839.989 | 763.438 | 0.616
best / poor / poor | 3/3 | 784.157 | 769.255 | 0.661
off / best / best | 3/3 | 472.260 | 760.751 | 1.097
off / best / off | 3/3 | 472.740 | 758.062 | 1.095
off / best / poor | 3/3 | 451.354 | 763.880 | 1.148
off / off / best | 3/3 | 510.514 | 760.751 | 1.015
off / off / off | 3/3 | 518.257 | 758.062 | 1.000
off / off / poor | 3/3 | 512.944 | 763.880 | 1.010
off / poor / best | 3/3 | 472.369 | 760.751 | 1.097
off / poor / off | 3/3 | 472.940 | 758.062 | 1.096
off / poor / poor | 3/3 | 452.759 | 763.880 | 1.145
poor / best / best | 3/3 | 808.171 | 806.036 | 0.638
poor / best / off | 3/3 | 846.654 | 763.438 | 0.607
poor / best / poor | 3/3 | 785.803 | 769.255 | 0.653
poor / joint_best / joint_best | 3/3 | 785.246 | 769.255 | 0.651
poor / joint_poor / joint_poor | 3/3 | 807.622 | 766.126 | 0.636
poor / off / best | 3/3 | 833.375 | 806.036 | 0.614
poor / off / off | 3/3 | 880.921 | 763.438 | 0.582
poor / off / poor | 3/3 | 838.156 | 769.255 | 0.612
poor / poor / best | 3/3 | 804.873 | 806.036 | 0.635
poor / poor / off | 3/3 | 848.057 | 763.438 | 0.608
poor / poor / poor | 3/3 | 786.659 | 769.255 | 0.648

Batch 1, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 406.272 | 806.881 | 0.623
best / best / off | 3/3 | 418.816 | 764.002 | 0.602
best / best / poor | 3/3 | 398.554 | 773.897 | 0.638
best / joint_best / joint_best | 3/3 | 396.805 | 773.897 | 0.637
best / joint_poor / joint_poor | 3/3 | 407.245 | 769.221 | 0.619
best / off / best | 3/3 | 421.487 | 806.881 | 0.602
best / off / off | 3/3 | 438.120 | 764.002 | 0.576
best / off / poor | 3/3 | 422.705 | 773.897 | 0.596
best / poor / best | 3/3 | 405.579 | 806.881 | 0.623
best / poor / off | 3/3 | 417.370 | 764.002 | 0.605
best / poor / poor | 3/3 | 395.747 | 773.897 | 0.634
off / best / best | 3/3 | 241.508 | 763.846 | 1.050
off / best / off | 3/3 | 232.223 | 758.627 | 1.090
off / best / poor | 3/3 | 229.531 | 768.522 | 1.104
off / off / best | 3/3 | 258.677 | 763.846 | 0.981
off / off / off | 3/3 | 253.660 | 758.627 | 1.000
off / off / poor | 3/3 | 259.996 | 768.522 | 0.976
off / poor / best | 3/3 | 241.512 | 763.846 | 1.050
off / poor / off | 3/3 | 231.640 | 758.627 | 1.094
off / poor / poor | 3/3 | 229.403 | 768.522 | 1.106
poor / best / best | 3/3 | 406.605 | 806.881 | 0.617
poor / best / off | 3/3 | 420.570 | 764.002 | 0.598
poor / best / poor | 3/3 | 398.249 | 773.897 | 0.633
poor / joint_best / joint_best | 2/3 | 396.571 | 773.897 | -
poor / joint_poor / joint_poor | 3/3 | 408.447 | 769.221 | 0.617
poor / off / best | 3/3 | 419.684 | 806.881 | 0.600
poor / off / off | 3/3 | 438.291 | 764.002 | 0.574
poor / off / poor | 3/3 | 424.057 | 773.897 | 0.594
poor / poor / best | 3/3 | 406.069 | 806.881 | 0.621
poor / poor / off | 3/3 | 418.346 | 764.002 | 0.600
poor / poor / poor | 3/3 | 398.348 | 773.897 | 0.634

Batch 1, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 808.585 | 806.881 | 0.623
best / best / off | 3/3 | 835.506 | 764.283 | 0.599
best / best / poor | 3/3 | 814.906 | 770.346 | 0.617
best / joint_best / joint_best | 3/3 | 786.330 | 776.007 | 0.637
best / joint_poor / joint_poor | 3/3 | 813.771 | 770.346 | 0.616
best / off / best | 3/3 | 836.422 | 806.881 | 0.598
best / off / off | 3/3 | 870.434 | 764.283 | 0.575
best / off / poor | 3/3 | 839.948 | 770.346 | 0.598
best / poor / best | 3/3 | 808.573 | 806.881 | 0.622
best / poor / off | 3/3 | 834.485 | 764.283 | 0.601
best / poor / poor | 3/3 | 811.120 | 770.346 | 0.617
off / best / best | 3/3 | 475.448 | 800.881 | 1.055
off / best / off | 3/3 | 462.616 | 758.908 | 1.085
off / best / poor | 3/3 | 452.237 | 770.632 | 1.106
off / off / best | 3/3 | 509.016 | 800.881 | 0.985
off / off / off | 3/3 | 501.241 | 758.908 | 1.000
off / off / poor | 3/3 | 515.309 | 770.632 | 0.973
off / poor / best | 3/3 | 474.225 | 800.881 | 1.057
off / poor / off | 3/3 | 460.184 | 758.908 | 1.089
off / poor / poor | 3/3 | 451.540 | 770.632 | 1.111
poor / best / best | 3/3 | 807.606 | 806.881 | 0.622
poor / best / off | 3/3 | 837.458 | 764.283 | 0.602
poor / best / poor | 3/3 | 821.770 | 770.346 | 0.618
poor / joint_best / joint_best | 3/3 | 785.810 | 776.007 | 0.641
poor / joint_poor / joint_poor | 3/3 | 816.620 | 770.346 | 0.620
poor / off / best | 3/3 | 832.431 | 806.881 | 0.605
poor / off / off | 3/3 | 872.211 | 764.283 | 0.579
poor / off / poor | 3/3 | 839.145 | 770.346 | 0.600
poor / poor / best | 3/3 | 815.161 | 806.881 | 0.623
poor / poor / off | 3/3 | 836.856 | 764.283 | 0.602
poor / poor / poor | 3/3 | 813.877 | 770.346 | 0.619

Batch 1, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 404.853 | 813.265 | 0.647
best / best / off | 3/3 | 424.916 | 768.366 | 0.615
best / best / poor | 3/3 | 399.232 | 807.656 | 0.658
best / joint_best / joint_best | 3/3 | 401.747 | 807.656 | 0.651
best / joint_poor / joint_poor | 3/3 | 406.817 | 787.355 | 0.643
best / off / best | 3/3 | 420.939 | 813.265 | 0.627
best / off / off | 3/3 | 447.406 | 768.366 | 0.588
best / off / poor | 3/3 | 425.774 | 808.406 | 0.615
best / poor / best | 3/3 | 407.015 | 813.265 | 0.648
best / poor / off | 3/3 | 426.694 | 768.366 | 0.615
best / poor / poor | 3/3 | 399.286 | 807.656 | 0.658
off / best / best | 3/3 | 239.891 | 803.640 | 1.091
off / best / off | 3/3 | 249.411 | 762.991 | 1.049
off / best / poor | 3/3 | 231.568 | 802.281 | 1.126
off / off / best | 3/3 | 257.485 | 803.640 | 1.016
off / off / off | 3/3 | 261.658 | 762.991 | 1.000
off / off / poor | 3/3 | 261.960 | 803.031 | 1.003
off / poor / best | 3/3 | 239.799 | 803.640 | 1.091
off / poor / off | 3/3 | 327.434 | 762.991 | 0.800
off / poor / poor | 3/3 | 231.560 | 802.281 | 1.125
poor / best / best | 3/3 | 408.876 | 813.265 | 0.646
poor / best / off | 3/3 | 429.618 | 768.366 | 0.614
poor / best / poor | 3/3 | 399.876 | 807.656 | 0.656
poor / joint_best / joint_best | 3/3 | 404.614 | 807.656 | 0.656
poor / joint_poor / joint_poor | 3/3 | 408.962 | 787.355 | 0.643
poor / off / best | 3/3 | 421.327 | 813.265 | 0.628
poor / off / off | 3/3 | 449.277 | 768.366 | 0.588
poor / off / poor | 3/3 | 428.884 | 808.406 | 0.616
poor / poor / best | 3/3 | 411.301 | 813.265 | 0.644
poor / poor / off | 3/3 | 433.750 | 768.366 | 0.612
poor / poor / poor | 3/3 | 401.709 | 807.656 | 0.656

Batch 1, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 805.705 | 813.265 | 0.644
best / best / off | 3/3 | 847.371 | 768.366 | 0.616
best / best / poor | 3/3 | 788.073 | 807.656 | 0.660
best / joint_best / joint_best | 3/3 | 789.353 | 807.656 | 0.661
best / joint_poor / joint_poor | 3/3 | 809.198 | 788.480 | 0.650
best / off / best | 3/3 | 835.961 | 813.265 | 0.629
best / off / off | 3/3 | 888.248 | 768.366 | 0.581
best / off / poor | 3/3 | 841.059 | 808.406 | 0.622
best / poor / best | 3/3 | 807.610 | 813.265 | 0.644
best / poor / off | 3/3 | 849.276 | 768.366 | 0.615
best / poor / poor | 3/3 | 788.625 | 807.656 | 0.655
off / best / best | 3/3 | 475.800 | 803.640 | 1.093
off / best / off | 3/3 | 507.237 | 762.991 | 1.025
off / best / poor | 3/3 | 455.285 | 802.281 | 1.142
off / off / best | 3/3 | 510.887 | 803.640 | 1.023
off / off / off | 3/3 | 519.958 | 762.991 | 1.000
off / off / poor | 3/3 | 514.923 | 803.031 | 1.010
off / poor / best | 3/3 | 475.787 | 803.640 | 1.093
off / poor / off | 3/3 | 674.226 | 762.991 | 0.772
off / poor / poor | 3/3 | 456.317 | 802.281 | 1.139
poor / best / best | 3/3 | 807.316 | 813.265 | 0.648
poor / best / off | 3/3 | 860.488 | 768.366 | 0.613
poor / best / poor | 3/3 | 795.309 | 807.656 | 0.660
poor / joint_best / joint_best | 3/3 | 788.868 | 807.656 | 0.660
poor / joint_poor / joint_poor | 3/3 | 819.090 | 788.480 | 0.643
poor / off / best | 3/3 | 841.646 | 813.265 | 0.626
poor / off / off | 3/3 | 890.880 | 768.366 | 0.586
poor / off / poor | 3/3 | 849.949 | 808.406 | 0.620
poor / poor / best | 3/3 | 807.973 | 813.265 | 0.647
poor / poor / off | 3/3 | 864.930 | 768.366 | 0.611
poor / poor / poor | 3/3 | 789.467 | 807.656 | 0.659

Batch 1, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 405.968 | 811.620 | 1.147
best / best / off | 3/3 | 523.816 | 770.775 | 0.891
best / best / poor | 3/3 | 405.313 | 813.649 | 1.147
best / joint_best / joint_best | 3/3 | 396.367 | 852.323 | 1.173
best / joint_poor / joint_poor | 3/3 | 404.644 | 811.620 | 1.149
best / off / best | 3/3 | 423.537 | 821.261 | 1.101
best / off / off | 3/3 | 540.978 | 770.775 | 0.864
best / off / poor | 3/3 | 426.191 | 823.739 | 1.098
best / poor / best | 3/3 | 404.307 | 811.620 | 1.156
best / poor / off | 3/3 | 756.558 | 770.775 | 0.618
best / poor / poor | 3/3 | 404.770 | 813.649 | 1.151
off / best / best | 3/3 | 239.664 | 812.149 | 1.950
off / best / off | 3/3 | 447.132 | 766.060 | 1.045
off / best / poor | 3/3 | 228.301 | 847.509 | 2.047
off / off / best | 3/3 | 256.842 | 815.989 | 1.819
off / off / off | 3/3 | 467.300 | 766.060 | 1.000
off / off / poor | 3/3 | 258.972 | 846.633 | 1.804
off / poor / best | 2/3 | 239.856 | 812.149 | -
off / poor / off | 2/3 | 679.740 | 766.060 | -
off / poor / poor | 2/3 | 227.630 | 847.509 | -
poor / best / best | 3/3 | 408.238 | 813.649 | 1.139
poor / best / off | 3/3 | 523.903 | 770.775 | 0.892
poor / best / poor | 3/3 | 398.436 | 852.323 | 1.167
poor / joint_best / joint_best | 3/3 | 392.948 | 852.323 | 1.183
poor / joint_poor / joint_poor | 3/3 | 404.012 | 811.620 | 1.157
poor / off / best | 3/3 | 424.702 | 823.739 | 1.095
poor / off / off | 3/3 | 540.913 | 770.775 | 0.864
poor / off / poor | 3/3 | 422.034 | 852.329 | 1.102
poor / poor / best | 3/3 | 403.855 | 813.649 | 1.151
poor / poor / off | 3/3 | 756.188 | 770.775 | 0.618
poor / poor / poor | 3/3 | 393.469 | 852.323 | 1.181

Batch 1, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 804.870 | 812.042 | 1.173
best / best / off | 3/3 | 1063.835 | 771.057 | 0.896
best / best / poor | 3/3 | 786.243 | 852.323 | 1.204
best / joint_best / joint_best | 3/3 | 784.164 | 852.323 | 1.218
best / joint_poor / joint_poor | 3/3 | 807.951 | 812.042 | 1.179
best / off / best | 3/3 | 839.437 | 821.667 | 1.126
best / off / off | 3/3 | 1097.996 | 771.057 | 0.867
best / off / poor | 3/3 | 840.675 | 852.329 | 1.132
best / poor / best | 3/3 | 805.834 | 812.042 | 1.188
best / poor / off | 3/3 | 1546.007 | 771.057 | 0.617
best / poor / poor | 3/3 | 784.325 | 852.323 | 1.204
off / best / best | 3/3 | 474.546 | 812.149 | 2.010
off / best / off | 3/3 | 910.255 | 766.247 | 1.048
off / best / poor | 3/3 | 451.303 | 847.509 | 2.112
off / off / best | 3/3 | 511.761 | 815.989 | 1.863
off / off / off | 3/3 | 953.358 | 766.247 | 1.000
off / off / poor | 3/3 | 509.730 | 846.633 | 1.875
off / poor / best | 3/3 | 474.527 | 812.149 | 2.018
off / poor / off | 3/3 | 1391.939 | 766.247 | 0.685
off / poor / poor | 3/3 | 450.085 | 847.509 | 2.118
poor / best / best | 3/3 | 787.342 | 852.323 | 1.216
poor / best / off | 3/3 | 1063.260 | 771.057 | 0.897
poor / best / poor | 3/3 | 803.617 | 812.042 | 1.191
poor / joint_best / joint_best | 3/3 | 786.870 | 852.323 | 1.217
poor / joint_poor / joint_poor | 3/3 | 802.875 | 812.042 | 1.189
poor / off / best | 3/3 | 834.469 | 852.329 | 1.132
poor / off / off | 3/3 | 1098.203 | 771.057 | 0.867
poor / off / poor | 3/3 | 837.242 | 821.667 | 1.144
poor / poor / best | 3/3 | 778.179 | 852.323 | 1.214
poor / poor / off | 3/3 | 1546.127 | 771.057 | 0.617
poor / poor / poor | 3/3 | 802.887 | 812.042 | 1.188

Batch 4, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 432.387 | 909.217 | 0.613
best / best / off | 3/3 | 421.127 | 765.420 | 0.629
best / best / poor | 3/3 | 423.197 | 781.364 | 0.624
best / joint_best / joint_best | 3/3 | 423.940 | 781.364 | 0.624
best / joint_poor / joint_poor | 3/3 | 431.705 | 909.217 | 0.612
best / off / best | 3/3 | 448.309 | 909.217 | 0.589
best / off / off | 3/3 | 448.250 | 765.420 | 0.589
best / off / poor | 3/3 | 451.492 | 781.364 | 0.585
best / poor / best | 3/3 | 432.637 | 909.217 | 0.612
best / poor / off | 3/3 | 421.635 | 765.420 | 0.626
best / poor / poor | 3/3 | 423.627 | 781.364 | 0.623
off / best / best | 3/3 | 255.174 | 902.842 | 1.044
off / best / off | 3/3 | 237.203 | 760.045 | 1.118
off / best / poor | 3/3 | 248.870 | 775.989 | 1.078
off / off / best | 3/3 | 272.710 | 902.842 | 0.970
off / off / off | 3/3 | 265.005 | 760.045 | 1.000
off / off / poor | 3/3 | 277.310 | 775.989 | 0.952
off / poor / best | 3/3 | 255.112 | 902.842 | 1.044
off / poor / off | 3/3 | 237.452 | 760.045 | 1.124
off / poor / poor | 3/3 | 246.576 | 775.989 | 1.078
poor / best / best | 3/3 | 433.339 | 773.077 | 0.612
poor / best / off | 3/3 | 422.634 | 765.420 | 0.627
poor / best / poor | 3/3 | 424.746 | 781.364 | 0.623
poor / joint_best / joint_best | 3/3 | 424.569 | 781.364 | 0.622
poor / joint_poor / joint_poor | 3/3 | 432.478 | 909.217 | 0.611
poor / off / best | 3/3 | 450.534 | 773.077 | 0.587
poor / off / off | 3/3 | 448.242 | 765.420 | 0.589
poor / off / poor | 3/3 | 452.383 | 781.364 | 0.584
poor / poor / best | 3/3 | 433.219 | 773.077 | 0.612
poor / poor / off | 3/3 | 422.425 | 765.420 | 0.625
poor / poor / poor | 3/3 | 424.792 | 781.364 | 0.623

Batch 4, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 866.234 | 909.218 | 0.622
best / best / off | 2/3 | 841.865 | 767.790 | -
best / best / poor | 3/3 | 844.324 | 790.366 | 0.634
best / joint_best / joint_best | 3/3 | 843.798 | 790.366 | 0.634
best / joint_poor / joint_poor | 2/3 | 863.824 | 777.578 | -
best / off / best | 3/3 | 890.991 | 909.218 | 0.603
best / off / off | 3/3 | 902.503 | 767.790 | 0.597
best / off / poor | 3/3 | 907.331 | 790.366 | 0.594
best / poor / best | 3/3 | 864.516 | 909.218 | 0.622
best / poor / off | 2/3 | 850.550 | 767.790 | -
best / poor / poor | 3/3 | 847.373 | 790.366 | 0.634
off / best / best | 3/3 | 504.581 | 902.843 | 1.068
off / best / off | 3/3 | 478.412 | 762.415 | 1.128
off / best / poor | 3/3 | 489.656 | 784.991 | 1.104
off / off / best | 3/3 | 543.659 | 902.843 | 0.989
off / off / off | 3/3 | 538.992 | 762.415 | 1.000
off / off / poor | 3/3 | 550.259 | 784.991 | 0.978
off / poor / best | 3/3 | 505.638 | 902.843 | 1.066
off / poor / off | 3/3 | 477.990 | 762.415 | 1.128
off / poor / poor | 3/3 | 490.448 | 784.991 | 1.102
poor / best / best | 3/3 | 865.355 | 777.578 | 0.623
poor / best / off | 3/3 | 845.331 | 767.790 | 0.639
poor / best / poor | 3/3 | 847.534 | 790.366 | 0.637
poor / joint_best / joint_best | 3/3 | 851.557 | 790.366 | 0.638
poor / joint_poor / joint_poor | 3/3 | 866.198 | 777.578 | 0.625
poor / off / best | 3/3 | 892.825 | 777.578 | 0.600
poor / off / off | 3/3 | 898.413 | 767.790 | 0.600
poor / off / poor | 3/3 | 903.361 | 790.366 | 0.597
poor / poor / best | 3/3 | 864.074 | 777.578 | 0.623
poor / poor / off | 3/3 | 842.099 | 767.790 | 0.638
poor / poor / poor | 3/3 | 848.109 | 790.366 | 0.637

Batch 4, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 2/3 | 433.362 | 911.505 | -
best / best / off | 2/3 | 430.422 | 768.235 | -
best / best / poor | 2/3 | 428.303 | 808.935 | -
best / joint_best / joint_best | 3/3 | 427.535 | 808.935 | 0.645
best / joint_poor / joint_poor | 3/3 | 434.781 | 789.864 | 0.629
best / off / best | 3/3 | 453.106 | 911.505 | 0.607
best / off / off | 3/3 | 462.242 | 768.235 | 0.597
best / off / poor | 3/3 | 454.173 | 808.935 | 0.604
best / poor / best | 3/3 | 433.699 | 911.505 | 0.635
best / poor / off | 3/3 | 431.276 | 768.235 | 0.641
best / poor / poor | 3/3 | 426.772 | 808.935 | 0.646
off / best / best | 3/3 | 256.740 | 906.380 | 1.074
off / best / off | 3/3 | 245.091 | 762.860 | 1.125
off / best / poor | 3/3 | 250.257 | 803.560 | 1.108
off / off / best | 3/3 | 272.882 | 906.380 | 1.011
off / off / off | 3/3 | 275.839 | 762.860 | 1.000
off / off / poor | 3/3 | 279.780 | 803.560 | 0.986
off / poor / best | 3/3 | 257.573 | 906.380 | 1.071
off / poor / off | 3/3 | 245.224 | 762.860 | 1.125
off / poor / poor | 3/3 | 250.048 | 803.560 | 1.103
poor / best / best | 3/3 | 434.952 | 911.505 | 0.637
poor / best / off | 3/3 | 431.988 | 768.235 | 0.641
poor / best / poor | 3/3 | 430.240 | 808.935 | 0.645
poor / joint_best / joint_best | 3/3 | 428.560 | 808.935 | 0.647
poor / joint_poor / joint_poor | 3/3 | 437.798 | 789.864 | 0.635
poor / off / best | 3/3 | 450.370 | 911.505 | 0.613
poor / off / off | 3/3 | 463.957 | 768.235 | 0.602
poor / off / poor | 3/3 | 454.657 | 808.935 | 0.608
poor / poor / best | 3/3 | 436.371 | 911.505 | 0.637
poor / poor / off | 3/3 | 433.538 | 768.235 | 0.641
poor / poor / poor | 3/3 | 430.318 | 808.935 | 0.645

Batch 4, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 856.719 | 805.221 | 0.642
best / best / off | 3/3 | 857.503 | 768.807 | 0.643
best / best / poor | 3/3 | 844.552 | 831.939 | 0.653
best / joint_best / joint_best | 3/3 | 844.949 | 831.939 | 0.651
best / joint_poor / joint_poor | 3/3 | 861.328 | 911.506 | 0.639
best / off / best | 3/3 | 891.518 | 805.221 | 0.618
best / off / off | 3/3 | 914.878 | 768.807 | 0.601
best / off / poor | 3/3 | 898.529 | 831.939 | 0.612
best / poor / best | 3/3 | 858.145 | 805.221 | 0.642
best / poor / off | 3/3 | 856.728 | 768.807 | 0.644
best / poor / poor | 3/3 | 845.284 | 831.939 | 0.653
off / best / best | 3/3 | 511.379 | 800.732 | 1.093
off / best / off | 3/3 | 489.390 | 763.432 | 1.133
off / best / poor | 3/3 | 492.339 | 824.546 | 1.126
off / off / best | 3/3 | 543.148 | 800.732 | 1.017
off / off / off | 3/3 | 552.278 | 763.432 | 1.000
off / off / poor | 3/3 | 551.152 | 824.546 | 1.002
off / poor / best | 3/3 | 506.069 | 800.732 | 1.093
off / poor / off | 3/3 | 490.292 | 763.432 | 1.128
off / poor / poor | 3/3 | 492.820 | 824.546 | 1.125
poor / best / best | 3/3 | 859.810 | 805.221 | 0.644
poor / best / off | 3/3 | 858.748 | 768.807 | 0.644
poor / best / poor | 3/3 | 850.856 | 831.939 | 0.655
poor / joint_best / joint_best | 3/3 | 846.706 | 831.939 | 0.655
poor / joint_poor / joint_poor | 3/3 | 859.204 | 911.506 | 0.644
poor / off / best | 3/3 | 890.333 | 805.221 | 0.620
poor / off / off | 3/3 | 915.832 | 768.807 | 0.604
poor / off / poor | 3/3 | 898.933 | 831.939 | 0.617
poor / poor / best | 3/3 | 863.619 | 805.221 | 0.645
poor / poor / off | 3/3 | 857.753 | 768.807 | 0.644
poor / poor / poor | 3/3 | 843.905 | 831.939 | 0.654

Batch 4, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 435.329 | 934.767 | 1.877
best / best / off | 3/3 | 733.741 | 797.708 | 1.108
best / best / poor | 3/3 | 427.192 | 944.958 | 1.890
best / joint_best / joint_best | 3/3 | 426.524 | 944.958 | 1.893
best / joint_poor / joint_poor | 3/3 | 435.128 | 867.923 | 1.855
best / off / best | 3/3 | 450.176 | 961.767 | 1.795
best / off / off | 3/3 | 956.045 | 809.606 | 0.852
best / off / poor | 3/3 | 453.112 | 944.958 | 1.788
best / poor / best | 3/3 | 435.599 | 934.767 | 1.861
best / poor / off | 3/3 | 812.810 | 797.708 | 1.003
best / poor / poor | 3/3 | 427.020 | 944.958 | 1.894
off / best / best | 3/3 | 257.951 | 928.767 | 3.149
off / best / off | 3/3 | 594.652 | 791.697 | 1.370
off / best / poor | 3/3 | 247.441 | 938.964 | 3.263
off / off / best | 3/3 | 272.437 | 955.392 | 2.966
off / off / off | 3/3 | 814.801 | 801.967 | 1.000
off / off / poor | 3/3 | 277.176 | 938.964 | 2.924
off / poor / best | 3/3 | 257.826 | 928.767 | 3.131
off / poor / off | 3/3 | 672.596 | 791.697 | 1.207
off / poor / poor | 3/3 | 250.039 | 938.964 | 3.260
poor / best / best | 3/3 | 434.945 | 934.767 | 1.858
poor / best / off | 3/3 | 733.804 | 797.708 | 1.106
poor / best / poor | 3/3 | 427.891 | 944.958 | 1.893
poor / joint_best / joint_best | 3/3 | 426.143 | 944.958 | 1.894
poor / joint_poor / joint_poor | 3/3 | 435.272 | 934.767 | 1.858
poor / off / best | 3/3 | 451.667 | 961.767 | 1.793
poor / off / off | 3/3 | 955.967 | 809.606 | 0.852
poor / off / poor | 3/3 | 453.625 | 944.958 | 1.787
poor / poor / best | 3/3 | 435.292 | 934.767 | 1.859
poor / poor / off | 3/3 | 812.952 | 797.708 | 1.003
poor / poor / poor | 3/3 | 427.347 | 944.958 | 1.889

Batch 4, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 866.158 | 871.627 | 1.936
best / best / off | 3/3 | 1510.908 | 802.613 | 1.118
best / best / poor | 3/3 | 864.528 | 934.768 | 1.955
best / joint_best / joint_best | 3/3 | 845.287 | 944.959 | 1.980
best / joint_poor / joint_poor | 3/3 | 867.030 | 934.768 | 1.938
best / off / best | 3/3 | 893.291 | 899.520 | 1.873
best / off / off | 3/3 | 1976.244 | 819.717 | 0.854
best / off / poor | 3/3 | 893.676 | 961.768 | 1.873
best / poor / best | 3/3 | 865.310 | 871.627 | 1.938
best / poor / off | 3/3 | 1679.472 | 802.613 | 1.005
best / poor / poor | 3/3 | 863.922 | 934.768 | 1.938
off / best / best | 3/3 | 510.836 | 928.768 | 3.276
off / best / off | 3/3 | 1222.303 | 796.976 | 1.383
off / best / poor | 3/3 | 488.430 | 938.965 | 3.433
off / off / best | 3/3 | 542.832 | 955.393 | 3.103
off / off / off | 3/3 | 1690.364 | 813.670 | 1.000
off / off / poor | 3/3 | 548.255 | 938.965 | 3.083
off / poor / best | 3/3 | 509.252 | 928.768 | 3.306
off / poor / off | 3/3 | 1390.701 | 796.976 | 1.215
off / poor / poor | 3/3 | 490.472 | 938.965 | 3.412
poor / best / best | 3/3 | 864.755 | 934.768 | 1.936
poor / best / off | 3/3 | 1511.866 | 802.613 | 1.118
poor / best / poor | 3/3 | 843.717 | 944.959 | 1.984
poor / joint_best / joint_best | 3/3 | 846.285 | 944.959 | 1.977
poor / joint_poor / joint_poor | 3/3 | 865.070 | 871.627 | 1.934
poor / off / best | 3/3 | 896.817 | 961.768 | 1.866
poor / off / off | 3/3 | 1977.790 | 819.717 | 0.853
poor / off / poor | 3/3 | 898.338 | 944.959 | 1.867
poor / poor / best | 3/3 | 864.682 | 934.768 | 1.937
poor / poor / off | 3/3 | 1679.742 | 802.613 | 1.004
poor / poor / poor | 3/3 | 845.102 | 944.959 | 1.980

Batch 4, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 445.659 | 1013.543 | 3.739
best / best / off | 3/3 | 1308.552 | 872.783 | 1.286
best / best / poor | 3/3 | 436.475 | 1082.487 | 3.811
best / joint_best / joint_best | 3/3 | 438.151 | 1082.487 | 3.803
best / joint_poor / joint_poor | 3/3 | 452.209 | 1013.543 | 3.684
best / off / best | 3/3 | 470.171 | 1184.543 | 3.542
best / off / off | 3/3 | 1920.111 | 988.594 | 0.874
best / off / poor | 3/3 | 475.216 | 1145.668 | 3.501
best / poor / best | 3/3 | 453.011 | 1013.543 | 3.695
best / poor / off | 3/3 | 1565.922 | 872.783 | 1.072
best / poor / poor | 3/3 | 445.510 | 1082.487 | 3.736
off / best / best | 3/3 | 263.745 | 993.051 | 6.307
off / best / off | 3/3 | 1068.804 | 867.793 | 1.575
off / best / poor | 3/3 | 256.590 | 1075.868 | 6.484
off / off / best | 3/3 | 294.488 | 1165.664 | 5.648
off / off / off | 3/3 | 1678.758 | 983.878 | 1.000
off / off / poor | 3/3 | 299.906 | 1140.293 | 5.546
off / poor / best | 3/3 | 271.162 | 993.051 | 6.134
off / poor / off | 3/3 | 1331.813 | 867.793 | 1.264
off / poor / poor | 3/3 | 264.141 | 1075.868 | 6.297
poor / best / best | 3/3 | 443.611 | 1000.801 | 3.750
poor / best / off | 3/3 | 1308.377 | 872.783 | 1.286
poor / best / poor | 3/3 | 436.164 | 1082.487 | 3.814
poor / joint_best / joint_best | 3/3 | 436.683 | 1082.487 | 3.809
poor / joint_poor / joint_poor | 3/3 | 451.182 | 1013.543 | 3.687
poor / off / best | 3/3 | 470.109 | 1171.164 | 3.538
poor / off / off | 3/3 | 1921.334 | 988.594 | 0.874
poor / off / poor | 3/3 | 474.263 | 1145.668 | 3.507
poor / poor / best | 3/3 | 450.818 | 1000.801 | 3.690
poor / poor / off | 3/3 | 1566.569 | 872.783 | 1.072
poor / poor / poor | 3/3 | 444.044 | 1082.487 | 3.746

Batch 4, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 874.220 | 1007.474 | 3.895
best / best / off | 3/3 | 2669.974 | 879.984 | 1.292
best / best / poor | 3/3 | 856.591 | 1082.488 | 3.970
best / joint_best / joint_best | 3/3 | 855.778 | 1082.488 | 3.974
best / joint_poor / joint_poor | 3/3 | 878.128 | 1013.544 | 3.877
best / off / best | 3/3 | 914.075 | 1177.319 | 3.721
best / off / off | 3/3 | 3926.168 | 1008.961 | 0.877
best / off / poor | 3/3 | 919.810 | 1145.669 | 3.698
best / poor / best | 3/3 | 878.140 | 1007.474 | 3.875
best / poor / off | 3/3 | 3213.554 | 879.984 | 1.070
best / poor / poor | 3/3 | 862.255 | 1082.488 | 3.944
off / best / best | 3/3 | 516.420 | 998.599 | 6.600
off / best / off | 3/3 | 2185.468 | 875.174 | 1.578
off / best / poor | 3/3 | 496.402 | 1075.869 | 6.851
off / off / best | 3/3 | 563.695 | 1171.683 | 6.055
off / off / off | 3/3 | 3449.699 | 1004.152 | 1.000
off / off / poor | 3/3 | 566.858 | 1140.294 | 6.028
off / poor / best | 3/3 | 523.466 | 998.599 | 6.519
off / poor / off | 3/3 | 2731.424 | 875.174 | 1.258
off / poor / poor | 3/3 | 502.986 | 1075.869 | 6.767
poor / best / best | 3/3 | 870.432 | 1007.474 | 3.907
poor / best / off | 3/3 | 2669.290 | 879.984 | 1.292
poor / best / poor | 3/3 | 857.424 | 1082.488 | 3.967
poor / joint_best / joint_best | 3/3 | 855.352 | 1082.488 | 3.976
poor / joint_poor / joint_poor | 3/3 | 877.333 | 1007.474 | 3.877
poor / off / best | 3/3 | 909.782 | 1177.319 | 3.738
poor / off / off | 3/3 | 3926.950 | 1008.961 | 0.877
poor / off / poor | 3/3 | 919.113 | 1145.669 | 3.700
poor / poor / best | 3/3 | 878.998 | 1007.474 | 3.869
poor / poor / off | 3/3 | 3215.315 | 879.984 | 1.069
poor / poor / poor | 3/3 | 861.217 | 1082.488 | 3.949

Batch 8, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 442.572 | 1054.126 | 0.623
best / best / off | 3/3 | 433.796 | 769.238 | 0.637
best / best / poor | 3/3 | 440.829 | 800.509 | 0.629
best / joint_best / joint_best | 3/3 | 437.801 | 800.509 | 0.631
best / joint_poor / joint_poor | 3/3 | 443.380 | 783.845 | 0.622
best / off / best | 3/3 | 457.617 | 1054.126 | 0.605
best / off / off | 3/3 | 463.601 | 769.238 | 0.598
best / off / poor | 3/3 | 469.325 | 800.509 | 0.592
best / poor / best | 3/3 | 444.438 | 1054.126 | 0.625
best / poor / off | 3/3 | 436.238 | 769.238 | 0.636
best / poor / poor | 3/3 | 439.085 | 800.509 | 0.631
off / best / best | 3/3 | 261.286 | 778.470 | 1.070
off / best / off | 3/3 | 249.150 | 763.863 | 1.122
off / best / poor | 3/3 | 256.000 | 795.134 | 1.090
off / off / best | 3/3 | 276.776 | 778.470 | 1.002
off / off / off | 3/3 | 279.839 | 763.863 | 1.000
off / off / poor | 3/3 | 282.127 | 795.134 | 0.985
off / poor / best | 3/3 | 262.276 | 778.470 | 1.067
off / poor / off | 3/3 | 248.957 | 763.863 | 1.119
off / poor / poor | 3/3 | 257.687 | 795.134 | 1.086
poor / best / best | 3/3 | 441.214 | 1054.126 | 0.635
poor / best / off | 3/3 | 435.233 | 769.238 | 0.648
poor / best / poor | 3/3 | 437.221 | 800.509 | 0.641
poor / joint_best / joint_best | 3/3 | 436.203 | 800.509 | 0.641
poor / joint_poor / joint_poor | 3/3 | 441.103 | 783.845 | 0.634
poor / off / best | 3/3 | 455.166 | 1054.126 | 0.617
poor / off / off | 3/3 | 462.280 | 769.238 | 0.609
poor / off / poor | 3/3 | 466.222 | 800.509 | 0.604
poor / poor / best | 3/3 | 441.044 | 1054.126 | 0.637
poor / poor / off | 3/3 | 434.016 | 769.238 | 0.647
poor / poor / poor | 3/3 | 437.449 | 800.509 | 0.642

Batch 8, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 883.994 | 1054.128 | 0.627
best / best / off | 3/3 | 871.048 | 770.039 | 0.634
best / best / poor | 3/3 | 875.771 | 832.287 | 0.635
best / joint_best / joint_best | 3/3 | 873.308 | 832.287 | 0.636
best / joint_poor / joint_poor | 3/3 | 884.492 | 1054.128 | 0.629
best / off / best | 3/3 | 913.090 | 1054.128 | 0.607
best / off / off | 3/3 | 929.027 | 770.039 | 0.597
best / off / poor | 3/3 | 923.853 | 832.287 | 0.601
best / poor / best | 3/3 | 884.344 | 1054.128 | 0.628
best / poor / off | 3/3 | 869.742 | 770.039 | 0.635
best / poor / poor | 3/3 | 870.624 | 832.287 | 0.636
off / best / best | 3/3 | 519.888 | 797.683 | 1.079
off / best / off | 2/3 | 494.531 | 764.664 | -
off / best / poor | 3/3 | 505.289 | 825.021 | 1.110
off / off / best | 3/3 | 557.394 | 797.683 | 1.009
off / off / off | 3/3 | 560.356 | 764.664 | 1.000
off / off / poor | 3/3 | 568.642 | 825.021 | 0.988
off / poor / best | 3/3 | 520.910 | 797.683 | 1.080
off / poor / off | 2/3 | 495.194 | 764.664 | -
off / poor / poor | 3/3 | 501.632 | 825.021 | 1.108
poor / best / best | 3/3 | 877.482 | 804.468 | 0.643
poor / best / off | 3/3 | 869.297 | 770.039 | 0.648
poor / best / poor | 3/3 | 864.082 | 832.287 | 0.649
poor / joint_best / joint_best | 3/3 | 866.714 | 832.287 | 0.649
poor / joint_poor / joint_poor | 3/3 | 877.584 | 804.468 | 0.642
poor / off / best | 3/3 | 907.334 | 804.468 | 0.618
poor / off / off | 3/3 | 924.679 | 770.039 | 0.609
poor / off / poor | 3/3 | 922.311 | 832.287 | 0.609
poor / poor / best | 3/3 | 876.383 | 804.468 | 0.643
poor / poor / off | 3/3 | 869.418 | 770.039 | 0.648
poor / poor / poor | 3/3 | 865.898 | 832.287 | 0.648

Batch 8, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 444.602 | 819.134 | 0.795
best / best / off | 3/3 | 433.011 | 773.241 | 0.817
best / best / poor | 3/3 | 444.355 | 1059.419 | 0.795
best / joint_best / joint_best | 3/3 | 431.874 | 863.189 | 0.819
best / joint_poor / joint_poor | 3/3 | 443.951 | 1059.419 | 0.796
best / off / best | 3/3 | 462.874 | 818.009 | 0.764
best / off / off | 3/3 | 463.801 | 773.241 | 0.763
best / off / poor | 3/3 | 461.933 | 1059.419 | 0.765
best / poor / best | 3/3 | 445.400 | 819.134 | 0.794
best / poor / off | 3/3 | 435.119 | 773.241 | 0.812
best / poor / poor | 3/3 | 441.680 | 1059.419 | 0.800
off / best / best | 3/3 | 264.000 | 813.533 | 1.342
off / best / off | 3/3 | 318.461 | 767.866 | 1.110
off / best / poor | 3/3 | 252.025 | 857.076 | 1.403
off / off / best | 3/3 | 281.046 | 815.771 | 1.258
off / off / off | 3/3 | 354.147 | 767.866 | 1.000
off / off / poor | 3/3 | 283.329 | 857.076 | 1.248
off / poor / best | 3/3 | 264.601 | 813.533 | 1.339
off / poor / off | 3/3 | 327.639 | 767.866 | 1.079
off / poor / poor | 3/3 | 253.537 | 857.076 | 1.397
poor / best / best | 3/3 | 441.632 | 1059.419 | 0.802
poor / best / off | 3/3 | 431.004 | 773.241 | 0.821
poor / best / poor | 3/3 | 442.390 | 819.134 | 0.801
poor / joint_best / joint_best | 3/3 | 431.723 | 863.189 | 0.820
poor / joint_poor / joint_poor | 3/3 | 442.751 | 819.134 | 0.800
poor / off / best | 3/3 | 461.082 | 1059.419 | 0.768
poor / off / off | 3/3 | 463.504 | 773.241 | 0.764
poor / off / poor | 3/3 | 458.122 | 818.009 | 0.773
poor / poor / best | 3/3 | 441.682 | 1059.419 | 0.802
poor / poor / off | 3/3 | 435.160 | 773.241 | 0.813
poor / poor / poor | 3/3 | 441.806 | 819.134 | 0.802

Batch 8, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 860.563 | 878.718 | 0.908
best / best / off | 3/3 | 912.803 | 774.838 | 0.856
best / best / poor | 3/3 | 885.222 | 828.667 | 0.882
best / joint_best / joint_best | 3/3 | 860.226 | 878.718 | 0.908
best / joint_poor / joint_poor | 3/3 | 881.985 | 828.667 | 0.886
best / off / best | 3/3 | 914.252 | 878.718 | 0.854
best / off / off | 3/3 | 992.208 | 774.838 | 0.787
best / off / poor | 3/3 | 914.416 | 827.214 | 0.854
best / poor / best | 3/3 | 860.967 | 878.718 | 0.907
best / poor / off | 3/3 | 931.234 | 774.838 | 0.839
best / poor / poor | 3/3 | 881.997 | 828.667 | 0.886
off / best / best | 3/3 | 498.337 | 872.992 | 1.567
off / best / off | 3/3 | 700.222 | 769.463 | 1.117
off / best / poor | 3/3 | 521.779 | 1054.046 | 1.497
off / off / best | 3/3 | 558.733 | 872.992 | 1.398
off / off / off | 3/3 | 781.567 | 769.463 | 1.000
off / off / poor | 3/3 | 562.409 | 1054.046 | 1.390
off / poor / best | 3/3 | 500.924 | 872.992 | 1.561
off / poor / off | 3/3 | 724.246 | 769.463 | 1.079
off / poor / poor | 3/3 | 525.201 | 1054.046 | 1.489
poor / best / best | 3/3 | 856.722 | 878.718 | 0.912
poor / best / off | 3/3 | 911.671 | 774.838 | 0.857
poor / best / poor | 3/3 | 878.390 | 828.667 | 0.890
poor / joint_best / joint_best | 3/3 | 856.379 | 878.718 | 0.913
poor / joint_poor / joint_poor | 3/3 | 879.126 | 828.667 | 0.889
poor / off / best | 3/3 | 909.424 | 878.718 | 0.859
poor / off / off | 3/3 | 991.168 | 774.838 | 0.788
poor / off / poor | 3/3 | 913.515 | 827.214 | 0.855
poor / poor / best | 3/3 | 856.292 | 878.718 | 0.913
poor / poor / off | 3/3 | 929.613 | 774.838 | 0.841
poor / poor / poor | 3/3 | 876.584 | 828.667 | 0.892

Batch 8, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 457.072 | 1178.565 | 3.361
best / best / off | 3/3 | 1346.617 | 902.354 | 1.142
best / best / poor | 3/3 | 449.081 | 1126.709 | 3.421
best / joint_best / joint_best | 3/3 | 448.220 | 1126.709 | 3.428
best / joint_poor / joint_poor | 3/3 | 461.679 | 1042.808 | 3.328
best / off / best | 3/3 | 479.868 | 1231.565 | 3.202
best / off / off | 3/3 | 1810.765 | 925.898 | 0.849
best / off / poor | 3/3 | 485.337 | 1126.328 | 3.166
best / poor / best | 3/3 | 461.079 | 1178.565 | 3.332
best / poor / off | 3/3 | 1470.805 | 902.354 | 1.045
best / poor / poor | 3/3 | 451.858 | 1126.709 | 3.400
off / best / best | 3/3 | 272.169 | 1037.706 | 5.650
off / best / off | 3/3 | 1075.392 | 896.979 | 1.431
off / best / poor | 3/3 | 261.451 | 1120.346 | 5.876
off / off / best | 3/3 | 297.716 | 1091.819 | 5.165
off / off / off | 3/3 | 1537.760 | 919.886 | 1.000
off / off / poor | 3/3 | 300.727 | 1119.964 | 5.113
off / poor / best | 3/3 | 275.999 | 1037.706 | 5.572
off / poor / off | 3/3 | 1202.869 | 896.979 | 1.277
off / poor / poor | 3/3 | 265.577 | 1120.346 | 5.785
poor / best / best | 3/3 | 453.063 | 1178.565 | 3.406
poor / best / off | 3/3 | 1346.693 | 902.354 | 1.141
poor / best / poor | 3/3 | 446.575 | 1126.709 | 3.456
poor / joint_best / joint_best | 3/3 | 447.727 | 1126.709 | 3.447
poor / joint_poor / joint_poor | 3/3 | 457.525 | 1042.808 | 3.373
poor / off / best | 3/3 | 477.470 | 1231.565 | 3.230
poor / off / off | 3/3 | 1810.939 | 925.898 | 0.849
poor / off / poor | 3/3 | 481.640 | 1126.328 | 3.204
poor / poor / best | 3/3 | 453.172 | 1178.565 | 3.405
poor / poor / off | 3/3 | 1470.141 | 902.354 | 1.045
poor / poor / poor | 3/3 | 449.468 | 1126.709 | 3.433

Batch 8, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 895.329 | 1178.567 | 3.564
best / best / off | 3/3 | 2769.306 | 914.827 | 1.157
best / best / poor | 3/3 | 896.713 | 1051.548 | 3.559
best / joint_best / joint_best | 3/3 | 880.071 | 1126.711 | 3.626
best / joint_poor / joint_poor | 3/3 | 898.390 | 1178.567 | 3.552
best / off / best | 3/3 | 933.528 | 1231.567 | 3.418
best / off / off | 3/3 | 3759.800 | 950.125 | 0.850
best / off / poor | 3/3 | 935.304 | 1105.548 | 3.412
best / poor / best | 3/3 | 901.310 | 1178.567 | 3.541
best / poor / off | 3/3 | 3050.110 | 914.827 | 1.050
best / poor / poor | 3/3 | 901.311 | 1051.548 | 3.541
off / best / best | 3/3 | 533.722 | 1172.192 | 6.000
off / best / off | 3/3 | 2217.445 | 909.452 | 1.443
off / best / poor | 3/3 | 508.060 | 1120.348 | 6.281
off / off / best | 3/3 | 575.787 | 1226.192 | 5.562
off / off / off | 3/3 | 3202.578 | 944.488 | 1.000
off / off / poor | 3/3 | 574.212 | 1119.966 | 5.558
off / poor / best | 3/3 | 536.733 | 1172.192 | 5.967
off / poor / off | 3/3 | 2491.923 | 909.452 | 1.283
off / poor / poor | 3/3 | 511.337 | 1120.348 | 6.241
poor / best / best | 3/3 | 891.110 | 1178.567 | 3.594
poor / best / off | 3/3 | 2769.867 | 914.827 | 1.156
poor / best / poor | 3/3 | 874.168 | 1126.711 | 3.664
poor / joint_best / joint_best | 3/3 | 873.073 | 1126.711 | 3.669
poor / joint_poor / joint_poor | 3/3 | 895.586 | 1051.548 | 3.576
poor / off / best | 3/3 | 927.763 | 1231.567 | 3.452
poor / off / off | 3/3 | 3761.306 | 950.125 | 0.850
poor / off / poor | 3/3 | 935.496 | 1126.330 | 3.424
poor / poor / best | 3/3 | 894.702 | 1178.567 | 3.580
poor / poor / off | 3/3 | 3052.960 | 914.827 | 1.049
poor / poor / poor | 3/3 | 876.207 | 1126.711 | 3.655

Batch 8, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 482.988 | 1300.529 | 6.672
best / best / off | 3/3 | 2363.305 | 1053.261 | 1.362
best / best / poor | 3/3 | 478.362 | 1418.990 | 6.737
best / joint_best / joint_best | 3/3 | 478.004 | 1418.990 | 6.740
best / joint_poor / joint_poor | 3/3 | 496.263 | 1327.490 | 6.494
best / off / best | 3/3 | 526.449 | 1649.529 | 6.121
best / off / off | 3/3 | 3671.411 | 1285.766 | 0.877
best / off / poor | 3/3 | 532.953 | 1599.490 | 6.047
best / poor / best | 3/3 | 494.481 | 1300.529 | 6.517
best / poor / off | 3/3 | 2778.787 | 1053.261 | 1.159
best / poor / poor | 3/3 | 488.902 | 1418.990 | 6.585
off / best / best | 3/3 | 291.593 | 1323.365 | 11.042
off / best / off | 3/3 | 1918.943 | 1048.271 | 1.678
off / best / poor | 3/3 | 286.465 | 1413.865 | 11.239
off / off / best | 3/3 | 337.294 | 1669.865 | 9.546
off / off / off | 3/3 | 3219.715 | 1281.050 | 1.000
off / off / poor | 3/3 | 346.093 | 1594.365 | 9.303
off / poor / best | 3/3 | 303.019 | 1323.365 | 10.625
off / poor / off | 3/3 | 2326.392 | 1048.271 | 1.384
off / poor / poor | 3/3 | 300.790 | 1413.865 | 10.704
poor / best / best | 3/3 | 482.374 | 1300.529 | 6.681
poor / best / off | 3/3 | 2365.485 | 1053.261 | 1.361
poor / best / poor | 3/3 | 479.137 | 1418.990 | 6.726
poor / joint_best / joint_best | 3/3 | 479.651 | 1418.990 | 6.718
poor / joint_poor / joint_poor | 3/3 | 495.562 | 1327.490 | 6.503
poor / off / best | 3/3 | 526.091 | 1649.529 | 6.125
poor / off / off | 3/3 | 3670.818 | 1285.766 | 0.877
poor / off / poor | 3/3 | 533.123 | 1599.490 | 6.045
poor / poor / best | 3/3 | 494.333 | 1300.529 | 6.519
poor / poor / off | 3/3 | 2779.867 | 1053.261 | 1.158
poor / poor / poor | 3/3 | 489.512 | 1418.990 | 6.583

Batch 8, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 924.212 | 1309.734 | 7.157
best / best / off | 3/3 | 4945.777 | 1064.554 | 1.336
best / best / poor | 3/3 | 904.626 | 1418.992 | 7.312
best / joint_best / joint_best | 3/3 | 903.847 | 1418.992 | 7.319
best / joint_poor / joint_poor | 3/3 | 926.000 | 1309.734 | 7.144
best / off / best | 3/3 | 977.751 | 1658.734 | 6.766
best / off / off | 3/3 | 7537.142 | 1323.082 | 0.877
best / off / poor | 3/3 | 984.081 | 1599.492 | 6.712
best / poor / best | 3/3 | 924.569 | 1309.734 | 7.155
best / poor / off | 3/3 | 5112.349 | 1064.554 | 1.292
best / poor / poor | 3/3 | 907.609 | 1418.992 | 7.288
off / best / best | 3/3 | 548.138 | 1323.367 | 12.051
off / best / off | 3/3 | 3910.308 | 1060.506 | 1.690
off / best / poor | 3/3 | 533.006 | 1413.867 | 12.393
off / off / best | 3/3 | 610.185 | 1669.867 | 10.825
off / off / off | 3/3 | 6606.123 | 1319.034 | 1.000
off / off / poor | 3/3 | 616.766 | 1594.367 | 10.710
off / poor / best | 3/3 | 561.112 | 1323.367 | 11.772
off / poor / off | 3/3 | 4764.905 | 1060.506 | 1.388
off / poor / poor | 3/3 | 542.942 | 1413.867 | 12.166
poor / best / best | 3/3 | 921.670 | 1327.492 | 7.177
poor / best / off | 3/3 | 4824.317 | 1064.554 | 1.369
poor / best / poor | 3/3 | 903.507 | 1418.992 | 7.322
poor / joint_best / joint_best | 3/3 | 907.231 | 1418.992 | 7.285
poor / joint_poor / joint_poor | 2/3 | 928.473 | 1327.492 | -
poor / off / best | 3/3 | 976.597 | 1676.992 | 6.774
poor / off / off | 3/3 | 7543.120 | 1323.082 | 0.876
poor / off / poor | 3/3 | 983.840 | 1599.492 | 6.724
poor / poor / best | 2/3 | 932.337 | 1327.492 | -
poor / poor / off | 3/3 | 5682.952 | 1064.554 | 1.162
poor / poor / poor | 2/3 | 914.000 | 1418.992 | -

## Source and provenance
Study: 20261116_ax_reference_v1
Source and dataset hashes: ../SNAPSHOT_SHA256.json; frozen plans include prior selection/trial hashes.
Raw timings, numerical errors and dtype audits: calibration-*.json and confirmation-*.json.
Natural-task outputs: quality-*.json. Training and checkpoint hashes: training.json.
No test score is used to select configurations. Diagnostic results are retained.
