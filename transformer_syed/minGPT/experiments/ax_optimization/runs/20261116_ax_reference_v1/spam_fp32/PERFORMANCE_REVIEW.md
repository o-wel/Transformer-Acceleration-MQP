# Ax optimization: spam / fp32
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
off: {"batch": 8, "dropout": 0.1, "length": 128, "lr": 0.0001, "method": "full", "microbatch": 8, "rank": 32, "scale": 2.0, "targets": "all", "weight_decay": 0.1}
best: {"batch": 16, "dropout": 0.1, "length": 128, "lr": 0.0001, "method": "lora", "microbatch": 8, "rank": 32, "scale": 4.0, "targets": "all", "weight_decay": 0.0}
poor: {"batch": 4, "dropout": 0.07787397201504155, "length": 128, "lr": 0.00020982301906649, "method": "lora", "microbatch": 4, "rank": 32, "scale": 2.0, "targets": "all", "weight_decay": 0.0}

## Coverage
{"actual": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "ax_full_attempts": 25, "ax_screen_attempts": 90, "confirmation_status": {"ok": 2232}, "expected": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "numerical_audit_passed": true, "quality_gate_passing_states": 31, "repetitions_ok": true, "status": "COMPLETE"}

## Quality acceptance by state
{"attention": "off", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 2.1132873381790596e-08, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 2.1132873381790596e-08, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 2.1132873381790596e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.3639859390568443e-07, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.3639859390568443e-07, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.3639859390568443e-07, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.0736868717026171e-07, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.0736868717026171e-07, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.0736868717026171e-07, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.34351430459978e-07, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.34351430459978e-07, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.34351430459978e-07, "paired_seeds": 3, "passed": true}
{"attention": "joint_best", "cache": "joint_best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.880846684787496e-07, "paired_seeds": 3, "passed": true}
{"attention": "joint_poor", "cache": "joint_poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.34351430459978e-07, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 9.149080146264588e-09, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 9.149080146264588e-09, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 9.149080146264588e-09, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": -8.583039744214371e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": -8.583039744214371e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": -8.583039744214371e-08, "paired_seeds": 3, "passed": true}
{"attention": "joint_best", "cache": "joint_best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 4.470639386466857e-09, "paired_seeds": 3, "passed": true}
{"attention": "joint_poor", "cache": "joint_poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": -8.583039744214371e-08, "paired_seeds": 3, "passed": true}

## Detailed coverage and descriptive measurements
# Optimization matrix: spam / fp32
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

Coverage: {"actual": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "confirmation_status": {"ok": 2232}, "expected": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "repetitions_ok": true, "status": "COMPLETE"}

## Task quality by state (mean across available seeds)

LoRA / Attention / Cache | seeds | metrics
best / best / best | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
best / best / off | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
best / best / poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
best / joint_best / joint_best | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
best / joint_poor / joint_poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
best / off / best | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
best / off / off | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
best / off / poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
best / poor / best | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
best / poor / off | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
best / poor / poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.97171, spam_precision=0.95496, spam_recall=0.94982, spam_f1=0.95143, label_nll=0.050281
off / best / best | 3/3 | accuracy=0.98833, balanced_accuracy=0.96708, spam_precision=0.96465, spam_recall=0.93907, spam_f1=0.95127, label_nll=0.071707
off / best / off | 3/3 | accuracy=0.98833, balanced_accuracy=0.96708, spam_precision=0.96465, spam_recall=0.93907, spam_f1=0.95127, label_nll=0.071707
off / best / poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.96708, spam_precision=0.96465, spam_recall=0.93907, spam_f1=0.95127, label_nll=0.071707
off / off / best | 3/3 | accuracy=0.98833, balanced_accuracy=0.96708, spam_precision=0.96465, spam_recall=0.93907, spam_f1=0.95127, label_nll=0.071707
off / off / off | 3/3 | accuracy=0.98833, balanced_accuracy=0.96708, spam_precision=0.96465, spam_recall=0.93907, spam_f1=0.95127, label_nll=0.071707
off / off / poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.96708, spam_precision=0.96465, spam_recall=0.93907, spam_f1=0.95127, label_nll=0.071707
off / poor / best | 3/3 | accuracy=0.98833, balanced_accuracy=0.96708, spam_precision=0.96465, spam_recall=0.93907, spam_f1=0.95127, label_nll=0.071707
off / poor / off | 3/3 | accuracy=0.98833, balanced_accuracy=0.96708, spam_precision=0.96465, spam_recall=0.93907, spam_f1=0.95127, label_nll=0.071707
off / poor / poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.96708, spam_precision=0.96465, spam_recall=0.93907, spam_f1=0.95127, label_nll=0.071707
poor / best / best | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541
poor / best / off | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541
poor / best / poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541
poor / joint_best / joint_best | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541
poor / joint_poor / joint_poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541
poor / off / best | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541
poor / off / off | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541
poor / off / poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541
poor / poor / best | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541
poor / poor / off | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541
poor / poor / poor | 3/3 | accuracy=0.98833, balanced_accuracy=0.9779, spam_precision=0.94308, spam_recall=0.96416, spam_f1=0.95248, label_nll=0.051541

## Confirmation by workload

Latency and peak memory are medians across seed medians. Speed ratio uses the all-off control.
Each row reports passing seeds; partial passing coverage cannot support a blanket speed claim.

Batch 1, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 309.329 | 776.786 | 0.639
best / best / off | 3/3 | 301.441 | 705.976 | 0.656
best / best / poor | 3/3 | 298.069 | 710.905 | 0.663
best / joint_best / joint_best | 3/3 | 297.483 | 710.905 | 0.664
best / joint_poor / joint_poor | 3/3 | 308.653 | 776.786 | 0.638
best / off / best | 3/3 | 318.062 | 776.786 | 0.618
best / off / off | 3/3 | 312.829 | 705.976 | 0.631
best / off / poor | 3/3 | 319.533 | 710.905 | 0.618
best / poor / best | 3/3 | 308.954 | 776.786 | 0.639
best / poor / off | 3/3 | 301.435 | 705.976 | 0.655
best / poor / poor | 3/3 | 297.508 | 710.905 | 0.664
off / best / best | 3/3 | 189.871 | 757.286 | 1.036
off / best / off | 3/3 | 183.005 | 687.476 | 1.079
off / best / poor | 3/3 | 190.426 | 689.715 | 1.035
off / off / best | 3/3 | 203.561 | 757.286 | 0.970
off / off / off | 3/3 | 197.531 | 687.476 | 1.000
off / off / poor | 3/3 | 202.132 | 689.715 | 0.975
off / poor / best | 3/3 | 190.292 | 757.286 | 1.035
off / poor / off | 3/3 | 190.188 | 687.476 | 1.038
off / poor / poor | 3/3 | 190.051 | 689.715 | 1.037
poor / best / best | 3/3 | 309.263 | 776.786 | 0.639
poor / best / off | 3/3 | 301.276 | 705.976 | 0.656
poor / best / poor | 3/3 | 297.110 | 710.905 | 0.665
poor / joint_best / joint_best | 3/3 | 298.000 | 710.905 | 0.663
poor / joint_poor / joint_poor | 3/3 | 308.192 | 708.215 | 0.641
poor / off / best | 3/3 | 319.385 | 776.786 | 0.618
poor / off / off | 3/3 | 312.298 | 705.976 | 0.633
poor / off / poor | 3/3 | 319.573 | 710.905 | 0.619
poor / poor / best | 3/3 | 309.085 | 776.786 | 0.639
poor / poor / off | 3/3 | 302.037 | 705.976 | 0.654
poor / poor / poor | 3/3 | 297.724 | 710.905 | 0.663

Batch 1, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 613.846 | 776.786 | 0.637
best / best / off | 3/3 | 601.839 | 711.587 | 0.650
best / best / poor | 3/3 | 589.967 | 715.406 | 0.662
best / joint_best / joint_best | 3/3 | 592.606 | 715.406 | 0.661
best / joint_poor / joint_poor | 3/3 | 613.837 | 710.466 | 0.637
best / off / best | 3/3 | 635.332 | 776.786 | 0.615
best / off / off | 3/3 | 623.171 | 711.587 | 0.627
best / off / poor | 3/3 | 634.694 | 715.406 | 0.616
best / poor / best | 3/3 | 614.450 | 776.786 | 0.636
best / poor / off | 3/3 | 649.911 | 711.587 | 0.601
best / poor / poor | 3/3 | 591.165 | 715.406 | 0.663
off / best / best | 3/3 | 351.824 | 696.906 | 1.112
off / best / off | 3/3 | 363.979 | 692.837 | 1.077
off / best / poor | 3/3 | 376.527 | 691.966 | 1.038
off / off / best | 3/3 | 401.916 | 696.906 | 0.972
off / off / off | 3/3 | 390.850 | 692.837 | 1.000
off / off / poor | 3/3 | 401.538 | 691.966 | 0.974
off / poor / best | 3/3 | 351.785 | 696.906 | 1.112
off / poor / off | 3/3 | 482.832 | 692.837 | 0.809
off / poor / poor | 3/3 | 378.695 | 691.966 | 1.036
poor / best / best | 3/3 | 590.754 | 715.406 | 0.662
poor / best / off | 3/3 | 601.091 | 711.587 | 0.650
poor / best / poor | 3/3 | 614.030 | 776.786 | 0.637
poor / joint_best / joint_best | 3/3 | 590.649 | 715.406 | 0.662
poor / joint_poor / joint_poor | 3/3 | 614.167 | 710.466 | 0.636
poor / off / best | 3/3 | 635.128 | 715.406 | 0.615
poor / off / off | 3/3 | 624.478 | 711.587 | 0.626
poor / off / poor | 3/3 | 635.008 | 776.786 | 0.616
poor / poor / best | 3/3 | 591.077 | 715.406 | 0.661
poor / poor / off | 3/3 | 650.076 | 711.587 | 0.601
poor / poor / poor | 3/3 | 614.120 | 776.786 | 0.636

Batch 1, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 298.310 | 735.314 | 0.732
best / best / off | 3/3 | 301.567 | 712.714 | 0.724
best / best / poor | 3/3 | 308.943 | 784.975 | 0.707
best / joint_best / joint_best | 3/3 | 297.631 | 735.314 | 0.734
best / joint_poor / joint_poor | 3/3 | 309.720 | 723.155 | 0.705
best / off / best | 3/3 | 318.624 | 735.314 | 0.685
best / off / off | 3/3 | 312.790 | 712.714 | 0.698
best / off / poor | 3/3 | 319.419 | 784.975 | 0.684
best / poor / best | 3/3 | 297.939 | 735.314 | 0.733
best / poor / off | 3/3 | 586.825 | 712.714 | 0.372
best / poor / poor | 3/3 | 308.011 | 784.975 | 0.709
off / best / best | 3/3 | 189.232 | 765.225 | 1.154
off / best / off | 3/3 | 229.874 | 694.214 | 0.949
off / best / poor | 3/3 | 189.172 | 704.405 | 1.154
off / off / best | 3/3 | 202.101 | 765.225 | 1.080
off / off / off | 3/3 | 218.347 | 694.214 | 1.000
off / off / poor | 3/3 | 202.275 | 704.405 | 1.079
off / poor / best | 3/3 | 188.803 | 765.225 | 1.157
off / poor / off | 3/3 | 536.863 | 694.214 | 0.407
off / poor / poor | 3/3 | 189.178 | 704.405 | 1.154
poor / best / best | 3/3 | 308.793 | 784.975 | 0.707
poor / best / off | 3/3 | 301.552 | 712.714 | 0.724
poor / best / poor | 3/3 | 309.805 | 723.155 | 0.705
poor / joint_best / joint_best | 3/3 | 297.478 | 735.314 | 0.734
poor / joint_poor / joint_poor | 3/3 | 310.003 | 723.155 | 0.704
poor / off / best | 3/3 | 319.508 | 784.975 | 0.684
poor / off / off | 3/3 | 312.677 | 712.714 | 0.698
poor / off / poor | 3/3 | 318.958 | 723.155 | 0.685
poor / poor / best | 3/3 | 309.049 | 784.975 | 0.707
poor / poor / off | 3/3 | 586.205 | 712.714 | 0.373
poor / poor / poor | 3/3 | 309.882 | 723.155 | 0.705

Batch 1, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 613.458 | 784.975 | 0.730
best / best / off | 3/3 | 604.365 | 714.515 | 0.741
best / best / poor | 3/3 | 617.141 | 725.405 | 0.726
best / joint_best / joint_best | 3/3 | 591.943 | 735.314 | 0.757
best / joint_poor / joint_poor | 3/3 | 615.374 | 725.405 | 0.728
best / off / best | 3/3 | 637.821 | 784.975 | 0.702
best / off / off | 3/3 | 630.131 | 714.515 | 0.711
best / off / poor | 3/3 | 634.541 | 725.405 | 0.706
best / poor / best | 3/3 | 615.048 | 784.975 | 0.728
best / poor / off | 3/3 | 1290.350 | 714.515 | 0.347
best / poor / poor | 3/3 | 616.678 | 725.405 | 0.726
off / best / best | 3/3 | 375.039 | 765.225 | 1.195
off / best / off | 3/3 | 480.184 | 695.729 | 0.933
off / best / poor | 3/3 | 352.154 | 715.564 | 1.272
off / off / best | 3/3 | 399.770 | 765.225 | 1.121
off / off / off | 3/3 | 447.978 | 695.729 | 1.000
off / off / poor | 3/3 | 401.226 | 715.564 | 1.117
off / poor / best | 3/3 | 375.494 | 765.225 | 1.193
off / poor / off | 3/3 | 1194.671 | 695.729 | 0.375
off / poor / poor | 3/3 | 352.925 | 715.564 | 1.269
poor / best / best | 3/3 | 615.363 | 725.405 | 0.728
poor / best / off | 3/3 | 606.682 | 714.515 | 0.738
poor / best / poor | 3/3 | 592.222 | 735.314 | 0.757
poor / joint_best / joint_best | 3/3 | 591.252 | 735.314 | 0.758
poor / joint_poor / joint_poor | 3/3 | 614.458 | 725.405 | 0.729
poor / off / best | 3/3 | 634.619 | 725.405 | 0.706
poor / off / off | 3/3 | 624.738 | 714.515 | 0.717
poor / off / poor | 3/3 | 634.137 | 735.314 | 0.707
poor / poor / best | 3/3 | 615.317 | 725.405 | 0.728
poor / poor / off | 3/3 | 1292.416 | 714.515 | 0.347
poor / poor / poor | 3/3 | 591.795 | 735.314 | 0.757

Batch 1, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 298.488 | 801.264 | 2.016
best / best / off | 3/3 | 836.963 | 740.931 | 0.719
best / best / poor | 3/3 | 310.684 | 779.404 | 1.937
best / joint_best / joint_best | 3/3 | 298.206 | 801.264 | 2.018
best / joint_poor / joint_poor | 3/3 | 311.551 | 779.404 | 1.932
best / off / best | 3/3 | 320.395 | 799.773 | 1.878
best / off / off | 3/3 | 680.361 | 742.482 | 0.885
best / off / poor | 3/3 | 320.828 | 782.358 | 1.874
best / poor / best | 3/3 | 298.366 | 801.264 | 2.017
best / poor / off | 3/3 | 3568.141 | 740.931 | 0.169
best / poor / poor | 3/3 | 310.703 | 779.404 | 1.937
off / best / best | 3/3 | 187.698 | 758.846 | 3.206
off / best / off | 3/3 | 756.621 | 721.544 | 0.795
off / best / poor | 3/3 | 188.288 | 790.984 | 3.196
off / off / best | 3/3 | 200.140 | 762.551 | 3.004
off / off / off | 3/3 | 601.831 | 724.234 | 1.000
off / off / poor | 3/3 | 199.850 | 793.484 | 3.008
off / poor / best | 3/3 | 187.511 | 758.846 | 3.210
off / poor / off | 3/3 | 3487.488 | 721.544 | 0.172
off / poor / poor | 3/3 | 188.006 | 790.984 | 3.201
poor / best / best | 3/3 | 297.840 | 801.264 | 2.021
poor / best / off | 3/3 | 836.640 | 740.931 | 0.720
poor / best / poor | 3/3 | 310.882 | 811.234 | 1.936
poor / joint_best / joint_best | 3/3 | 298.779 | 801.264 | 2.014
poor / joint_poor / joint_poor | 3/3 | 313.466 | 811.234 | 1.920
poor / off / best | 3/3 | 322.158 | 799.773 | 1.867
poor / off / off | 3/3 | 680.159 | 742.482 | 0.885
poor / off / poor | 3/3 | 320.815 | 813.234 | 1.874
poor / poor / best | 3/3 | 298.281 | 801.264 | 2.018
poor / poor / off | 3/3 | 3562.346 | 740.931 | 0.169
poor / poor / poor | 3/3 | 311.215 | 811.234 | 1.934

Batch 1, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 592.584 | 801.264 | 2.082
best / best / off | 3/3 | 1713.720 | 741.146 | 0.720
best / best / poor | 3/3 | 620.000 | 811.234 | 1.990
best / joint_best / joint_best | 3/3 | 593.068 | 801.264 | 2.080
best / joint_poor / joint_poor | 3/3 | 618.859 | 781.097 | 1.993
best / off / best | 3/3 | 634.962 | 799.773 | 1.943
best / off / off | 3/3 | 1390.822 | 746.435 | 0.887
best / off / poor | 3/3 | 637.626 | 813.234 | 1.934
best / poor / best | 3/3 | 592.618 | 801.264 | 2.081
best / poor / off | 3/3 | 7474.516 | 741.146 | 0.165
best / poor / poor | 3/3 | 620.720 | 811.234 | 1.987
off / best / best | 3/3 | 348.624 | 780.389 | 3.538
off / best / off | 3/3 | 1553.960 | 722.134 | 0.793
off / best / poor | 3/3 | 374.297 | 790.984 | 3.296
off / off / best | 3/3 | 397.863 | 778.916 | 3.099
off / off / off | 3/3 | 1233.506 | 728.550 | 1.000
off / off / poor | 3/3 | 398.265 | 793.484 | 3.096
off / poor / best | 3/3 | 348.865 | 780.389 | 3.536
off / poor / off | 3/3 | 7324.361 | 722.134 | 0.168
off / poor / poor | 3/3 | 373.849 | 790.984 | 3.299
poor / best / best | 3/3 | 592.116 | 801.264 | 2.083
poor / best / off | 3/3 | 1709.975 | 741.146 | 0.721
poor / best / poor | 3/3 | 617.569 | 781.097 | 1.997
poor / joint_best / joint_best | 3/3 | 591.019 | 801.264 | 2.087
poor / joint_poor / joint_poor | 3/3 | 619.363 | 811.234 | 1.991
poor / off / best | 3/3 | 634.889 | 799.773 | 1.942
poor / off / off | 3/3 | 1389.692 | 746.435 | 0.888
poor / off / poor | 3/3 | 638.472 | 784.151 | 1.932
poor / poor / best | 3/3 | 592.153 | 801.264 | 2.083
poor / poor / off | 3/3 | 7468.715 | 741.146 | 0.165
poor / poor / poor | 3/3 | 618.551 | 781.097 | 1.993

Batch 1, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 332.048 | 832.368 | 3.456
best / best / off | 3/3 | 1719.277 | 762.680 | 0.668
best / best / poor | 3/3 | 319.761 | 859.707 | 3.589
best / joint_best / joint_best | 3/3 | 323.182 | 859.707 | 3.551
best / joint_poor / joint_poor | 3/3 | 355.598 | 832.368 | 3.228
best / off / best | 3/3 | 326.682 | 868.493 | 3.513
best / off / off | 3/3 | 1264.224 | 801.773 | 0.908
best / off / poor | 3/3 | 327.606 | 881.008 | 3.503
best / poor / best | 3/3 | 335.304 | 832.368 | 3.423
best / poor / off | 3/3 | 9305.107 | 762.680 | 0.123
best / poor / poor | 3/3 | 322.315 | 859.707 | 3.561
off / best / best | 3/3 | 208.800 | 814.868 | 5.497
off / best / off | 3/3 | 1604.568 | 743.190 | 0.715
off / best / poor | 3/3 | 196.463 | 841.207 | 5.842
off / off / best | 3/3 | 207.702 | 850.868 | 5.526
off / off / off | 3/3 | 1146.886 | 784.262 | 1.000
off / off / poor | 3/3 | 208.602 | 862.508 | 5.502
off / poor / best | 3/3 | 211.461 | 814.868 | 5.428
off / poor / off | 3/3 | 9198.750 | 743.190 | 0.125
off / poor / poor | 3/3 | 199.046 | 841.207 | 5.766
poor / best / best | 3/3 | 331.837 | 824.672 | 3.459
poor / best / off | 3/3 | 1719.934 | 762.680 | 0.667
poor / best / poor | 3/3 | 332.505 | 832.368 | 3.452
poor / joint_best / joint_best | 3/3 | 319.705 | 859.707 | 3.590
poor / joint_poor / joint_poor | 3/3 | 355.139 | 824.672 | 3.229
poor / off / best | 3/3 | 326.930 | 862.127 | 3.508
poor / off / off | 3/3 | 1262.589 | 801.773 | 0.908
poor / off / poor | 3/3 | 326.931 | 868.493 | 3.511
poor / poor / best | 3/3 | 334.840 | 824.672 | 3.428
poor / poor / off | 3/3 | 9300.378 | 762.680 | 0.123
poor / poor / poor | 3/3 | 334.897 | 832.368 | 3.426

Batch 1, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 614.306 | 859.707 | 3.792
best / best / off | 3/3 | 3508.179 | 766.371 | 0.664
best / best / poor | 3/3 | 640.550 | 832.368 | 3.637
best / joint_best / joint_best | 3/3 | 612.676 | 859.707 | 3.802
best / joint_poor / joint_poor | 3/3 | 662.919 | 832.368 | 3.514
best / off / best | 3/3 | 643.938 | 881.008 | 3.613
best / off / off | 3/3 | 2572.249 | 806.687 | 0.905
best / off / poor | 3/3 | 647.201 | 868.493 | 3.595
best / poor / best | 3/3 | 616.322 | 859.707 | 3.780
best / poor / off | 3/3 | 19187.065 | 766.371 | 0.121
best / poor / poor | 3/3 | 641.806 | 832.368 | 3.630
off / best / best | 3/3 | 395.315 | 814.868 | 5.893
off / best / off | 3/3 | 3275.253 | 748.937 | 0.711
off / best / poor | 3/3 | 394.925 | 812.356 | 5.895
off / off / best | 3/3 | 407.818 | 850.868 | 5.712
off / off / off | 3/3 | 2326.515 | 788.824 | 1.000
off / off / poor | 3/3 | 413.479 | 845.315 | 5.627
off / poor / best | 3/3 | 397.756 | 814.868 | 5.856
off / poor / off | 3/3 | 18962.031 | 748.937 | 0.123
off / poor / poor | 3/3 | 397.751 | 812.356 | 5.857
poor / best / best | 3/3 | 638.984 | 832.368 | 3.641
poor / best / off | 3/3 | 3508.430 | 766.371 | 0.663
poor / best / poor | 3/3 | 639.052 | 827.809 | 3.643
poor / joint_best / joint_best | 3/3 | 615.722 | 859.707 | 3.783
poor / joint_poor / joint_poor | 3/3 | 662.153 | 832.368 | 3.514
poor / off / best | 3/3 | 646.410 | 868.493 | 3.599
poor / off / off | 3/3 | 2567.762 | 806.687 | 0.907
poor / off / poor | 3/3 | 646.638 | 864.702 | 3.598
poor / poor / best | 3/3 | 642.967 | 832.368 | 3.618
poor / poor / off | 3/3 | 19172.238 | 766.371 | 0.121
poor / poor / poor | 3/3 | 641.492 | 827.809 | 3.627

Batch 4, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 308.750 | 730.563 | 0.748
best / best / off | 3/3 | 308.351 | 719.333 | 0.749
best / best / poor | 3/3 | 304.557 | 739.594 | 0.759
best / joint_best / joint_best | 3/3 | 304.150 | 739.594 | 0.760
best / joint_poor / joint_poor | 3/3 | 310.297 | 730.563 | 0.745
best / off / best | 3/3 | 322.855 | 730.563 | 0.716
best / off / off | 3/3 | 327.249 | 719.333 | 0.707
best / off / poor | 3/3 | 327.281 | 739.594 | 0.706
best / poor / best | 3/3 | 308.089 | 730.563 | 0.750
best / poor / off | 3/3 | 369.741 | 719.333 | 0.626
best / poor / poor | 3/3 | 301.933 | 739.594 | 0.765
off / best / best | 3/3 | 197.181 | 982.094 | 1.172
off / best / off | 3/3 | 224.952 | 700.896 | 1.029
off / best / poor | 3/3 | 190.741 | 721.094 | 1.211
off / off / best | 3/3 | 210.967 | 982.094 | 1.095
off / off / off | 3/3 | 231.452 | 700.896 | 1.000
off / off / poor | 3/3 | 215.564 | 721.094 | 1.072
off / poor / best | 3/3 | 197.601 | 982.094 | 1.169
off / poor / off | 3/3 | 317.630 | 700.896 | 0.729
off / poor / poor | 3/3 | 190.902 | 721.094 | 1.212
poor / best / best | 3/3 | 308.722 | 1000.844 | 0.750
poor / best / off | 3/3 | 306.602 | 719.333 | 0.755
poor / best / poor | 3/3 | 302.996 | 739.594 | 0.764
poor / joint_best / joint_best | 3/3 | 303.580 | 739.594 | 0.762
poor / joint_poor / joint_poor | 3/3 | 308.733 | 730.563 | 0.750
poor / off / best | 3/3 | 321.176 | 1000.844 | 0.721
poor / off / off | 3/3 | 327.787 | 719.333 | 0.706
poor / off / poor | 3/3 | 326.452 | 739.594 | 0.709
poor / poor / best | 3/3 | 308.462 | 1000.844 | 0.750
poor / poor / off | 3/3 | 369.500 | 719.333 | 0.626
poor / poor / poor | 3/3 | 303.249 | 739.594 | 0.763

Batch 4, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 612.664 | 748.548 | 0.922
best / best / off | 3/3 | 691.325 | 731.738 | 0.817
best / best / poor | 3/3 | 597.062 | 771.491 | 0.946
best / joint_best / joint_best | 3/3 | 596.258 | 771.491 | 0.948
best / joint_poor / joint_poor | 3/3 | 613.226 | 1000.845 | 0.921
best / off / best | 3/3 | 636.166 | 748.548 | 0.888
best / off / off | 3/3 | 720.529 | 731.738 | 0.784
best / off / poor | 3/3 | 644.163 | 771.491 | 0.877
best / poor / best | 3/3 | 612.115 | 748.548 | 0.923
best / poor / off | 3/3 | 930.628 | 731.738 | 0.608
best / poor / poor | 3/3 | 596.621 | 771.491 | 0.947
off / best / best | 3/3 | 392.042 | 982.095 | 1.441
off / best / off | 3/3 | 553.280 | 712.988 | 1.022
off / best / poor | 3/3 | 374.266 | 752.538 | 1.510
off / off / best | 3/3 | 417.536 | 982.095 | 1.353
off / off / off | 3/3 | 565.459 | 712.988 | 1.000
off / off / poor | 3/3 | 425.235 | 752.538 | 1.329
off / poor / best | 3/3 | 390.875 | 982.095 | 1.446
off / poor / off | 3/3 | 820.703 | 712.988 | 0.689
off / poor / poor | 3/3 | 373.724 | 752.538 | 1.512
poor / best / best | 3/3 | 615.230 | 1000.845 | 0.920
poor / best / off | 3/3 | 692.506 | 731.738 | 0.817
poor / best / poor | 3/3 | 600.393 | 771.491 | 0.943
poor / joint_best / joint_best | 3/3 | 600.097 | 771.491 | 0.943
poor / joint_poor / joint_poor | 3/3 | 614.149 | 748.548 | 0.922
poor / off / best | 3/3 | 639.036 | 1000.845 | 0.886
poor / off / off | 3/3 | 721.176 | 731.738 | 0.785
poor / off / poor | 3/3 | 646.583 | 771.491 | 0.875
poor / poor / best | 3/3 | 615.161 | 1000.845 | 0.920
poor / poor / off | 3/3 | 931.540 | 731.738 | 0.607
poor / poor / poor | 3/3 | 600.394 | 771.491 | 0.943

Batch 4, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 307.071 | 783.835 | 1.831
best / best / off | 3/3 | 617.959 | 743.933 | 0.911
best / best / poor | 3/3 | 296.797 | 803.618 | 1.894
best / joint_best / joint_best | 3/3 | 297.899 | 803.618 | 1.887
best / joint_poor / joint_poor | 3/3 | 308.316 | 1026.257 | 1.823
best / off / best | 3/3 | 318.293 | 783.608 | 1.766
best / off / off | 3/3 | 644.973 | 743.933 | 0.872
best / off / poor | 3/3 | 320.848 | 803.618 | 1.752
best / poor / best | 3/3 | 308.270 | 783.835 | 1.823
best / poor / off | 3/3 | 1016.298 | 743.933 | 0.554
best / poor / poor | 3/3 | 297.001 | 803.618 | 1.893
off / best / best | 3/3 | 196.575 | 1006.507 | 2.860
off / best / off | 3/3 | 536.239 | 725.433 | 1.050
off / best / poor | 3/3 | 185.931 | 782.743 | 3.023
off / off / best | 3/3 | 209.443 | 1006.507 | 2.684
off / off / off | 3/3 | 562.142 | 725.433 | 1.000
off / off / poor | 3/3 | 211.309 | 782.743 | 2.660
off / poor / best | 3/3 | 195.927 | 1006.507 | 2.869
off / poor / off | 3/3 | 928.901 | 725.433 | 0.605
off / poor / poor | 3/3 | 185.988 | 782.743 | 3.022
poor / best / best | 3/3 | 308.905 | 783.835 | 1.823
poor / best / off | 3/3 | 617.208 | 743.933 | 0.911
poor / best / poor | 3/3 | 299.090 | 803.618 | 1.882
poor / joint_best / joint_best | 3/3 | 299.635 | 803.618 | 1.879
poor / joint_poor / joint_poor | 3/3 | 309.435 | 783.835 | 1.819
poor / off / best | 3/3 | 320.677 | 783.608 | 1.756
poor / off / off | 3/3 | 646.077 | 743.933 | 0.871
poor / off / poor | 3/3 | 322.839 | 803.618 | 1.744
poor / poor / best | 3/3 | 309.210 | 783.835 | 1.821
poor / poor / off | 3/3 | 1017.584 | 743.933 | 0.553
poor / poor / poor | 3/3 | 299.240 | 803.618 | 1.881

Batch 4, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 614.976 | 1026.258 | 2.026
best / best / off | 3/3 | 1371.370 | 751.505 | 0.912
best / best / poor | 3/3 | 595.288 | 811.933 | 2.093
best / joint_best / joint_best | 3/3 | 593.785 | 811.933 | 2.098
best / joint_poor / joint_poor | 3/3 | 613.708 | 792.188 | 2.030
best / off / best | 3/3 | 634.908 | 1026.258 | 1.962
best / off / off | 3/3 | 1421.074 | 751.505 | 0.876
best / off / poor | 3/3 | 638.721 | 811.933 | 1.950
best / poor / best | 3/3 | 614.447 | 1026.258 | 2.027
best / poor / off | 3/3 | 2281.177 | 751.505 | 0.546
best / poor / poor | 3/3 | 596.416 | 811.933 | 2.089
off / best / best | 3/3 | 388.949 | 1006.508 | 3.216
off / best / off | 3/3 | 1196.914 | 733.403 | 1.043
off / best / poor | 3/3 | 368.123 | 793.921 | 3.397
off / off / best | 3/3 | 417.304 | 1006.508 | 2.997
off / off / off | 3/3 | 1245.773 | 733.403 | 1.000
off / off / poor | 3/3 | 420.059 | 793.921 | 2.977
off / poor / best | 3/3 | 389.482 | 1006.508 | 3.211
off / poor / off | 3/3 | 2102.882 | 733.403 | 0.593
off / poor / poor | 3/3 | 367.434 | 793.921 | 3.404
poor / best / best | 3/3 | 618.976 | 792.188 | 2.016
poor / best / off | 3/3 | 1370.385 | 751.505 | 0.912
poor / best / poor | 3/3 | 595.640 | 811.933 | 2.091
poor / joint_best / joint_best | 3/3 | 595.260 | 811.933 | 2.093
poor / joint_poor / joint_poor | 3/3 | 616.984 | 792.188 | 2.019
poor / off / best | 3/3 | 639.296 | 792.188 | 1.952
poor / off / off | 3/3 | 1421.837 | 751.505 | 0.876
poor / off / poor | 3/3 | 641.229 | 811.933 | 1.948
poor / poor / best | 3/3 | 616.846 | 792.188 | 2.020
poor / poor / off | 3/3 | 2279.628 | 751.505 | 0.546
poor / poor / poor | 3/3 | 596.510 | 811.933 | 2.088

Batch 4, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 348.958 | 984.264 | 6.651
best / best / off | 3/3 | 2346.309 | 842.146 | 0.989
best / best / poor | 3/3 | 338.810 | 1065.751 | 6.850
best / joint_best / joint_best | 3/3 | 339.311 | 1065.751 | 6.840
best / joint_poor / joint_poor | 3/3 | 355.951 | 984.264 | 6.520
best / off / best | 3/3 | 362.825 | 995.264 | 6.397
best / off / off | 3/3 | 2575.633 | 852.790 | 0.900
best / off / poor | 3/3 | 366.142 | 1065.751 | 6.339
best / poor / best | 3/3 | 349.377 | 984.264 | 6.643
best / poor / off | 3/3 | 5973.712 | 842.146 | 0.389
best / poor / poor | 3/3 | 339.958 | 1065.751 | 6.827
off / best / best | 3/3 | 230.816 | 965.674 | 10.075
off / best / off | 3/3 | 2096.729 | 822.759 | 1.107
off / best / poor | 3/3 | 221.105 | 1046.263 | 10.517
off / off / best | 3/3 | 246.098 | 977.674 | 9.449
off / off / off | 3/3 | 2320.924 | 835.224 | 1.000
off / off / poor | 3/3 | 249.090 | 1046.263 | 9.336
off / poor / best | 3/3 | 231.472 | 965.674 | 10.046
off / poor / off | 3/3 | 5719.385 | 822.759 | 0.406
off / poor / poor | 3/3 | 221.849 | 1046.263 | 10.482
poor / best / best | 3/3 | 352.462 | 1119.908 | 6.585
poor / best / off | 3/3 | 2355.635 | 842.146 | 0.985
poor / best / poor | 3/3 | 340.030 | 1065.751 | 6.830
poor / joint_best / joint_best | 3/3 | 340.285 | 1065.751 | 6.821
poor / joint_poor / joint_poor | 3/3 | 357.513 | 1119.908 | 6.505
poor / off / best | 3/3 | 364.314 | 1130.908 | 6.383
poor / off / off | 3/3 | 2574.219 | 852.790 | 0.900
poor / off / poor | 3/3 | 371.414 | 1065.751 | 6.237
poor / poor / best | 3/3 | 351.472 | 1119.908 | 6.613
poor / poor / off | 3/3 | 5971.447 | 842.146 | 0.389
poor / poor / poor | 3/3 | 340.423 | 1065.751 | 6.818

Batch 4, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 656.593 | 993.628 | 7.261
best / best / off | 3/3 | 4801.803 | 847.460 | 0.991
best / best / poor | 3/3 | 657.377 | 1119.909 | 7.252
best / joint_best / joint_best | 3/3 | 637.460 | 1065.752 | 7.489
best / joint_poor / joint_poor | 3/3 | 661.953 | 993.628 | 7.212
best / off / best | 3/3 | 680.735 | 1004.198 | 7.013
best / off / off | 3/3 | 5284.342 | 867.780 | 0.902
best / off / poor | 3/3 | 679.888 | 1130.909 | 7.012
best / poor / best | 3/3 | 655.663 | 993.628 | 7.265
best / poor / off | 3/3 | 12437.104 | 847.460 | 0.383
best / poor / poor | 3/3 | 656.473 | 1119.909 | 7.251
off / best / best | 3/3 | 425.186 | 974.925 | 11.195
off / best / off | 3/3 | 4299.399 | 828.448 | 1.110
off / best / poor | 3/3 | 404.582 | 1046.264 | 11.765
off / off / best | 3/3 | 453.572 | 986.401 | 10.494
off / off / off | 3/3 | 4773.805 | 848.769 | 1.000
off / off / poor | 3/3 | 456.095 | 1046.264 | 10.436
off / poor / best | 3/3 | 425.950 | 974.925 | 11.175
off / poor / off | 3/3 | 11930.079 | 828.448 | 0.400
off / poor / poor | 3/3 | 404.493 | 1046.264 | 11.768
poor / best / best | 3/3 | 657.136 | 993.628 | 7.265
poor / best / off | 3/3 | 4822.285 | 847.460 | 0.989
poor / best / poor | 3/3 | 634.971 | 1065.752 | 7.518
poor / joint_best / joint_best | 3/3 | 637.524 | 1065.752 | 7.488
poor / joint_poor / joint_poor | 3/3 | 664.880 | 1119.909 | 7.180
poor / off / best | 3/3 | 678.403 | 1004.198 | 7.016
poor / off / off | 3/3 | 5296.135 | 867.780 | 0.900
poor / off / poor | 3/3 | 684.251 | 1065.752 | 6.977
poor / poor / best | 3/3 | 657.213 | 993.628 | 7.264
poor / poor / off | 3/3 | 12438.895 | 847.460 | 0.383
poor / poor / poor | 3/3 | 636.347 | 1065.752 | 7.502

Batch 4, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 401.612 | 1186.778 | 10.644
best / best / off | 3/3 | 4145.940 | 936.763 | 1.032
best / best / poor | 3/3 | 392.613 | 1336.263 | 10.898
best / joint_best / joint_best | 3/3 | 391.676 | 1336.263 | 10.918
best / joint_poor / joint_poor | 3/3 | 425.014 | 1214.560 | 10.048
best / off / best | 3/3 | 424.761 | 1336.278 | 10.071
best / off / off | 3/3 | 4701.558 | 1088.446 | 0.909
best / off / poor | 3/3 | 428.660 | 1412.825 | 9.974
best / poor / best | 3/3 | 404.989 | 1186.778 | 10.555
best / poor / off | 3/3 | 14247.392 | 936.763 | 0.299
best / poor / poor | 3/3 | 394.854 | 1336.263 | 10.836
off / best / best | 3/3 | 280.437 | 1195.560 | 15.209
off / best / off | 3/3 | 3714.539 | 918.263 | 1.150
off / best / poor | 3/3 | 270.704 | 1316.798 | 15.756
off / off / best | 3/3 | 301.849 | 1344.560 | 14.137
off / off / off | 3/3 | 4269.676 | 1069.946 | 1.000
off / off / poor | 3/3 | 307.788 | 1394.825 | 13.858
off / poor / best | 3/3 | 283.169 | 1195.560 | 15.063
off / poor / off | 3/3 | 13846.048 | 918.263 | 0.308
off / poor / poor | 3/3 | 281.391 | 1316.798 | 15.165
poor / best / best | 3/3 | 401.718 | 1186.778 | 10.632
poor / best / off | 3/3 | 4141.355 | 936.763 | 1.031
poor / best / poor | 3/3 | 392.760 | 1336.263 | 10.894
poor / joint_best / joint_best | 3/3 | 392.766 | 1336.263 | 10.894
poor / joint_poor / joint_poor | 3/3 | 425.325 | 1186.778 | 10.060
poor / off / best | 3/3 | 425.582 | 1336.278 | 10.054
poor / off / off | 3/3 | 4700.430 | 1088.446 | 0.909
poor / off / poor | 3/3 | 429.308 | 1412.825 | 9.966
poor / poor / best | 3/3 | 405.504 | 1186.778 | 10.546
poor / poor / off | 3/3 | 14252.719 | 936.763 | 0.299
poor / poor / poor | 3/3 | 395.976 | 1336.263 | 10.805

Batch 4, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 709.336 | 1214.561 | 12.228
best / best / off | 3/3 | 8420.680 | 944.831 | 1.028
best / best / poor | 3/3 | 686.113 | 1336.264 | 12.647
best / joint_best / joint_best | 3/3 | 689.124 | 1336.264 | 12.596
best / joint_poor / joint_poor | 3/3 | 732.775 | 1198.564 | 11.833
best / off / best | 3/3 | 742.290 | 1363.561 | 11.682
best / off / off | 3/3 | 9543.085 | 1113.932 | 0.910
best / off / poor | 3/3 | 745.702 | 1412.826 | 11.634
best / poor / best | 3/3 | 712.334 | 1214.561 | 12.173
best / poor / off | 3/3 | 29328.710 | 944.831 | 0.296
best / poor / poor | 3/3 | 689.840 | 1336.264 | 12.583
off / best / best | 3/3 | 473.543 | 1182.611 | 18.311
off / best / off | 3/3 | 7543.311 | 927.729 | 1.149
off / best / poor | 3/3 | 451.707 | 1316.799 | 19.196
off / off / best | 3/3 | 512.826 | 1330.326 | 16.908
off / off / off | 3/3 | 8671.110 | 1095.307 | 1.000
off / off / poor | 3/3 | 515.321 | 1394.826 | 16.827
off / poor / best | 3/3 | 477.588 | 1182.611 | 18.156
off / poor / off | 3/3 | 28425.459 | 927.729 | 0.304
off / poor / poor | 3/3 | 455.307 | 1316.799 | 19.045
poor / best / best | 3/3 | 710.014 | 1198.564 | 12.225
poor / best / off | 3/3 | 8427.406 | 944.831 | 1.028
poor / best / poor | 3/3 | 688.133 | 1336.264 | 12.614
poor / joint_best / joint_best | 3/3 | 687.398 | 1336.264 | 12.627
poor / joint_poor / joint_poor | 3/3 | 732.076 | 1198.564 | 11.845
poor / off / best | 3/3 | 743.309 | 1346.803 | 11.678
poor / off / off | 3/3 | 9543.518 | 1113.932 | 0.909
poor / off / poor | 3/3 | 745.960 | 1412.826 | 11.635
poor / poor / best | 3/3 | 712.756 | 1198.564 | 12.178
poor / poor / off | 3/3 | 29333.313 | 944.831 | 0.296
poor / poor / poor | 3/3 | 689.179 | 1336.264 | 12.582

Batch 8, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 316.015 | 765.672 | 1.182
best / best / off | 3/3 | 435.357 | 740.533 | 0.858
best / best / poor | 3/3 | 309.583 | 784.989 | 1.208
best / joint_best / joint_best | 3/3 | 315.478 | 784.989 | 1.183
best / joint_poor / joint_poor | 3/3 | 318.877 | 765.672 | 1.175
best / off / best | 3/3 | 328.252 | 765.672 | 1.138
best / off / off | 3/3 | 441.673 | 740.330 | 0.846
best / off / poor | 3/3 | 333.271 | 784.989 | 1.124
best / poor / best | 3/3 | 316.471 | 765.672 | 1.181
best / poor / off | 3/3 | 619.245 | 740.533 | 0.604
best / poor / poor | 3/3 | 312.296 | 784.989 | 1.200
off / best / best | 3/3 | 203.949 | 744.063 | 1.831
off / best / off | 3/3 | 370.441 | 722.408 | 1.008
off / best / poor | 3/3 | 194.717 | 767.104 | 1.924
off / off / best | 3/3 | 216.368 | 744.063 | 1.732
off / off / off | 3/3 | 373.678 | 722.408 | 1.000
off / off / poor | 3/3 | 217.675 | 767.104 | 1.721
off / poor / best | 3/3 | 201.850 | 744.063 | 1.856
off / poor / off | 3/3 | 550.957 | 722.408 | 0.678
off / poor / poor | 3/3 | 194.574 | 767.104 | 1.926
poor / best / best | 3/3 | 315.507 | 765.672 | 1.184
poor / best / off | 3/3 | 437.067 | 740.533 | 0.856
poor / best / poor | 3/3 | 310.047 | 784.989 | 1.208
poor / joint_best / joint_best | 3/3 | 309.736 | 784.989 | 1.210
poor / joint_poor / joint_poor | 3/3 | 315.700 | 1296.563 | 1.185
poor / off / best | 3/3 | 328.319 | 765.672 | 1.141
poor / off / off | 3/3 | 442.449 | 740.330 | 0.845
poor / off / poor | 3/3 | 333.050 | 784.989 | 1.125
poor / poor / best | 3/3 | 316.294 | 765.672 | 1.185
poor / poor / off | 3/3 | 619.801 | 740.533 | 0.603
poor / poor / poor | 3/3 | 309.864 | 784.989 | 1.209

Batch 8, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 641.522 | 774.463 | 1.519
best / best / off | 3/3 | 1118.358 | 754.061 | 0.873
best / best / poor | 3/3 | 619.043 | 817.066 | 1.574
best / joint_best / joint_best | 3/3 | 624.982 | 817.066 | 1.563
best / joint_poor / joint_poor | 3/3 | 641.851 | 774.463 | 1.529
best / off / best | 3/3 | 666.059 | 774.463 | 1.473
best / off / off | 3/3 | 1136.555 | 754.152 | 0.858
best / off / poor | 3/3 | 673.472 | 817.066 | 1.452
best / poor / best | 3/3 | 642.383 | 774.463 | 1.523
best / poor / off | 3/3 | 1641.388 | 754.061 | 0.594
best / poor / poor | 3/3 | 623.278 | 817.066 | 1.564
off / best / best | 3/3 | 401.271 | 756.846 | 2.445
off / best / off | 3/3 | 967.512 | 736.631 | 1.014
off / best / poor | 3/3 | 384.252 | 799.332 | 2.553
off / off / best | 3/3 | 429.257 | 756.846 | 2.280
off / off / off | 3/3 | 976.326 | 736.631 | 1.000
off / off / poor | 3/3 | 434.975 | 799.332 | 2.250
off / poor / best | 3/3 | 400.779 | 756.846 | 2.448
off / poor / off | 3/3 | 1490.088 | 736.631 | 0.656
off / poor / poor | 3/3 | 384.382 | 799.332 | 2.551
poor / best / best | 3/3 | 631.214 | 1296.565 | 1.554
poor / best / off | 3/3 | 1117.932 | 754.061 | 0.872
poor / best / poor | 3/3 | 612.978 | 817.066 | 1.597
poor / joint_best / joint_best | 3/3 | 613.774 | 817.066 | 1.594
poor / joint_poor / joint_poor | 3/3 | 629.370 | 774.463 | 1.555
poor / off / best | 3/3 | 653.304 | 1296.565 | 1.500
poor / off / off | 3/3 | 1135.964 | 754.152 | 0.858
poor / off / poor | 3/3 | 660.511 | 817.066 | 1.485
poor / poor / best | 3/3 | 630.401 | 1296.565 | 1.553
poor / poor / off | 3/3 | 1645.584 | 754.061 | 0.593
poor / poor / poor | 3/3 | 614.946 | 817.066 | 1.593

Batch 8, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 317.860 | 860.825 | 3.479
best / best / off | 3/3 | 1209.906 | 785.465 | 0.914
best / best / poor | 3/3 | 319.620 | 1344.106 | 3.465
best / joint_best / joint_best | 3/3 | 309.554 | 898.212 | 3.571
best / joint_poor / joint_poor | 3/3 | 319.074 | 1344.106 | 3.465
best / off / best | 3/3 | 334.767 | 860.825 | 3.298
best / off / off | 3/3 | 1258.603 | 787.106 | 0.881
best / off / poor | 3/3 | 331.983 | 1344.106 | 3.337
best / poor / best | 3/3 | 323.015 | 860.825 | 3.429
best / poor / off | 3/3 | 1978.018 | 785.465 | 0.559
best / poor / poor | 3/3 | 324.119 | 1344.106 | 3.413
off / best / best | 3/3 | 203.868 | 843.497 | 5.446
off / best / off | 3/3 | 1058.244 | 768.161 | 1.043
off / best / poor | 3/3 | 193.698 | 880.158 | 5.731
off / off / best | 3/3 | 217.861 | 845.138 | 5.096
off / off / off | 3/3 | 1105.499 | 768.161 | 1.000
off / off / poor | 3/3 | 219.574 | 880.158 | 5.056
off / poor / best | 3/3 | 203.293 | 843.497 | 5.461
off / poor / off | 3/3 | 1829.666 | 768.161 | 0.604
off / poor / poor | 3/3 | 193.549 | 880.158 | 5.736
poor / best / best | 3/3 | 317.929 | 860.825 | 3.484
poor / best / off | 3/3 | 1213.862 | 785.465 | 0.913
poor / best / poor | 3/3 | 309.587 | 898.212 | 3.584
poor / joint_best / joint_best | 3/3 | 310.181 | 898.212 | 3.579
poor / joint_poor / joint_poor | 3/3 | 318.390 | 860.825 | 3.481
poor / off / best | 3/3 | 329.541 | 860.825 | 3.368
poor / off / off | 3/3 | 1260.810 | 787.106 | 0.879
poor / off / poor | 3/3 | 332.157 | 898.212 | 3.342
poor / poor / best | 3/3 | 317.697 | 860.825 | 3.490
poor / poor / off | 3/3 | 1981.434 | 785.465 | 0.558
poor / poor / poor | 3/3 | 310.340 | 898.212 | 3.577

Batch 8, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 632.505 | 876.304 | 3.914
best / best / off | 3/3 | 2710.949 | 801.774 | 0.914
best / best / poor | 3/3 | 613.652 | 923.380 | 4.034
best / joint_best / joint_best | 3/3 | 611.262 | 923.380 | 4.050
best / joint_poor / joint_poor | 3/3 | 632.634 | 1344.108 | 3.913
best / off / best | 3/3 | 655.268 | 876.304 | 3.778
best / off / off | 3/3 | 2812.857 | 801.774 | 0.880
best / off / poor | 3/3 | 659.661 | 923.380 | 3.766
best / poor / best | 3/3 | 633.211 | 876.304 | 3.909
best / poor / off | 3/3 | 4499.256 | 801.774 | 0.551
best / poor / poor | 3/3 | 613.689 | 923.380 | 4.036
off / best / best | 3/3 | 402.160 | 857.812 | 6.196
off / best / off | 3/3 | 2381.521 | 784.047 | 1.041
off / best / poor | 3/3 | 382.141 | 905.654 | 6.521
off / off / best | 3/3 | 428.357 | 857.858 | 5.817
off / off / off | 3/3 | 2475.506 | 784.047 | 1.000
off / off / poor | 3/3 | 432.894 | 905.654 | 5.756
off / poor / best | 3/3 | 402.374 | 857.812 | 6.193
off / poor / off | 3/3 | 4186.386 | 784.047 | 0.592
off / poor / poor | 3/3 | 382.600 | 905.654 | 6.513
poor / best / best | 3/3 | 629.861 | 876.304 | 3.930
poor / best / off | 3/3 | 2711.194 | 801.774 | 0.915
poor / best / poor | 3/3 | 612.441 | 923.380 | 4.058
poor / joint_best / joint_best | 3/3 | 612.086 | 923.380 | 4.060
poor / joint_poor / joint_poor | 3/3 | 632.067 | 1344.108 | 3.937
poor / off / best | 3/3 | 655.918 | 876.304 | 3.799
poor / off / off | 3/3 | 2812.776 | 801.774 | 0.880
poor / off / poor | 3/3 | 655.276 | 923.380 | 3.793
poor / poor / best | 3/3 | 640.104 | 876.304 | 3.893
poor / poor / off | 3/3 | 4504.546 | 801.774 | 0.550
poor / poor / poor | 3/3 | 611.541 | 923.380 | 4.051

Batch 8, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 416.533 | 1264.219 | 10.330
best / best / off | 3/3 | 4355.764 | 976.073 | 0.988
best / best / poor | 3/3 | 404.918 | 1429.398 | 10.624
best / joint_best / joint_best | 3/3 | 404.152 | 1429.398 | 10.644
best / joint_poor / joint_poor | 3/3 | 429.462 | 1534.781 | 10.019
best / off / best | 3/3 | 434.217 | 1288.219 | 9.909
best / off / off | 3/3 | 4820.466 | 1001.456 | 0.892
best / off / poor | 3/3 | 437.324 | 1429.398 | 9.839
best / poor / best | 3/3 | 415.746 | 1264.219 | 10.350
best / poor / off | 3/3 | 11422.061 | 976.073 | 0.377
best / poor / poor | 3/3 | 404.604 | 1429.398 | 10.634
off / best / best | 3/3 | 291.261 | 1246.094 | 14.773
off / best / off | 3/3 | 3840.836 | 957.948 | 1.120
off / best / poor | 3/3 | 301.374 | 1411.273 | 14.277
off / off / best | 3/3 | 309.319 | 1270.094 | 13.911
off / off / off | 3/3 | 4302.831 | 983.331 | 1.000
off / off / poor | 3/3 | 315.899 | 1411.273 | 13.621
off / poor / best | 3/3 | 291.989 | 1246.094 | 14.736
off / poor / off | 3/3 | 10923.234 | 957.948 | 0.394
off / poor / poor | 3/3 | 303.481 | 1411.273 | 14.185
poor / best / best | 3/3 | 414.107 | 1264.219 | 10.388
poor / best / off | 3/3 | 4355.933 | 976.073 | 0.988
poor / best / poor | 3/3 | 405.039 | 1429.398 | 10.620
poor / joint_best / joint_best | 3/3 | 404.465 | 1429.398 | 10.638
poor / joint_poor / joint_poor | 3/3 | 426.699 | 1534.781 | 10.081
poor / off / best | 3/3 | 432.530 | 1288.219 | 9.948
poor / off / off | 3/3 | 4823.960 | 1001.456 | 0.892
poor / off / poor | 3/3 | 436.647 | 1429.398 | 9.854
poor / poor / best | 3/3 | 413.731 | 1264.219 | 10.397
poor / poor / off | 3/3 | 11423.869 | 976.073 | 0.377
poor / poor / poor | 3/3 | 404.785 | 1429.398 | 10.627

Batch 8, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 728.197 | 1282.221 | 12.277
best / best / off | 3/3 | 9039.278 | 992.202 | 0.989
best / best / poor | 3/3 | 705.589 | 1429.400 | 12.673
best / joint_best / joint_best | 3/3 | 707.191 | 1429.400 | 12.642
best / joint_poor / joint_poor | 3/3 | 741.489 | 1534.783 | 12.057
best / off / best | 3/3 | 756.470 | 1306.221 | 11.819
best / off / off | 3/3 | 9972.064 | 1033.994 | 0.896
best / off / poor | 3/3 | 762.546 | 1429.400 | 11.726
best / poor / best | 3/3 | 728.554 | 1282.221 | 12.271
best / poor / off | 3/3 | 24004.220 | 992.202 | 0.372
best / poor / poor | 3/3 | 706.351 | 1429.400 | 12.657
off / best / best | 3/3 | 492.281 | 1516.658 | 18.164
off / best / off | 3/3 | 7995.352 | 974.077 | 1.118
off / best / poor | 3/3 | 489.930 | 1411.275 | 18.252
off / off / best | 3/3 | 521.963 | 1540.658 | 17.131
off / off / off | 3/3 | 8940.378 | 1015.869 | 1.000
off / off / poor | 3/3 | 528.155 | 1411.275 | 16.931
off / poor / best | 3/3 | 493.281 | 1516.658 | 18.128
off / poor / off | 3/3 | 22926.576 | 974.077 | 0.390
off / poor / poor | 3/3 | 494.150 | 1411.275 | 18.094
poor / best / best | 3/3 | 728.259 | 1282.221 | 12.279
poor / best / off | 3/3 | 9041.771 | 992.202 | 0.989
poor / best / poor | 3/3 | 704.943 | 1429.400 | 12.685
poor / joint_best / joint_best | 3/3 | 707.569 | 1429.400 | 12.638
poor / joint_poor / joint_poor | 3/3 | 741.032 | 1534.783 | 12.067
poor / off / best | 3/3 | 754.890 | 1306.221 | 11.843
poor / off / off | 3/3 | 9975.681 | 1033.994 | 0.896
poor / off / poor | 3/3 | 762.184 | 1429.400 | 11.732
poor / poor / best | 3/3 | 726.464 | 1282.221 | 12.309
poor / poor / off | 3/3 | 23967.894 | 992.202 | 0.373
poor / poor / poor | 3/3 | 708.861 | 1429.400 | 12.615

Batch 8, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 524.244 | 1726.456 | 16.026
best / best / off | 3/3 | 7984.581 | 1166.682 | 1.052
best / best / poor | 3/3 | 549.799 | 1981.211 | 15.266
best / joint_best / joint_best | 3/3 | 518.274 | 1981.211 | 16.141
best / joint_poor / joint_poor | 3/3 | 637.721 | 1981.211 | 13.161
best / off / best | 3/3 | 563.012 | 2019.456 | 14.858
best / off / off | 3/3 | 9257.514 | 1470.995 | 0.907
best / off / poor | 3/3 | 565.010 | 2120.222 | 14.809
best / poor / best | 3/3 | 528.004 | 1726.456 | 15.887
best / poor / off | 3/3 | 28122.833 | 1166.682 | 0.299
best / poor / poor | 3/3 | 554.782 | 1981.211 | 15.130
off / best / best | 3/3 | 437.265 | 1656.206 | 19.192
off / best / off | 3/3 | 7150.767 | 1149.104 | 1.173
off / best / poor | 3/3 | 466.241 | 1964.086 | 18.010
off / off / best | 3/3 | 430.290 | 1947.659 | 19.551
off / off / off | 3/3 | 8401.116 | 1452.870 | 1.000
off / off / poor | 3/3 | 433.406 | 2099.347 | 19.401
off / poor / best | 3/3 | 440.892 | 1656.206 | 19.017
off / poor / off | 3/3 | 27224.055 | 1149.104 | 0.308
off / poor / poor | 3/3 | 469.972 | 1964.086 | 17.848
poor / best / best | 3/3 | 522.468 | 1671.714 | 16.102
poor / best / off | 3/3 | 7963.886 | 1166.682 | 1.055
poor / best / poor | 3/3 | 549.531 | 1981.211 | 15.288
poor / joint_best / joint_best | 3/3 | 518.411 | 1981.211 | 16.136
poor / joint_poor / joint_poor | 3/3 | 637.194 | 1981.211 | 13.185
poor / off / best | 3/3 | 561.603 | 1964.440 | 14.903
poor / off / off | 3/3 | 9256.839 | 1470.995 | 0.908
poor / off / poor | 3/3 | 564.825 | 2120.222 | 14.810
poor / poor / best | 3/3 | 524.026 | 1671.714 | 16.015
poor / poor / off | 3/3 | 28091.570 | 1166.682 | 0.299
poor / poor / poor | 3/3 | 553.694 | 1981.211 | 15.194

Batch 8, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 839.150 | 1726.458 | 20.381
best / best / off | 3/3 | 16259.822 | 1182.084 | 1.052
best / best / poor | 3/3 | 869.207 | 1981.213 | 19.672
best / joint_best / joint_best | 3/3 | 814.688 | 1981.213 | 20.993
best / joint_poor / joint_poor | 3/3 | 1027.173 | 1981.213 | 16.650
best / off / best | 3/3 | 885.304 | 2019.458 | 19.314
best / off / off | 3/3 | 18826.383 | 1519.033 | 0.908
best / off / poor | 3/3 | 890.443 | 2120.224 | 19.207
best / poor / best | 3/3 | 835.569 | 1726.458 | 20.468
best / poor / off | 3/3 | 57735.381 | 1182.084 | 0.296
best / poor / poor | 3/3 | 876.815 | 1981.213 | 19.501
off / best / best | 3/3 | 670.517 | 1674.021 | 25.501
off / best / off | 3/3 | 14578.435 | 1164.089 | 1.173
off / best / poor | 3/3 | 672.936 | 1710.583 | 25.409
off / off / best | 3/3 | 640.505 | 1965.021 | 26.696
off / off / off | 3/3 | 17098.959 | 1500.908 | 1.000
off / off / poor | 3/3 | 643.255 | 2001.583 | 26.582
off / poor / best | 3/3 | 677.854 | 1674.021 | 25.216
off / poor / off | 3/3 | 56040.546 | 1164.089 | 0.305
off / poor / poor | 3/3 | 680.195 | 1710.583 | 25.138
poor / best / best | 3/3 | 834.796 | 1689.896 | 20.484
poor / best / off | 3/3 | 16254.277 | 1182.084 | 1.051
poor / best / poor | 3/3 | 871.658 | 1981.213 | 19.621
poor / joint_best / joint_best | 3/3 | 815.469 | 1981.213 | 20.968
poor / joint_poor / joint_poor | 3/3 | 1027.454 | 1981.213 | 16.646
poor / off / best | 3/3 | 882.353 | 1982.896 | 19.383
poor / off / off | 3/3 | 18833.499 | 1519.033 | 0.907
poor / off / poor | 3/3 | 888.441 | 2120.224 | 19.246
poor / poor / best | 3/3 | 835.016 | 1689.896 | 20.482
poor / poor / off | 3/3 | 57691.752 | 1182.084 | 0.296
poor / poor / poor | 3/3 | 878.618 | 1981.213 | 19.435

## Source and provenance
Study: 20261116_ax_reference_v1
Source and dataset hashes: ../SNAPSHOT_SHA256.json; frozen plans include prior selection/trial hashes.
Raw timings, numerical errors and dtype audits: calibration-*.json and confirmation-*.json.
Natural-task outputs: quality-*.json. Training and checkpoint hashes: training.json.
No test score is used to select configurations. Diagnostic results are retained.
