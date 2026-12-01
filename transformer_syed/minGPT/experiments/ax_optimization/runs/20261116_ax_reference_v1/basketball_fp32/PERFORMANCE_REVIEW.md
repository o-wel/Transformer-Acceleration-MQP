# Ax optimization: basketball / fp32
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
off: {"batch": 4, "dropout": 0.05, "length": 128, "lr": 0.0001, "method": "full", "microbatch": 4, "rank": 32, "scale": 2.0, "targets": "all", "weight_decay": 0.01}
best: {"batch": 4, "dropout": 0.04114217087360278, "length": 128, "lr": 0.0003674601086786985, "method": "lora", "microbatch": 4, "rank": 32, "scale": 1.0, "targets": "all", "weight_decay": 0.0}
poor: {"batch": 16, "dropout": 0.1, "length": 128, "lr": 0.0003042306280483852, "method": "lora", "microbatch": 8, "rank": 16, "scale": 2.0, "targets": "all", "weight_decay": 0.1}

## Coverage
{"actual": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "ax_full_attempts": 25, "ax_screen_attempts": 90, "confirmation_status": {"ok": 2226, "parity_failed": 6}, "expected": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "numerical_audit_passed": true, "quality_gate_passing_states": 31, "repetitions_ok": true, "status": "COMPLETE"}

## Quality acceptance by state
{"attention": "off", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 3.2065636215716786e-08, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 3.2065636215716786e-08, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 3.2065636215716786e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 2.9485929822770096e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 2.9485929822770096e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 2.9485929822770096e-08, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 4.8345211958733536e-08, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 4.8345211958733536e-08, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 4.8345211958733536e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 5.152556428050792e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 5.152556428050792e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 5.152556428050792e-08, "paired_seeds": 3, "passed": true}
{"attention": "joint_best", "cache": "joint_best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 4.8345211958733536e-08, "paired_seeds": 3, "passed": true}
{"attention": "joint_poor", "cache": "joint_poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 3.7674283595579006e-08, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.8737867382712103e-08, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.8737867382712103e-08, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.8737867382712103e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 5.4016709327697754e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 5.4016709327697754e-08, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 5.4016709327697754e-08, "paired_seeds": 3, "passed": true}
{"attention": "joint_best", "cache": "joint_best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 1.8737867382712103e-08, "paired_seeds": 3, "passed": true}
{"attention": "joint_poor", "cache": "joint_poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 4.453778815194376e-08, "paired_seeds": 3, "passed": true}

## Detailed coverage and descriptive measurements
# Optimization matrix: basketball / fp32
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

Coverage: {"actual": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "confirmation_status": {"ok": 2226, "parity_failed": 6}, "expected": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "repetitions_ok": true, "status": "COMPLETE"}

## Task quality by state (mean across available seeds)

LoRA / Attention / Cache | seeds | metrics
best / best / best | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
best / best / off | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
best / best / poor | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
best / joint_best / joint_best | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
best / joint_poor / joint_poor | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
best / off / best | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
best / off / off | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
best / off / poor | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
best / poor / best | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
best / poor / off | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
best / poor / poor | 3/3 | primary_correct=0.89444, score_numbers_correct=0.99722, fields_correct=0.89444, reference_exact=0.89444
off / best / best | 3/3 | primary_correct=0.24444, score_numbers_correct=0.99722, fields_correct=0.24167, reference_exact=0.16389
off / best / off | 3/3 | primary_correct=0.24444, score_numbers_correct=0.99722, fields_correct=0.24167, reference_exact=0.16389
off / best / poor | 3/3 | primary_correct=0.24444, score_numbers_correct=0.99722, fields_correct=0.24167, reference_exact=0.16389
off / off / best | 3/3 | primary_correct=0.24444, score_numbers_correct=0.99722, fields_correct=0.24167, reference_exact=0.16389
off / off / off | 3/3 | primary_correct=0.24444, score_numbers_correct=0.99722, fields_correct=0.24167, reference_exact=0.16389
off / off / poor | 3/3 | primary_correct=0.24444, score_numbers_correct=0.99722, fields_correct=0.24167, reference_exact=0.16389
off / poor / best | 3/3 | primary_correct=0.24444, score_numbers_correct=0.99722, fields_correct=0.24167, reference_exact=0.16389
off / poor / off | 3/3 | primary_correct=0.24444, score_numbers_correct=0.99722, fields_correct=0.24167, reference_exact=0.16389
off / poor / poor | 3/3 | primary_correct=0.24444, score_numbers_correct=0.99722, fields_correct=0.24167, reference_exact=0.16389
poor / best / best | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889
poor / best / off | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889
poor / best / poor | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889
poor / joint_best / joint_best | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889
poor / joint_poor / joint_poor | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889
poor / off / best | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889
poor / off / off | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889
poor / off / poor | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889
poor / poor / best | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889
poor / poor / off | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889
poor / poor / poor | 3/3 | primary_correct=0.53889, score_numbers_correct=0.99722, fields_correct=0.53889, reference_exact=0.53889

## Confirmation by workload

Latency and peak memory are medians across seed medians. Speed ratio uses the all-off control.
Each row reports passing seeds; partial passing coverage cannot support a blanket speed claim.

Batch 1, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 315.169 | 776.786 | 0.641
best / best / off | 3/3 | 306.042 | 705.976 | 0.660
best / best / poor | 3/3 | 302.864 | 710.905 | 0.667
best / joint_best / joint_best | 3/3 | 302.605 | 710.905 | 0.667
best / joint_poor / joint_poor | 3/3 | 313.426 | 708.215 | 0.644
best / off / best | 3/3 | 326.631 | 776.786 | 0.618
best / off / off | 3/3 | 319.892 | 705.976 | 0.631
best / off / poor | 3/3 | 326.711 | 710.905 | 0.618
best / poor / best | 3/3 | 314.604 | 776.786 | 0.642
best / poor / off | 3/3 | 305.853 | 705.976 | 0.660
best / poor / poor | 3/3 | 301.719 | 710.905 | 0.669
off / best / best | 3/3 | 185.753 | 692.405 | 1.106
off / best / off | 3/3 | 188.066 | 687.476 | 1.082
off / best / poor | 3/3 | 197.715 | 757.286 | 1.037
off / off / best | 3/3 | 210.854 | 692.405 | 0.975
off / off / off | 3/3 | 205.480 | 687.476 | 1.000
off / off / poor | 3/3 | 210.260 | 757.286 | 0.974
off / poor / best | 3/3 | 185.502 | 692.405 | 1.109
off / poor / off | 3/3 | 190.474 | 687.476 | 1.062
off / poor / poor | 3/3 | 198.168 | 757.286 | 1.038
poor / best / best | 3/3 | 318.677 | 767.786 | 0.634
poor / best / off | 3/3 | 308.752 | 696.976 | 0.654
poor / best / poor | 3/3 | 305.624 | 701.905 | 0.661
poor / joint_best / joint_best | 3/3 | 305.679 | 701.905 | 0.661
poor / joint_poor / joint_poor | 3/3 | 318.782 | 699.215 | 0.633
poor / off / best | 3/3 | 329.706 | 767.786 | 0.612
poor / off / off | 3/3 | 322.807 | 696.976 | 0.625
poor / off / poor | 3/3 | 328.541 | 701.905 | 0.615
poor / poor / best | 3/3 | 319.297 | 767.786 | 0.632
poor / poor / off | 3/3 | 308.591 | 696.976 | 0.654
poor / poor / poor | 3/3 | 305.469 | 701.905 | 0.661

Batch 1, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 601.242 | 715.406 | 0.668
best / best / off | 3/3 | 609.689 | 711.587 | 0.659
best / best / poor | 3/3 | 625.416 | 776.786 | 0.642
best / joint_best / joint_best | 3/3 | 601.007 | 715.406 | 0.668
best / joint_poor / joint_poor | 3/3 | 622.464 | 710.466 | 0.645
best / off / best | 3/3 | 649.077 | 715.406 | 0.619
best / off / off | 3/3 | 638.179 | 711.587 | 0.629
best / off / poor | 3/3 | 648.355 | 776.786 | 0.619
best / poor / best | 3/3 | 601.423 | 715.406 | 0.668
best / poor / off | 3/3 | 654.116 | 711.587 | 0.614
best / poor / poor | 3/3 | 624.216 | 776.786 | 0.643
off / best / best | 3/3 | 391.665 | 757.286 | 1.045
off / best / off | 3/3 | 378.435 | 692.837 | 1.078
off / best / poor | 3/3 | 368.038 | 696.906 | 1.115
off / off / best | 3/3 | 415.890 | 757.286 | 0.980
off / off / off | 3/3 | 408.746 | 692.837 | 1.000
off / off / poor | 3/3 | 419.274 | 696.906 | 0.978
off / poor / best | 3/3 | 388.852 | 757.286 | 1.044
off / poor / off | 3/3 | 484.904 | 692.837 | 0.843
off / poor / poor | 3/3 | 368.290 | 696.906 | 1.110
poor / best / best | 3/3 | 634.217 | 701.466 | 0.633
poor / best / off | 3/3 | 616.961 | 702.587 | 0.651
poor / best / poor | 3/3 | 632.775 | 767.786 | 0.635
poor / joint_best / joint_best | 3/3 | 608.806 | 706.406 | 0.660
poor / joint_poor / joint_poor | 3/3 | 635.473 | 701.466 | 0.632
poor / off / best | 3/3 | 654.708 | 701.466 | 0.613
poor / off / off | 3/3 | 642.872 | 702.587 | 0.625
poor / off / poor | 3/3 | 657.124 | 767.786 | 0.611
poor / poor / best | 3/3 | 634.988 | 701.466 | 0.632
poor / poor / off | 3/3 | 656.549 | 702.587 | 0.612
poor / poor / poor | 3/3 | 632.936 | 767.786 | 0.634

Batch 1, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 312.811 | 784.975 | 0.695
best / best / off | 3/3 | 305.397 | 712.714 | 0.712
best / best / poor | 3/3 | 302.679 | 735.314 | 0.719
best / joint_best / joint_best | 3/3 | 304.008 | 735.314 | 0.715
best / joint_poor / joint_poor | 3/3 | 313.806 | 723.155 | 0.693
best / off / best | 3/3 | 326.704 | 784.975 | 0.666
best / off / off | 3/3 | 319.390 | 712.714 | 0.681
best / off / poor | 3/3 | 326.099 | 735.314 | 0.667
best / poor / best | 3/3 | 312.452 | 784.975 | 0.696
best / poor / off | 3/3 | 584.685 | 712.714 | 0.372
best / poor / poor | 3/3 | 302.791 | 735.314 | 0.718
off / best / best | 3/3 | 197.342 | 765.225 | 1.103
off / best / off | 3/3 | 229.365 | 694.214 | 0.949
off / best / poor | 3/3 | 186.779 | 715.564 | 1.165
off / off / best | 3/3 | 209.682 | 765.225 | 1.038
off / off / off | 3/3 | 217.611 | 694.214 | 1.000
off / off / poor | 3/3 | 212.626 | 715.564 | 1.023
off / poor / best | 3/3 | 196.824 | 765.225 | 1.106
off / poor / off | 3/3 | 535.805 | 694.214 | 0.406
off / poor / poor | 3/3 | 187.440 | 715.564 | 1.161
poor / best / best | 3/3 | 315.183 | 775.975 | 0.690
poor / best / off | 3/3 | 304.992 | 703.714 | 0.713
poor / best / poor | 3/3 | 317.016 | 714.155 | 0.686
poor / joint_best / joint_best | 3/3 | 306.257 | 726.314 | 0.710
poor / joint_poor / joint_poor | 3/3 | 316.443 | 714.155 | 0.687
poor / off / best | 3/3 | 329.698 | 775.975 | 0.660
poor / off / off | 3/3 | 319.677 | 703.714 | 0.680
poor / off / poor | 3/3 | 330.396 | 714.155 | 0.658
poor / poor / best | 3/3 | 316.460 | 775.975 | 0.687
poor / poor / off | 3/3 | 594.569 | 703.714 | 0.366
poor / poor / poor | 3/3 | 317.100 | 714.155 | 0.686

Batch 1, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 625.616 | 725.405 | 0.714
best / best / off | 3/3 | 610.937 | 714.515 | 0.731
best / best / poor | 3/3 | 602.774 | 735.314 | 0.741
best / joint_best / joint_best | 3/3 | 601.839 | 735.314 | 0.742
best / joint_poor / joint_poor | 3/3 | 624.667 | 725.405 | 0.715
best / off / best | 3/3 | 647.880 | 725.405 | 0.689
best / off / off | 3/3 | 637.667 | 714.515 | 0.701
best / off / poor | 3/3 | 648.395 | 735.314 | 0.689
best / poor / best | 3/3 | 625.080 | 725.405 | 0.715
best / poor / off | 3/3 | 1288.583 | 714.515 | 0.346
best / poor / poor | 3/3 | 602.285 | 735.314 | 0.742
off / best / best | 3/3 | 389.891 | 765.225 | 1.143
off / best / off | 3/3 | 477.828 | 695.729 | 0.933
off / best / poor | 3/3 | 369.814 | 715.564 | 1.205
off / off / best | 3/3 | 417.546 | 765.225 | 1.067
off / off / off | 3/3 | 445.986 | 695.729 | 1.000
off / off / poor | 3/3 | 419.139 | 715.564 | 1.063
off / poor / best | 3/3 | 387.872 | 765.225 | 1.149
off / poor / off | 3/3 | 1192.086 | 695.729 | 0.375
off / poor / poor | 3/3 | 369.211 | 715.564 | 1.208
poor / best / best | 3/3 | 603.636 | 726.314 | 0.740
poor / best / off | 3/3 | 608.653 | 705.515 | 0.734
poor / best / poor | 3/3 | 624.598 | 716.405 | 0.715
poor / joint_best / joint_best | 3/3 | 607.501 | 726.314 | 0.735
poor / joint_poor / joint_poor | 3/3 | 625.392 | 716.405 | 0.714
poor / off / best | 3/3 | 648.949 | 726.314 | 0.688
poor / off / off | 3/3 | 638.537 | 705.515 | 0.700
poor / off / poor | 3/3 | 649.898 | 716.405 | 0.687
poor / poor / best | 3/3 | 603.851 | 726.314 | 0.740
poor / poor / off | 3/3 | 1300.144 | 705.515 | 0.343
poor / poor / poor | 3/3 | 630.885 | 716.405 | 0.708

Batch 1, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 304.083 | 801.264 | 1.994
best / best / off | 3/3 | 833.814 | 740.931 | 0.721
best / best / poor | 3/3 | 316.696 | 811.234 | 1.915
best / joint_best / joint_best | 3/3 | 303.971 | 801.264 | 1.995
best / joint_poor / joint_poor | 3/3 | 318.235 | 811.234 | 1.903
best / off / best | 3/3 | 327.246 | 799.773 | 1.853
best / off / off | 3/3 | 680.287 | 742.482 | 0.886
best / off / poor | 3/3 | 328.437 | 813.234 | 1.847
best / poor / best | 3/3 | 303.973 | 801.264 | 1.995
best / poor / off | 3/3 | 3562.726 | 740.931 | 0.169
best / poor / poor | 3/3 | 316.631 | 811.234 | 1.915
off / best / best | 3/3 | 193.781 | 758.846 | 3.095
off / best / off | 3/3 | 753.327 | 721.544 | 0.798
off / best / poor | 3/3 | 195.295 | 790.984 | 3.071
off / off / best | 3/3 | 206.055 | 762.551 | 2.911
off / off / off | 3/3 | 600.790 | 724.234 | 1.000
off / off / poor | 3/3 | 207.577 | 793.484 | 2.890
off / poor / best | 3/3 | 195.279 | 758.846 | 3.072
off / poor / off | 3/3 | 3487.573 | 721.544 | 0.173
off / poor / poor | 3/3 | 195.933 | 790.984 | 3.066
poor / best / best | 3/3 | 303.120 | 792.264 | 2.001
poor / best / off | 3/3 | 825.786 | 731.931 | 0.728
poor / best / poor | 3/3 | 315.451 | 770.404 | 1.923
poor / joint_best / joint_best | 3/3 | 303.135 | 792.264 | 2.001
poor / joint_poor / joint_poor | 3/3 | 317.128 | 802.234 | 1.912
poor / off / best | 3/3 | 326.218 | 790.773 | 1.859
poor / off / off | 3/3 | 670.463 | 733.482 | 0.897
poor / off / poor | 3/3 | 327.365 | 773.358 | 1.853
poor / poor / best | 3/3 | 302.991 | 792.264 | 2.002
poor / poor / off | 3/3 | 3555.270 | 731.931 | 0.169
poor / poor / poor | 3/3 | 315.334 | 770.404 | 1.923

Batch 1, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 604.529 | 801.264 | 2.062
best / best / off | 3/3 | 1710.456 | 741.146 | 0.729
best / best / poor | 3/3 | 631.059 | 781.097 | 1.975
best / joint_best / joint_best | 3/3 | 604.131 | 801.264 | 2.063
best / joint_poor / joint_poor | 3/3 | 631.271 | 811.234 | 1.975
best / off / best | 3/3 | 651.579 | 799.773 | 1.913
best / off / off | 3/3 | 1398.825 | 746.435 | 0.886
best / off / poor | 3/3 | 654.769 | 784.151 | 1.904
best / poor / best | 3/3 | 603.463 | 801.264 | 2.066
best / poor / off | 3/3 | 7468.440 | 741.146 | 0.167
best / poor / poor | 3/3 | 628.928 | 781.097 | 1.982
off / best / best | 3/3 | 362.324 | 780.389 | 3.411
off / best / off | 3/3 | 1547.384 | 722.134 | 0.804
off / best / poor | 3/3 | 389.715 | 790.984 | 3.186
off / off / best | 3/3 | 415.073 | 778.916 | 2.985
off / off / off | 3/3 | 1246.559 | 728.550 | 1.000
off / off / poor | 3/3 | 412.756 | 793.484 | 3.004
off / poor / best | 3/3 | 362.431 | 780.389 | 3.417
off / poor / off | 3/3 | 7321.318 | 722.134 | 0.170
off / poor / poor | 3/3 | 390.158 | 790.984 | 3.195
poor / best / best | 3/3 | 602.148 | 792.264 | 2.070
poor / best / off | 3/3 | 1691.806 | 732.146 | 0.734
poor / best / poor | 3/3 | 630.386 | 802.234 | 1.978
poor / joint_best / joint_best | 3/3 | 600.889 | 792.264 | 2.075
poor / joint_poor / joint_poor | 3/3 | 630.423 | 802.234 | 1.975
poor / off / best | 3/3 | 648.454 | 790.773 | 1.922
poor / off / off | 3/3 | 1380.640 | 737.435 | 0.898
poor / off / poor | 3/3 | 650.151 | 804.234 | 1.917
poor / poor / best | 3/3 | 602.898 | 792.264 | 2.068
poor / poor / off | 3/3 | 7455.337 | 732.146 | 0.167
poor / poor / poor | 3/3 | 629.315 | 802.234 | 1.981

Batch 1, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 336.319 | 832.368 | 3.420
best / best / off | 3/3 | 1714.866 | 762.680 | 0.672
best / best / poor | 3/3 | 325.347 | 859.707 | 3.551
best / joint_best / joint_best | 3/3 | 325.044 | 859.707 | 3.554
best / joint_poor / joint_poor | 3/3 | 359.492 | 832.368 | 3.208
best / off / best | 3/3 | 335.019 | 868.493 | 3.448
best / off / off | 3/3 | 1271.214 | 801.773 | 0.907
best / off / poor | 3/3 | 333.825 | 881.008 | 3.460
best / poor / best | 3/3 | 339.624 | 832.368 | 3.392
best / poor / off | 3/3 | 9302.652 | 762.680 | 0.124
best / poor / poor | 3/3 | 328.139 | 859.707 | 3.520
off / best / best | 3/3 | 199.595 | 841.207 | 5.771
off / best / off | 3/3 | 1598.627 | 743.190 | 0.721
off / best / poor | 3/3 | 212.539 | 806.172 | 5.420
off / off / best | 3/3 | 212.773 | 862.508 | 5.429
off / off / off | 3/3 | 1153.754 | 784.262 | 1.000
off / off / poor | 3/3 | 211.999 | 843.537 | 5.435
off / poor / best | 3/3 | 202.190 | 841.207 | 5.678
off / poor / off | 3/3 | 9183.144 | 743.190 | 0.126
off / poor / poor | 3/3 | 215.180 | 806.172 | 5.355
poor / best / best | 3/3 | 336.800 | 815.672 | 3.423
poor / best / off | 3/3 | 1705.535 | 753.680 | 0.676
poor / best / poor | 3/3 | 324.951 | 850.707 | 3.555
poor / joint_best / joint_best | 3/3 | 325.116 | 850.707 | 3.553
poor / joint_poor / joint_poor | 3/3 | 359.650 | 823.368 | 3.210
poor / off / best | 3/3 | 332.084 | 853.127 | 3.479
poor / off / off | 3/3 | 1257.820 | 792.773 | 0.916
poor / off / poor | 3/3 | 333.250 | 872.008 | 3.466
poor / poor / best | 3/3 | 339.442 | 815.672 | 3.403
poor / poor / off | 3/3 | 9294.779 | 753.680 | 0.124
poor / poor / poor | 3/3 | 327.348 | 850.707 | 3.529

Batch 1, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 624.490 | 859.707 | 3.762
best / best / off | 3/3 | 3497.544 | 766.371 | 0.671
best / best / poor | 3/3 | 650.616 | 832.368 | 3.607
best / joint_best / joint_best | 3/3 | 625.209 | 859.707 | 3.770
best / joint_poor / joint_poor | 3/3 | 673.322 | 832.368 | 3.486
best / off / best | 3/3 | 662.312 | 881.008 | 3.559
best / off / off | 3/3 | 2576.991 | 806.687 | 0.909
best / off / poor | 3/3 | 665.922 | 868.493 | 3.540
best / poor / best | 3/3 | 627.500 | 859.707 | 3.749
best / poor / off | 3/3 | 19179.185 | 766.371 | 0.122
best / poor / poor | 3/3 | 653.987 | 832.368 | 3.589
off / best / best | 3/3 | 376.182 | 841.207 | 6.265
off / best / off | 3/3 | 3263.632 | 748.937 | 0.719
off / best / poor | 3/3 | 403.004 | 812.356 | 5.827
off / off / best | 3/3 | 415.779 | 862.508 | 5.669
off / off / off | 3/3 | 2345.619 | 788.824 | 1.000
off / off / poor | 3/3 | 416.996 | 845.315 | 5.648
off / poor / best | 3/3 | 379.271 | 841.207 | 6.209
off / poor / off | 3/3 | 18936.519 | 748.937 | 0.124
off / poor / poor | 3/3 | 405.539 | 812.356 | 5.742
poor / best / best | 3/3 | 623.129 | 850.707 | 3.774
poor / best / off | 3/3 | 3484.753 | 757.371 | 0.673
poor / best / poor | 3/3 | 649.948 | 823.368 | 3.610
poor / joint_best / joint_best | 3/3 | 624.276 | 850.707 | 3.773
poor / joint_poor / joint_poor | 3/3 | 672.015 | 818.809 | 3.484
poor / off / best | 3/3 | 657.831 | 872.008 | 3.584
poor / off / off | 3/3 | 2553.229 | 797.687 | 0.918
poor / off / poor | 3/3 | 662.261 | 859.493 | 3.560
poor / poor / best | 3/3 | 627.059 | 850.707 | 3.759
poor / poor / off | 3/3 | 19168.577 | 757.371 | 0.123
poor / poor / poor | 3/3 | 653.378 | 823.368 | 3.589

Batch 4, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 313.874 | 1000.844 | 0.734
best / best / off | 3/3 | 311.118 | 719.333 | 0.741
best / best / poor | 3/3 | 310.031 | 739.594 | 0.743
best / joint_best / joint_best | 3/3 | 309.604 | 739.594 | 0.744
best / joint_poor / joint_poor | 3/3 | 314.045 | 730.563 | 0.734
best / off / best | 3/3 | 324.540 | 1000.844 | 0.710
best / off / off | 3/3 | 332.414 | 719.333 | 0.693
best / off / poor | 3/3 | 330.658 | 739.594 | 0.702
best / poor / best | 3/3 | 313.736 | 1000.844 | 0.735
best / poor / off | 3/3 | 369.152 | 719.333 | 0.627
best / poor / poor | 3/3 | 309.197 | 739.594 | 0.745
off / best / best | 3/3 | 199.290 | 711.813 | 1.156
off / best / off | 3/3 | 224.339 | 700.896 | 1.032
off / best / poor | 3/3 | 192.903 | 721.094 | 1.195
off / off / best | 3/3 | 211.616 | 711.813 | 1.089
off / off / off | 3/3 | 231.346 | 700.896 | 1.000
off / off / poor | 3/3 | 217.330 | 721.094 | 1.060
off / poor / best | 3/3 | 199.434 | 711.813 | 1.156
off / poor / off | 3/3 | 317.750 | 700.896 | 0.728
off / poor / poor | 3/3 | 190.848 | 721.094 | 1.208
poor / best / best | 3/3 | 317.012 | 991.844 | 0.727
poor / best / off | 3/3 | 308.124 | 710.333 | 0.748
poor / best / poor | 3/3 | 313.289 | 730.594 | 0.736
poor / joint_best / joint_best | 3/3 | 313.341 | 730.594 | 0.735
poor / joint_poor / joint_poor | 3/3 | 318.304 | 721.563 | 0.724
poor / off / best | 3/3 | 329.452 | 991.844 | 0.700
poor / off / off | 3/3 | 328.850 | 710.333 | 0.701
poor / off / poor | 3/3 | 333.202 | 730.594 | 0.692
poor / poor / best | 3/3 | 317.591 | 991.844 | 0.726
poor / poor / off | 3/3 | 369.056 | 710.333 | 0.627
poor / poor / poor | 3/3 | 313.513 | 730.594 | 0.735

Batch 4, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 626.084 | 1000.845 | 0.902
best / best / off | 3/3 | 693.516 | 731.738 | 0.814
best / best / poor | 3/3 | 612.559 | 771.491 | 0.922
best / joint_best / joint_best | 3/3 | 610.505 | 771.491 | 0.925
best / joint_poor / joint_poor | 3/3 | 627.769 | 748.548 | 0.900
best / off / best | 3/3 | 650.962 | 1000.845 | 0.868
best / off / off | 3/3 | 724.635 | 731.738 | 0.779
best / off / poor | 3/3 | 657.052 | 771.491 | 0.859
best / poor / best | 3/3 | 624.451 | 1000.845 | 0.904
best / poor / off | 3/3 | 929.589 | 731.738 | 0.607
best / poor / poor | 3/3 | 609.222 | 771.491 | 0.923
off / best / best | 3/3 | 393.887 | 982.095 | 1.434
off / best / off | 3/3 | 551.929 | 712.988 | 1.023
off / best / poor | 3/3 | 379.952 | 752.538 | 1.486
off / off / best | 3/3 | 419.650 | 982.095 | 1.346
off / off / off | 3/3 | 564.712 | 712.988 | 1.000
off / off / poor | 3/3 | 429.711 | 752.538 | 1.314
off / poor / best | 3/3 | 393.798 | 982.095 | 1.434
off / poor / off | 3/3 | 819.510 | 712.988 | 0.690
off / poor / poor | 3/3 | 378.268 | 752.538 | 1.493
poor / best / best | 3/3 | 631.137 | 739.548 | 0.895
poor / best / off | 3/3 | 687.381 | 722.738 | 0.823
poor / best / poor | 3/3 | 619.627 | 762.491 | 0.911
poor / joint_best / joint_best | 3/3 | 618.537 | 762.491 | 0.913
poor / joint_poor / joint_poor | 3/3 | 633.678 | 991.845 | 0.891
poor / off / best | 3/3 | 656.156 | 739.548 | 0.861
poor / off / off | 3/3 | 717.973 | 722.738 | 0.787
poor / off / poor | 3/3 | 663.211 | 762.491 | 0.851
poor / poor / best | 3/3 | 631.265 | 739.548 | 0.895
poor / poor / off | 3/3 | 924.860 | 722.738 | 0.611
poor / poor / poor | 3/3 | 618.350 | 762.491 | 0.913

Batch 4, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 313.654 | 1026.257 | 1.778
best / best / off | 3/3 | 615.941 | 743.933 | 0.905
best / best / poor | 3/3 | 304.539 | 803.618 | 1.831
best / joint_best / joint_best | 3/3 | 305.383 | 803.618 | 1.826
best / joint_poor / joint_poor | 3/3 | 314.988 | 1026.257 | 1.771
best / off / best | 3/3 | 325.035 | 1026.257 | 1.716
best / off / off | 3/3 | 638.911 | 743.933 | 0.871
best / off / poor | 3/3 | 327.663 | 803.618 | 1.702
best / poor / best | 3/3 | 313.357 | 1026.257 | 1.780
best / poor / off | 3/3 | 1026.767 | 743.933 | 0.543
best / poor / poor | 3/3 | 304.999 | 803.618 | 1.829
off / best / best | 3/3 | 197.587 | 1006.507 | 2.823
off / best / off | 3/3 | 532.586 | 725.433 | 1.049
off / best / poor | 3/3 | 188.345 | 782.743 | 2.961
off / off / best | 3/3 | 210.405 | 1006.507 | 2.651
off / off / off | 3/3 | 557.709 | 725.433 | 1.000
off / off / poor | 3/3 | 212.617 | 782.743 | 2.623
off / poor / best | 3/3 | 198.107 | 1006.507 | 2.815
off / poor / off | 3/3 | 941.519 | 725.433 | 0.592
off / poor / poor | 3/3 | 188.064 | 782.743 | 2.966
poor / best / best | 3/3 | 316.174 | 1017.257 | 1.764
poor / best / off | 3/3 | 610.131 | 734.933 | 0.915
poor / best / poor | 3/3 | 308.654 | 794.618 | 1.807
poor / joint_best / joint_best | 3/3 | 308.336 | 794.618 | 1.809
poor / joint_poor / joint_poor | 3/3 | 317.608 | 774.835 | 1.756
poor / off / best | 3/3 | 326.722 | 1017.257 | 1.707
poor / off / off | 3/3 | 631.357 | 734.933 | 0.882
poor / off / poor | 3/3 | 328.982 | 794.618 | 1.695
poor / poor / best | 3/3 | 315.816 | 1017.257 | 1.766
poor / poor / off | 3/3 | 1017.248 | 734.933 | 0.548
poor / poor / poor | 3/3 | 307.900 | 794.618 | 1.811

Batch 4, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 624.580 | 1026.258 | 1.986
best / best / off | 3/3 | 1358.387 | 751.505 | 0.911
best / best / poor | 3/3 | 605.127 | 811.933 | 2.050
best / joint_best / joint_best | 3/3 | 603.380 | 811.933 | 2.056
best / joint_poor / joint_poor | 3/3 | 625.365 | 792.188 | 1.984
best / off / best | 3/3 | 645.569 | 1026.258 | 1.922
best / off / off | 3/3 | 1406.255 | 751.505 | 0.875
best / off / poor | 3/3 | 648.533 | 811.933 | 1.913
best / poor / best | 3/3 | 623.792 | 1026.258 | 1.989
best / poor / off | 3/3 | 2310.344 | 751.505 | 0.537
best / poor / poor | 3/3 | 604.926 | 811.933 | 2.051
off / best / best | 3/3 | 388.301 | 772.887 | 3.195
off / best / off | 3/3 | 1186.444 | 733.403 | 1.044
off / best / poor | 3/3 | 369.473 | 793.921 | 3.348
off / off / best | 3/3 | 418.951 | 772.887 | 2.961
off / off / off | 3/3 | 1240.501 | 733.403 | 1.000
off / off / poor | 3/3 | 421.666 | 793.921 | 2.942
off / poor / best | 3/3 | 391.564 | 772.887 | 3.168
off / poor / off | 3/3 | 2128.379 | 733.403 | 0.583
off / poor / poor | 3/3 | 371.291 | 793.921 | 3.341
poor / best / best | 3/3 | 631.068 | 1017.258 | 1.966
poor / best / off | 3/3 | 1338.976 | 742.505 | 0.923
poor / best / poor | 3/3 | 611.460 | 802.933 | 2.029
poor / joint_best / joint_best | 3/3 | 611.209 | 802.933 | 2.030
poor / joint_poor / joint_poor | 3/3 | 631.248 | 783.188 | 1.965
poor / off / best | 3/3 | 653.323 | 1017.258 | 1.899
poor / off / off | 3/3 | 1388.098 | 742.505 | 0.886
poor / off / poor | 3/3 | 655.762 | 802.933 | 1.892
poor / poor / best | 3/3 | 630.518 | 1017.258 | 1.967
poor / poor / off | 3/3 | 2288.704 | 742.505 | 0.542
poor / poor / poor | 3/3 | 609.822 | 802.933 | 2.034

Batch 4, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 350.899 | 984.264 | 6.548
best / best / off | 3/3 | 2317.732 | 842.146 | 0.984
best / best / poor | 3/3 | 343.741 | 1065.751 | 6.685
best / joint_best / joint_best | 3/3 | 343.972 | 1065.751 | 6.680
best / joint_poor / joint_poor | 3/3 | 358.227 | 1119.908 | 6.414
best / off / best | 3/3 | 366.841 | 995.264 | 6.264
best / off / off | 3/3 | 2552.103 | 852.790 | 0.900
best / off / poor | 3/3 | 370.128 | 1065.751 | 6.208
best / poor / best | 3/3 | 351.881 | 984.264 | 6.530
best / poor / off | 3/3 | 6041.606 | 842.146 | 0.380
best / poor / poor | 3/3 | 343.304 | 1065.751 | 6.693
off / best / best | 3/3 | 231.346 | 965.674 | 9.932
off / best / off | 3/3 | 2068.398 | 822.759 | 1.107
off / best / poor | 3/3 | 222.682 | 1046.263 | 10.319
off / off / best | 3/3 | 246.397 | 977.674 | 9.326
off / off / off | 3/3 | 2297.789 | 835.224 | 1.000
off / off / poor | 3/3 | 249.699 | 1046.263 | 9.202
off / poor / best | 3/3 | 231.906 | 965.674 | 9.908
off / poor / off | 3/3 | 5753.675 | 822.759 | 0.398
off / poor / poor | 3/3 | 223.321 | 1046.263 | 10.289
poor / best / best | 3/3 | 356.714 | 1110.908 | 6.442
poor / best / off | 3/3 | 2297.725 | 833.146 | 0.994
poor / best / poor | 3/3 | 346.612 | 1056.751 | 6.629
poor / joint_best / joint_best | 3/3 | 346.539 | 1056.751 | 6.631
poor / joint_poor / joint_poor | 3/3 | 363.056 | 1110.908 | 6.329
poor / off / best | 3/3 | 368.888 | 1121.908 | 6.229
poor / off / off | 3/3 | 2531.873 | 843.790 | 0.908
poor / off / poor | 3/3 | 373.298 | 1056.751 | 6.155
poor / poor / best | 3/3 | 357.656 | 1110.908 | 6.425
poor / poor / off | 3/3 | 6017.157 | 833.146 | 0.381
poor / poor / poor | 3/3 | 347.058 | 1056.751 | 6.621

Batch 4, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 662.208 | 993.628 | 7.123
best / best / off | 3/3 | 4766.433 | 847.460 | 0.990
best / best / poor | 3/3 | 640.702 | 1065.752 | 7.362
best / joint_best / joint_best | 3/3 | 639.889 | 1065.752 | 7.372
best / joint_poor / joint_poor | 3/3 | 669.818 | 1119.909 | 7.042
best / off / best | 3/3 | 683.713 | 1004.198 | 6.899
best / off / off | 3/3 | 5239.543 | 867.780 | 0.900
best / off / poor | 3/3 | 689.065 | 1065.752 | 6.846
best / poor / best | 3/3 | 664.057 | 993.628 | 7.103
best / poor / off | 3/3 | 12577.313 | 847.460 | 0.374
best / poor / poor | 3/3 | 639.967 | 1065.752 | 7.371
off / best / best | 3/3 | 427.176 | 1100.159 | 11.042
off / best / off | 3/3 | 4244.992 | 828.448 | 1.111
off / best / poor | 3/3 | 406.612 | 1046.264 | 11.601
off / off / best | 3/3 | 454.922 | 1112.159 | 10.369
off / off / off | 3/3 | 4717.034 | 848.769 | 1.000
off / off / poor | 3/3 | 458.269 | 1046.264 | 10.293
off / poor / best | 3/3 | 427.737 | 1100.159 | 11.028
off / poor / off | 3/3 | 12018.935 | 828.448 | 0.391
off / poor / poor | 3/3 | 407.296 | 1046.264 | 11.581
poor / best / best | 3/3 | 673.479 | 1110.909 | 7.004
poor / best / off | 3/3 | 4714.876 | 838.460 | 1.000
poor / best / poor | 3/3 | 649.119 | 1056.752 | 7.267
poor / joint_best / joint_best | 3/3 | 650.118 | 1056.752 | 7.256
poor / joint_poor / joint_poor | 3/3 | 678.544 | 1110.909 | 6.952
poor / off / best | 3/3 | 695.123 | 1121.909 | 6.786
poor / off / off | 3/3 | 5186.610 | 858.780 | 0.909
poor / off / poor | 3/3 | 699.663 | 1056.752 | 6.742
poor / poor / best | 3/3 | 674.033 | 1110.909 | 6.998
poor / poor / off | 3/3 | 12546.424 | 838.460 | 0.375
poor / poor / poor | 3/3 | 650.043 | 1056.752 | 7.256

Batch 4, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 403.850 | 1214.560 | 10.473
best / best / off | 3/3 | 4109.517 | 936.763 | 1.029
best / best / poor | 3/3 | 393.330 | 1336.263 | 10.754
best / joint_best / joint_best | 3/3 | 394.387 | 1336.263 | 10.725
best / joint_poor / joint_poor | 3/3 | 427.787 | 1214.560 | 9.887
best / off / best | 3/3 | 426.121 | 1363.560 | 9.926
best / off / off | 3/3 | 4655.317 | 1088.446 | 0.908
best / off / poor | 3/3 | 430.047 | 1412.825 | 9.835
best / poor / best | 3/3 | 407.567 | 1214.560 | 10.378
best / poor / off | 3/3 | 14476.731 | 936.763 | 0.292
best / poor / poor | 3/3 | 397.018 | 1336.263 | 10.654
off / best / best | 3/3 | 280.576 | 1195.560 | 15.075
off / best / off | 3/3 | 3676.480 | 918.263 | 1.150
off / best / poor | 3/3 | 271.222 | 1316.798 | 15.584
off / off / best | 3/3 | 303.734 | 1344.560 | 13.926
off / off / off | 3/3 | 4229.698 | 1069.946 | 1.000
off / off / poor | 3/3 | 307.998 | 1394.825 | 13.733
off / poor / best | 3/3 | 283.558 | 1195.560 | 14.916
off / poor / off | 3/3 | 14032.427 | 918.263 | 0.301
off / poor / poor | 3/3 | 279.550 | 1316.798 | 15.135
poor / best / best | 3/3 | 408.271 | 1177.778 | 10.360
poor / best / off | 3/3 | 4071.872 | 927.763 | 1.039
poor / best / poor | 3/3 | 397.768 | 1327.263 | 10.634
poor / joint_best / joint_best | 3/3 | 398.499 | 1327.263 | 10.614
poor / joint_poor / joint_poor | 3/3 | 431.130 | 1177.778 | 9.811
poor / off / best | 3/3 | 429.614 | 1327.278 | 9.845
poor / off / off | 3/3 | 4618.570 | 1079.446 | 0.915
poor / off / poor | 3/3 | 434.538 | 1403.825 | 9.734
poor / poor / best | 3/3 | 410.885 | 1177.778 | 10.294
poor / poor / off | 3/3 | 14451.764 | 927.763 | 0.292
poor / poor / poor | 3/3 | 401.874 | 1327.263 | 10.525

Batch 4, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 715.965 | 1198.564 | 11.972
best / best / off | 3/3 | 8347.920 | 944.831 | 1.028
best / best / poor | 3/3 | 692.103 | 1336.264 | 12.384
best / joint_best / joint_best | 3/3 | 690.745 | 1336.264 | 12.409
best / joint_poor / joint_poor | 3/3 | 736.784 | 1198.564 | 11.633
best / off / best | 3/3 | 746.603 | 1346.803 | 11.480
best / off / off | 3/3 | 9448.450 | 1113.932 | 0.907
best / off / poor | 3/3 | 750.642 | 1412.826 | 11.419
best / poor / best | 3/3 | 717.960 | 1198.564 | 11.938
best / poor / off | 3/3 | 29731.663 | 944.831 | 0.288
best / poor / poor | 3/3 | 695.963 | 1336.264 | 12.316
off / best / best | 3/3 | 475.490 | 1195.561 | 18.026
off / best / off | 3/3 | 7464.549 | 927.729 | 1.148
off / best / poor | 3/3 | 455.010 | 1316.799 | 18.837
off / off / best | 3/3 | 513.154 | 1344.561 | 16.703
off / off / off | 3/3 | 8571.246 | 1095.307 | 1.000
off / off / poor | 3/3 | 517.369 | 1394.826 | 16.567
off / poor / best | 3/3 | 478.440 | 1195.561 | 17.915
off / poor / off | 3/3 | 28848.592 | 927.729 | 0.296
off / poor / poor | 3/3 | 458.297 | 1316.799 | 18.702
poor / best / best | 3/3 | 724.427 | 1189.564 | 11.832
poor / best / off | 3/3 | 8260.408 | 935.831 | 1.038
poor / best / poor | 3/3 | 702.234 | 1327.264 | 12.206
poor / joint_best / joint_best | 3/3 | 701.562 | 1327.264 | 12.217
poor / joint_poor / joint_poor | 3/3 | 747.635 | 1189.564 | 11.464
poor / off / best | 3/3 | 757.853 | 1337.803 | 11.310
poor / off / off | 3/3 | 9359.456 | 1104.932 | 0.915
poor / off / poor | 3/3 | 760.011 | 1403.826 | 11.278
poor / poor / best | 3/3 | 727.138 | 1189.564 | 11.788
poor / poor / off | 3/3 | 29734.145 | 935.831 | 0.288
poor / poor / poor | 3/3 | 705.774 | 1327.264 | 12.144

Batch 8, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 326.811 | 765.672 | 1.113
best / best / off | 3/3 | 429.822 | 740.533 | 0.846
best / best / poor | 3/3 | 316.876 | 784.989 | 1.147
best / joint_best / joint_best | 3/3 | 318.935 | 784.989 | 1.140
best / joint_poor / joint_poor | 3/3 | 326.480 | 1296.563 | 1.114
best / off / best | 3/3 | 334.852 | 765.672 | 1.086
best / off / off | 3/3 | 436.812 | 740.330 | 0.837
best / off / poor | 3/3 | 342.237 | 784.989 | 1.062
best / poor / best | 3/3 | 322.923 | 765.672 | 1.126
best / poor / off | 3/3 | 614.584 | 740.533 | 0.597
best / poor / poor | 3/3 | 316.639 | 784.989 | 1.148
off / best / best | 3/3 | 206.861 | 744.063 | 1.758
off / best / off | 3/3 | 363.938 | 722.408 | 1.009
off / best / poor | 3/3 | 196.524 | 767.104 | 1.850
off / off / best | 3/3 | 216.361 | 744.063 | 1.680
off / off / off | 3/3 | 367.207 | 722.408 | 1.000
off / off / poor | 3/3 | 220.581 | 767.104 | 1.648
off / poor / best | 3/3 | 207.652 | 744.063 | 1.751
off / poor / off | 3/3 | 549.216 | 722.408 | 0.668
off / poor / poor | 3/3 | 201.088 | 767.104 | 1.808
poor / best / best | 3/3 | 329.789 | 756.672 | 1.103
poor / best / off | 3/3 | 424.734 | 731.533 | 0.858
poor / best / poor | 3/3 | 324.691 | 775.989 | 1.120
poor / joint_best / joint_best | 3/3 | 318.984 | 775.989 | 1.140
poor / joint_poor / joint_poor | 3/3 | 329.589 | 1287.563 | 1.103
poor / off / best | 3/3 | 340.585 | 756.672 | 1.068
poor / off / off | 3/3 | 431.327 | 731.330 | 0.847
poor / off / poor | 3/3 | 343.509 | 775.989 | 1.058
poor / poor / best | 3/3 | 326.453 | 756.672 | 1.114
poor / poor / off | 3/3 | 609.432 | 731.533 | 0.602
poor / poor / poor | 3/3 | 319.649 | 775.989 | 1.137

Batch 8, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 651.253 | 1296.565 | 1.462
best / best / off | 3/3 | 1098.052 | 754.061 | 0.867
best / best / poor | 3/3 | 633.211 | 817.066 | 1.503
best / joint_best / joint_best | 3/3 | 632.576 | 817.066 | 1.505
best / joint_poor / joint_poor | 3/3 | 650.624 | 1296.565 | 1.463
best / off / best | 3/3 | 668.283 | 1296.565 | 1.425
best / off / off | 3/3 | 1116.022 | 754.152 | 0.853
best / off / poor | 3/3 | 671.491 | 817.066 | 1.418
best / poor / best | 3/3 | 642.026 | 1296.565 | 1.483
best / poor / off | 3/3 | 1631.285 | 754.061 | 0.586
best / poor / poor | 3/3 | 633.231 | 817.066 | 1.503
off / best / best | 3/3 | 412.507 | 1279.315 | 2.308
off / best / off | 3/3 | 944.487 | 736.631 | 1.012
off / best / poor | 3/3 | 390.588 | 799.332 | 2.437
off / off / best | 3/3 | 439.171 | 1279.315 | 2.168
off / off / off | 3/3 | 956.169 | 736.631 | 1.000
off / off / poor | 3/3 | 447.685 | 799.332 | 2.126
off / poor / best | 3/3 | 412.023 | 1279.315 | 2.311
off / poor / off | 3/3 | 1478.233 | 736.631 | 0.647
off / poor / poor | 3/3 | 396.273 | 799.332 | 2.402
poor / best / best | 3/3 | 649.312 | 765.463 | 1.466
poor / best / off | 3/3 | 1083.204 | 745.061 | 0.879
poor / best / poor | 3/3 | 644.557 | 808.066 | 1.477
poor / joint_best / joint_best | 3/3 | 642.847 | 808.066 | 1.481
poor / joint_poor / joint_poor | 3/3 | 650.751 | 1287.565 | 1.463
poor / off / best | 3/3 | 677.542 | 765.463 | 1.405
poor / off / off | 3/3 | 1102.291 | 745.152 | 0.864
poor / off / poor | 3/3 | 682.228 | 808.066 | 1.395
poor / poor / best | 3/3 | 648.833 | 765.463 | 1.467
poor / poor / off | 3/3 | 1617.244 | 745.061 | 0.591
poor / poor / poor | 3/3 | 638.124 | 808.066 | 1.492

Batch 8, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 323.805 | 860.825 | 3.323
best / best / off | 3/3 | 1184.765 | 785.465 | 0.911
best / best / poor | 3/3 | 317.206 | 898.212 | 3.392
best / joint_best / joint_best | 3/3 | 316.170 | 898.212 | 3.403
best / joint_poor / joint_poor | 3/3 | 325.082 | 1344.106 | 3.310
best / off / best | 3/3 | 335.580 | 860.825 | 3.206
best / off / off | 3/3 | 1234.253 | 787.106 | 0.878
best / off / poor | 3/3 | 338.137 | 898.212 | 3.182
best / poor / best | 3/3 | 328.059 | 860.825 | 3.280
best / poor / off | 3/3 | 1951.730 | 785.465 | 0.553
best / poor / poor | 3/3 | 316.465 | 898.212 | 3.400
off / best / best | 3/3 | 208.055 | 843.497 | 5.171
off / best / off | 3/3 | 1038.261 | 768.161 | 1.043
off / best / poor | 3/3 | 199.700 | 880.158 | 5.388
off / off / best | 3/3 | 221.791 | 845.138 | 4.851
off / off / off | 3/3 | 1079.505 | 768.161 | 1.000
off / off / poor | 3/3 | 225.160 | 880.158 | 4.778
off / poor / best | 3/3 | 206.484 | 843.497 | 5.211
off / poor / off | 3/3 | 1803.952 | 768.161 | 0.598
off / poor / poor | 3/3 | 199.965 | 880.158 | 5.380
poor / best / best | 3/3 | 331.343 | 1335.106 | 3.247
poor / best / off | 3/3 | 1170.987 | 776.465 | 0.922
poor / best / poor | 3/3 | 324.523 | 889.212 | 3.315
poor / joint_best / joint_best | 3/3 | 318.167 | 889.212 | 3.382
poor / joint_poor / joint_poor | 3/3 | 325.360 | 851.825 | 3.307
poor / off / best | 3/3 | 334.917 | 1335.106 | 3.212
poor / off / off | 3/3 | 1220.748 | 778.106 | 0.888
poor / off / poor | 3/3 | 338.729 | 889.212 | 3.176
poor / poor / best | 3/3 | 325.258 | 1335.106 | 3.308
poor / poor / off | 3/3 | 1936.415 | 776.465 | 0.557
poor / poor / poor | 3/3 | 323.806 | 889.212 | 3.323

Batch 8, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 647.373 | 876.304 | 3.730
best / best / off | 3/3 | 2655.941 | 801.774 | 0.913
best / best / poor | 3/3 | 632.070 | 923.380 | 3.821
best / joint_best / joint_best | 3/3 | 623.213 | 923.380 | 3.875
best / joint_poor / joint_poor | 3/3 | 650.375 | 1344.108 | 3.713
best / off / best | 3/3 | 665.476 | 876.304 | 3.629
best / off / off | 3/3 | 2752.486 | 801.774 | 0.877
best / off / poor | 3/3 | 675.415 | 923.380 | 3.575
best / poor / best | 3/3 | 649.480 | 876.304 | 3.718
best / poor / off | 3/3 | 4429.769 | 801.774 | 0.547
best / poor / poor | 3/3 | 624.934 | 923.380 | 3.864
off / best / best | 3/3 | 412.548 | 857.812 | 5.854
off / best / off | 3/3 | 2324.847 | 784.047 | 1.039
off / best / poor | 3/3 | 394.726 | 905.654 | 6.118
off / off / best | 3/3 | 438.678 | 857.858 | 5.505
off / off / off | 3/3 | 2423.897 | 784.047 | 1.000
off / off / poor | 3/3 | 446.523 | 905.654 | 5.408
off / poor / best | 3/3 | 413.111 | 857.812 | 5.846
off / poor / off | 3/3 | 4111.834 | 784.047 | 0.589
off / poor / poor | 3/3 | 393.952 | 905.654 | 6.130
poor / best / best | 2/3 | 645.574 | 1335.108 | -
poor / best / off | 3/3 | 2634.495 | 792.774 | 0.922
poor / best / poor | 2/3 | 628.716 | 914.380 | -
poor / joint_best / joint_best | 2/3 | 627.086 | 914.380 | -
poor / joint_poor / joint_poor | 2/3 | 646.016 | 1335.108 | -
poor / off / best | 3/3 | 667.949 | 1335.108 | 3.615
poor / off / off | 3/3 | 2727.871 | 792.774 | 0.885
poor / off / poor | 3/3 | 671.127 | 914.380 | 3.598
poor / poor / best | 2/3 | 647.355 | 1335.108 | -
poor / poor / off | 3/3 | 4404.814 | 792.774 | 0.550
poor / poor / poor | 2/3 | 627.829 | 914.380 | -

Batch 8, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 422.202 | 1264.219 | 9.981
best / best / off | 3/3 | 4244.547 | 976.073 | 0.989
best / best / poor | 3/3 | 407.806 | 1429.398 | 10.334
best / joint_best / joint_best | 3/3 | 411.592 | 1429.398 | 10.239
best / joint_poor / joint_poor | 3/3 | 434.078 | 1534.781 | 9.708
best / off / best | 3/3 | 440.054 | 1288.219 | 9.576
best / off / off | 3/3 | 4691.022 | 1001.456 | 0.893
best / off / poor | 3/3 | 444.678 | 1429.398 | 9.477
best / poor / best | 3/3 | 418.729 | 1264.219 | 10.064
best / poor / off | 3/3 | 11330.055 | 976.073 | 0.373
best / poor / poor | 3/3 | 411.929 | 1429.398 | 10.230
off / best / best | 3/3 | 296.450 | 1516.656 | 14.215
off / best / off | 3/3 | 3771.637 | 957.948 | 1.117
off / best / poor | 3/3 | 298.920 | 1411.273 | 14.098
off / off / best | 3/3 | 309.723 | 1540.656 | 13.606
off / off / off | 3/3 | 4214.116 | 983.331 | 1.000
off / off / poor | 3/3 | 315.608 | 1411.273 | 13.352
off / poor / best | 3/3 | 295.966 | 1516.656 | 14.238
off / poor / off | 3/3 | 10852.225 | 957.948 | 0.390
off / poor / poor | 3/3 | 300.910 | 1411.273 | 14.005
poor / best / best | 3/3 | 418.528 | 1255.219 | 10.069
poor / best / off | 3/3 | 4210.531 | 967.073 | 1.000
poor / best / poor | 3/3 | 419.628 | 1525.781 | 10.043
poor / joint_best / joint_best | 3/3 | 410.471 | 1420.398 | 10.267
poor / joint_poor / joint_poor | 3/3 | 432.816 | 1525.781 | 9.737
poor / off / best | 3/3 | 439.158 | 1279.219 | 9.596
poor / off / off | 3/3 | 4664.398 | 992.456 | 0.901
poor / off / poor | 3/3 | 439.787 | 1549.781 | 9.582
poor / poor / best | 3/3 | 420.775 | 1255.219 | 10.015
poor / poor / off | 3/3 | 11290.669 | 967.073 | 0.374
poor / poor / poor | 3/3 | 420.382 | 1525.781 | 10.024

Batch 8, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 738.267 | 1282.221 | 11.831
best / best / off | 3/3 | 8811.877 | 992.202 | 0.990
best / best / poor | 3/3 | 739.360 | 1534.783 | 11.813
best / joint_best / joint_best | 3/3 | 717.882 | 1429.400 | 12.167
best / joint_poor / joint_poor | 3/3 | 750.288 | 1282.221 | 11.641
best / off / best | 3/3 | 766.695 | 1306.221 | 11.392
best / off / off | 3/3 | 9754.743 | 1033.994 | 0.895
best / off / poor | 3/3 | 771.600 | 1558.783 | 11.320
best / poor / best | 3/3 | 745.368 | 1282.221 | 11.718
best / poor / off | 3/3 | 23743.208 | 992.202 | 0.369
best / poor / poor | 3/3 | 744.861 | 1534.783 | 11.726
off / best / best | 3/3 | 500.564 | 1516.658 | 17.449
off / best / off | 3/3 | 7819.673 | 974.077 | 1.117
off / best / poor | 3/3 | 489.981 | 1411.275 | 17.899
off / off / best | 3/3 | 530.313 | 1540.658 | 16.470
off / off / off | 3/3 | 8734.253 | 1015.869 | 1.000
off / off / poor | 3/3 | 536.384 | 1411.275 | 16.284
off / poor / best | 3/3 | 500.588 | 1516.658 | 17.448
off / poor / off | 3/3 | 22748.156 | 974.077 | 0.386
off / poor / poor | 3/3 | 492.686 | 1411.275 | 17.745
poor / best / best | 3/3 | 741.692 | 1525.783 | 11.776
poor / best / off | 3/3 | 8742.513 | 983.202 | 0.999
poor / best / poor | 3/3 | 718.523 | 1420.400 | 12.156
poor / joint_best / joint_best | 3/3 | 718.681 | 1420.400 | 12.153
poor / joint_poor / joint_poor | 3/3 | 755.849 | 1525.783 | 11.556
poor / off / best | 3/3 | 772.115 | 1549.783 | 11.312
poor / off / off | 3/3 | 9681.359 | 1024.994 | 0.902
poor / off / poor | 3/3 | 772.542 | 1420.400 | 11.306
poor / poor / best | 3/3 | 741.350 | 1525.783 | 11.782
poor / poor / off | 3/3 | 23668.834 | 983.202 | 0.369
poor / poor / poor | 3/3 | 720.579 | 1420.400 | 12.121

Batch 8, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 524.890 | 1726.456 | 15.639
best / best / off | 3/3 | 7776.134 | 1166.682 | 1.054
best / best / poor | 3/3 | 544.629 | 1981.211 | 15.073
best / joint_best / joint_best | 3/3 | 518.877 | 1981.211 | 15.821
best / joint_poor / joint_poor | 3/3 | 633.087 | 1981.211 | 12.967
best / off / best | 3/3 | 567.150 | 2019.456 | 14.474
best / off / off | 3/3 | 9043.199 | 1470.995 | 0.908
best / off / poor | 3/3 | 571.193 | 2120.222 | 14.372
best / poor / best | 3/3 | 529.525 | 1726.456 | 15.503
best / poor / off | 3/3 | 27890.257 | 1166.682 | 0.295
best / poor / poor | 3/3 | 548.696 | 1981.211 | 14.961
off / best / best | 3/3 | 433.225 | 1656.206 | 18.949
off / best / off | 3/3 | 6992.769 | 1149.104 | 1.173
off / best / poor | 3/3 | 462.857 | 1964.086 | 17.736
off / off / best | 3/3 | 428.926 | 1947.659 | 19.139
off / off / off | 3/3 | 8209.014 | 1452.870 | 1.000
off / off / poor | 3/3 | 433.370 | 2099.347 | 18.942
off / poor / best | 3/3 | 436.828 | 1656.206 | 18.792
off / poor / off | 3/3 | 27053.134 | 1149.104 | 0.304
off / poor / poor | 3/3 | 466.178 | 1964.086 | 17.609
poor / best / best | 3/3 | 530.527 | 1662.714 | 15.566
poor / best / off | 3/3 | 7743.175 | 1157.682 | 1.060
poor / best / poor | 3/3 | 556.717 | 1972.211 | 14.745
poor / joint_best / joint_best | 3/3 | 527.793 | 1972.211 | 15.679
poor / joint_poor / joint_poor | 3/3 | 645.281 | 1972.211 | 12.722
poor / off / best | 3/3 | 563.238 | 1955.440 | 14.575
poor / off / off | 3/3 | 9009.197 | 1461.995 | 0.913
poor / off / poor | 3/3 | 569.459 | 2111.222 | 14.415
poor / poor / best | 3/3 | 533.108 | 1662.714 | 15.469
poor / poor / off | 3/3 | 27830.568 | 1157.682 | 0.296
poor / poor / poor | 3/3 | 560.812 | 1972.211 | 14.638

Batch 8, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 845.871 | 1726.458 | 19.823
best / best / off | 3/3 | 15883.208 | 1182.084 | 1.053
best / best / poor | 3/3 | 867.400 | 1981.213 | 19.331
best / joint_best / joint_best | 3/3 | 829.965 | 1981.213 | 20.203
best / joint_poor / joint_poor | 3/3 | 1023.314 | 1981.213 | 16.386
best / off / best | 3/3 | 900.028 | 2019.458 | 18.631
best / off / off | 3/3 | 18463.138 | 1519.033 | 0.909
best / off / poor | 3/3 | 902.001 | 2120.224 | 18.590
best / poor / best | 3/3 | 845.108 | 1726.458 | 19.841
best / poor / off | 3/3 | 57403.447 | 1182.084 | 0.293
best / poor / poor | 3/3 | 874.272 | 1981.213 | 19.179
off / best / best | 3/3 | 667.118 | 1674.021 | 25.135
off / best / off | 3/3 | 14277.076 | 1164.089 | 1.172
off / best / poor | 3/3 | 669.282 | 1710.583 | 25.054
off / off / best | 3/3 | 642.999 | 1965.021 | 26.078
off / off / off | 3/3 | 16768.091 | 1500.908 | 1.000
off / off / poor | 3/3 | 650.670 | 2001.583 | 25.771
off / poor / best | 3/3 | 674.167 | 1674.021 | 24.872
off / poor / off | 3/3 | 55700.696 | 1164.089 | 0.302
off / poor / poor | 3/3 | 675.818 | 1710.583 | 24.814
poor / best / best | 3/3 | 843.479 | 1680.896 | 19.880
poor / best / off | 3/3 | 15767.233 | 1173.084 | 1.063
poor / best / poor | 3/3 | 890.105 | 1972.213 | 18.838
poor / joint_best / joint_best | 3/3 | 826.085 | 1972.213 | 20.298
poor / joint_poor / joint_poor | 3/3 | 1046.220 | 1972.213 | 16.046
poor / off / best | 3/3 | 892.812 | 1973.896 | 18.781
poor / off / off | 3/3 | 18277.592 | 1510.033 | 0.915
poor / off / poor | 3/3 | 900.274 | 2111.224 | 18.626
poor / poor / best | 3/3 | 845.198 | 1680.896 | 19.886
poor / poor / off | 3/3 | 57225.352 | 1173.084 | 0.293
poor / poor / poor | 3/3 | 898.613 | 1972.213 | 18.660

## Source and provenance
Study: 20261116_ax_reference_v1
Source and dataset hashes: ../SNAPSHOT_SHA256.json; frozen plans include prior selection/trial hashes.
Raw timings, numerical errors and dtype audits: calibration-*.json and confirmation-*.json.
Natural-task outputs: quality-*.json. Training and checkpoint hashes: training.json.
No test score is used to select configurations. Diagnostic results are retained.
