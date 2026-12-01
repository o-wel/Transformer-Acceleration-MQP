# Ax optimization: basketball / fp16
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
off: {"batch": 4, "dropout": 0.1, "length": 128, "lr": 0.0001, "method": "full", "microbatch": 4, "rank": 32, "scale": 2.0, "targets": "all", "weight_decay": 0.0}
best: {"batch": 4, "dropout": 0.1, "length": 128, "lr": 0.0001603936732109641, "method": "lora", "microbatch": 4, "rank": 32, "scale": 4.0, "targets": "attention", "weight_decay": 0.0}
poor: {"batch": 16, "dropout": 0.1, "length": 128, "lr": 0.00030356084304867284, "method": "lora", "microbatch": 8, "rank": 8, "scale": 4.0, "targets": "all", "weight_decay": 0.0}

## Coverage
{"actual": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "ax_full_attempts": 25, "ax_screen_attempts": 90, "confirmation_status": {"ok": 1514, "parity_failed": 718}, "expected": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "numerical_audit_passed": true, "quality_gate_passing_states": 31, "repetitions_ok": true, "status": "COMPLETE"}

## Quality acceptance by state
{"attention": "off", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.00010286478405714672, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.00010286478405714672, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "off", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.00010286478405714672, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "off", "max_metric_drop": 0.00833333333333336, "max_validation_nll_increase": 6.734039005966419e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "off", "max_metric_drop": 0.00833333333333336, "max_validation_nll_increase": 6.734039005966419e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "off", "max_metric_drop": 0.00833333333333336, "max_validation_nll_increase": 6.734039005966419e-05, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.354743761829637e-05, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.354743761829637e-05, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.354743761829637e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.354743761829637e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.354743761829637e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.354743761829637e-05, "paired_seeds": 3, "passed": true}
{"attention": "joint_best", "cache": "joint_best", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.354743761829637e-05, "paired_seeds": 3, "passed": true}
{"attention": "joint_poor", "cache": "joint_poor", "lora": "best", "max_metric_drop": 0.0, "max_validation_nll_increase": 6.354743761829637e-05, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "off", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.0, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 8.763184348133113e-05, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 8.763184348133113e-05, "paired_seeds": 3, "passed": true}
{"attention": "best", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 8.763184348133113e-05, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "off", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.00012653363308658128, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.00012653363308658128, "paired_seeds": 3, "passed": true}
{"attention": "poor", "cache": "poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 0.00012653363308658128, "paired_seeds": 3, "passed": true}
{"attention": "joint_best", "cache": "joint_best", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 8.763184348133113e-05, "paired_seeds": 3, "passed": true}
{"attention": "joint_poor", "cache": "joint_poor", "lora": "poor", "max_metric_drop": 0.0, "max_validation_nll_increase": 5.792063643778739e-05, "paired_seeds": 3, "passed": true}

## Detailed coverage and descriptive measurements
# Optimization matrix: basketball / fp16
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

Coverage: {"actual": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "confirmation_status": {"ok": 1514, "parity_failed": 718}, "expected": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "repetitions_ok": true, "status": "COMPLETE"}

## Task quality by state (mean across available seeds)

LoRA / Attention / Cache | seeds | metrics
best / best / best | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
best / best / off | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
best / best / poor | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
best / joint_best / joint_best | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
best / joint_poor / joint_poor | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
best / off / best | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
best / off / off | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
best / off / poor | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
best / poor / best | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
best / poor / off | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
best / poor / poor | 3/3 | primary_correct=0.99444, score_numbers_correct=1, fields_correct=0.99444, reference_exact=0.99444
off / best / best | 3/3 | primary_correct=0.225, score_numbers_correct=0.99444, fields_correct=0.225, reference_exact=0.16667
off / best / off | 3/3 | primary_correct=0.225, score_numbers_correct=0.99444, fields_correct=0.225, reference_exact=0.16667
off / best / poor | 3/3 | primary_correct=0.225, score_numbers_correct=0.99444, fields_correct=0.225, reference_exact=0.16667
off / off / best | 3/3 | primary_correct=0.225, score_numbers_correct=0.99444, fields_correct=0.225, reference_exact=0.16667
off / off / off | 3/3 | primary_correct=0.225, score_numbers_correct=0.99444, fields_correct=0.225, reference_exact=0.16667
off / off / poor | 3/3 | primary_correct=0.225, score_numbers_correct=0.99444, fields_correct=0.225, reference_exact=0.16667
off / poor / best | 3/3 | primary_correct=0.22222, score_numbers_correct=0.99444, fields_correct=0.22222, reference_exact=0.16389
off / poor / off | 3/3 | primary_correct=0.22222, score_numbers_correct=0.99444, fields_correct=0.22222, reference_exact=0.16389
off / poor / poor | 3/3 | primary_correct=0.22222, score_numbers_correct=0.99444, fields_correct=0.22222, reference_exact=0.16389
poor / best / best | 3/3 | primary_correct=0.58611, score_numbers_correct=0.99722, fields_correct=0.58333, reference_exact=0.58333
poor / best / off | 3/3 | primary_correct=0.58611, score_numbers_correct=0.99722, fields_correct=0.58333, reference_exact=0.58333
poor / best / poor | 3/3 | primary_correct=0.58611, score_numbers_correct=0.99722, fields_correct=0.58333, reference_exact=0.58333
poor / joint_best / joint_best | 3/3 | primary_correct=0.58611, score_numbers_correct=0.99722, fields_correct=0.58333, reference_exact=0.58333
poor / joint_poor / joint_poor | 3/3 | primary_correct=0.58611, score_numbers_correct=0.99722, fields_correct=0.58333, reference_exact=0.58333
poor / off / best | 3/3 | primary_correct=0.58333, score_numbers_correct=0.99722, fields_correct=0.58056, reference_exact=0.58056
poor / off / off | 3/3 | primary_correct=0.58333, score_numbers_correct=0.99722, fields_correct=0.58056, reference_exact=0.58056
poor / off / poor | 3/3 | primary_correct=0.58333, score_numbers_correct=0.99722, fields_correct=0.58056, reference_exact=0.58056
poor / poor / best | 3/3 | primary_correct=0.58611, score_numbers_correct=0.99722, fields_correct=0.58333, reference_exact=0.58333
poor / poor / off | 3/3 | primary_correct=0.58611, score_numbers_correct=0.99722, fields_correct=0.58333, reference_exact=0.58333
poor / poor / poor | 3/3 | primary_correct=0.58611, score_numbers_correct=0.99722, fields_correct=0.58333, reference_exact=0.58333

## Confirmation by workload

Latency and peak memory are medians across seed medians. Speed ratio uses the all-off control.
Each row reports passing seeds; partial passing coverage cannot support a blanket speed claim.

Batch 1, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 330.713 | 767.250 | 0.791
best / best / off | 3/3 | 335.294 | 765.405 | 0.784
best / best / poor | 3/3 | 326.527 | 808.286 | 0.805
best / joint_best / joint_best | 3/3 | 320.737 | 769.254 | 0.815
best / joint_poor / joint_poor | 3/3 | 331.944 | 808.286 | 0.790
best / off / best | 3/3 | 341.628 | 767.250 | 0.766
best / off / off | 3/3 | 358.403 | 765.405 | 0.726
best / off / poor | 3/3 | 340.840 | 808.286 | 0.771
best / poor / best | 3/3 | 325.689 | 767.250 | 0.807
best / poor / off | 3/3 | 335.163 | 765.405 | 0.784
best / poor / poor | 3/3 | 326.741 | 808.286 | 0.804
off / best / best | 3/3 | 239.819 | 800.036 | 1.093
off / best / off | 3/3 | 239.676 | 757.780 | 1.096
off / best / poor | 3/3 | 227.754 | 761.629 | 1.151
off / off / best | 3/3 | 257.274 | 800.036 | 1.014
off / off / off | 3/3 | 262.676 | 757.780 | 1.000
off / off / poor | 3/3 | 258.375 | 761.629 | 1.017
off / poor / best | 3/3 | 240.055 | 800.036 | 1.095
off / poor / off | 3/3 | 239.292 | 757.780 | 1.098
off / poor / poor | 3/3 | 228.220 | 761.629 | 1.151
poor / best / best | 3/3 | 408.820 | 765.000 | 0.643
poor / best / off | 2/3 | 427.943 | 763.155 | -
poor / best / poor | 3/3 | 399.255 | 767.004 | 0.650
poor / joint_best / joint_best | 2/3 | 398.495 | 767.004 | -
poor / joint_poor / joint_poor | 2/3 | 407.319 | 765.000 | -
poor / off / best | 3/3 | 422.303 | 765.000 | 0.622
poor / off / off | 3/3 | 445.558 | 763.155 | 0.583
poor / off / poor | 3/3 | 426.769 | 767.004 | 0.608
poor / poor / best | 2/3 | 409.497 | 765.000 | -
poor / poor / off | 3/3 | 428.098 | 763.155 | 0.613
poor / poor / poor | 2/3 | 399.829 | 767.004 | -

Batch 1, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 654.596 | 808.286 | 0.793
best / best / off | 3/3 | 674.987 | 765.688 | 0.769
best / best / poor | 3/3 | 633.101 | 771.505 | 0.820
best / joint_best / joint_best | 3/3 | 632.194 | 771.505 | 0.826
best / joint_poor / joint_poor | 3/3 | 655.175 | 768.376 | 0.795
best / off / best | 3/3 | 686.144 | 808.286 | 0.757
best / off / off | 3/3 | 713.791 | 765.688 | 0.727
best / off / poor | 3/3 | 688.788 | 771.505 | 0.754
best / poor / best | 3/3 | 655.692 | 808.286 | 0.796
best / poor / off | 3/3 | 673.445 | 765.688 | 0.774
best / poor / poor | 3/3 | 634.505 | 771.505 | 0.823
off / best / best | 3/3 | 477.913 | 800.036 | 1.093
off / best / off | 3/3 | 476.043 | 758.062 | 1.097
off / best / poor | 3/3 | 454.453 | 763.880 | 1.149
off / off / best | 3/3 | 512.750 | 800.036 | 1.019
off / off / off | 3/3 | 522.281 | 758.062 | 1.000
off / off / poor | 3/3 | 515.041 | 763.880 | 1.014
off / poor / best | 3/3 | 478.870 | 800.036 | 1.092
off / poor / off | 3/3 | 475.732 | 758.062 | 1.097
off / poor / poor | 3/3 | 454.180 | 763.880 | 1.150
poor / best / best | 2/3 | 815.898 | 766.126 | -
poor / best / off | 3/3 | 852.930 | 763.438 | 0.609
poor / best / poor | 2/3 | 794.596 | 769.255 | -
poor / joint_best / joint_best | 3/3 | 793.597 | 769.255 | 0.655
poor / joint_poor / joint_poor | 2/3 | 814.360 | 766.126 | -
poor / off / best | 2/3 | 839.763 | 766.126 | -
poor / off / off | 3/3 | 893.667 | 763.438 | 0.581
poor / off / poor | 2/3 | 849.351 | 769.255 | -
poor / poor / best | 2/3 | 814.136 | 766.126 | -
poor / poor / off | 3/3 | 851.274 | 763.438 | 0.610
poor / poor / poor | 2/3 | 791.913 | 769.255 | -

Batch 1, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 328.618 | 809.131 | 0.782
best / best / off | 2/3 | 335.015 | 766.252 | -
best / best / poor | 3/3 | 319.518 | 776.147 | 0.805
best / joint_best / joint_best | 3/3 | 319.430 | 776.147 | 0.805
best / joint_poor / joint_poor | 3/3 | 332.772 | 771.471 | 0.773
best / off / best | 3/3 | 343.613 | 809.131 | 0.748
best / off / off | 3/3 | 351.350 | 766.252 | 0.728
best / off / poor | 3/3 | 346.138 | 776.147 | 0.743
best / poor / best | 3/3 | 328.920 | 809.131 | 0.782
best / poor / off | 2/3 | 334.135 | 766.252 | -
best / poor / poor | 3/3 | 319.895 | 776.147 | 0.804
off / best / best | 3/3 | 242.861 | 763.846 | 1.053
off / best / off | 3/3 | 233.264 | 758.627 | 1.095
off / best / poor | 3/3 | 231.019 | 768.522 | 1.106
off / off / best | 3/3 | 260.966 | 763.846 | 0.978
off / off / off | 3/3 | 255.338 | 758.627 | 1.000
off / off / poor | 3/3 | 261.215 | 768.522 | 0.975
off / poor / best | 3/3 | 242.124 | 763.846 | 1.053
off / poor / off | 3/3 | 232.988 | 758.627 | 1.094
off / poor / poor | 3/3 | 231.249 | 768.522 | 1.104
poor / best / best | 3/3 | 409.145 | 806.881 | 0.628
poor / best / off | 3/3 | 424.477 | 764.002 | 0.606
poor / best / poor | 3/3 | 399.514 | 773.897 | 0.644
poor / joint_best / joint_best | 3/3 | 399.128 | 773.897 | 0.644
poor / joint_poor / joint_poor | 3/3 | 411.907 | 769.221 | 0.624
poor / off / best | 3/3 | 425.336 | 806.881 | 0.604
poor / off / off | 3/3 | 443.147 | 764.002 | 0.580
poor / off / poor | 3/3 | 427.597 | 773.897 | 0.601
poor / poor / best | 3/3 | 409.906 | 806.881 | 0.627
poor / poor / off | 3/3 | 423.112 | 764.002 | 0.608
poor / poor / poor | 3/3 | 400.448 | 773.897 | 0.642

Batch 1, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 2/3 | 652.562 | 809.131 | -
best / best / off | 2/3 | 666.433 | 766.533 | -
best / best / poor | 2/3 | 658.027 | 772.596 | -
best / joint_best / joint_best | 2/3 | 632.583 | 778.257 | -
best / joint_poor / joint_poor | 2/3 | 655.818 | 772.596 | -
best / off / best | 3/3 | 683.021 | 809.131 | 0.749
best / off / off | 3/3 | 699.439 | 766.533 | 0.729
best / off / poor | 3/3 | 685.007 | 772.596 | 0.747
best / poor / best | 2/3 | 651.260 | 809.131 | -
best / poor / off | 2/3 | 667.886 | 766.533 | -
best / poor / poor | 2/3 | 656.390 | 772.596 | -
off / best / best | 3/3 | 479.950 | 764.971 | 1.061
off / best / off | 3/3 | 465.009 | 758.908 | 1.095
off / best / poor | 3/3 | 456.479 | 770.632 | 1.115
off / off / best | 3/3 | 517.606 | 764.971 | 0.988
off / off / off | 3/3 | 509.257 | 758.908 | 1.000
off / off / poor | 3/3 | 518.842 | 770.632 | 0.982
off / poor / best | 2/3 | 479.886 | 764.971 | -
off / poor / off | 2/3 | 465.640 | 758.908 | -
off / poor / poor | 2/3 | 456.778 | 770.632 | -
poor / best / best | 3/3 | 794.177 | 776.007 | 0.644
poor / best / off | 3/3 | 846.997 | 764.283 | 0.604
poor / best / poor | 3/3 | 815.509 | 806.881 | 0.627
poor / joint_best / joint_best | 3/3 | 793.111 | 776.007 | 0.645
poor / joint_poor / joint_poor | 3/3 | 820.713 | 770.346 | 0.623
poor / off / best | 3/3 | 847.105 | 776.007 | 0.604
poor / off / off | 3/3 | 880.755 | 764.283 | 0.581
poor / off / poor | 3/3 | 842.603 | 806.881 | 0.607
poor / poor / best | 3/3 | 795.154 | 776.007 | 0.643
poor / poor / off | 3/3 | 845.933 | 764.283 | 0.605
poor / poor / poor | 3/3 | 817.593 | 806.881 | 0.625

Batch 1, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 2/3 | 329.037 | 815.515 | -
best / best / off | 3/3 | 337.908 | 770.616 | -
best / best / poor | 2/3 | 324.491 | 809.906 | -
best / joint_best / joint_best | 2/3 | 322.524 | 809.906 | -
best / joint_poor / joint_poor | 2/3 | 328.311 | 789.605 | -
best / off / best | 2/3 | 341.509 | 815.515 | -
best / off / off | 3/3 | 359.075 | 770.616 | -
best / off / poor | 2/3 | 352.961 | 810.656 | -
best / poor / best | 2/3 | 329.925 | 815.515 | -
best / poor / off | 3/3 | 353.902 | 770.616 | -
best / poor / poor | 2/3 | 324.215 | 809.906 | -
off / best / best | 3/3 | 242.607 | 803.640 | -
off / best / off | 3/3 | 249.496 | 762.991 | -
off / best / poor | 3/3 | 234.702 | 802.281 | -
off / off / best | 2/3 | 260.459 | 803.640 | -
off / off / off | 2/3 | 265.813 | 762.991 | -
off / off / poor | 2/3 | 264.816 | 803.031 | -
off / poor / best | 3/3 | 243.131 | 803.640 | -
off / poor / off | 3/3 | 326.938 | 762.991 | -
off / poor / poor | 3/3 | 234.904 | 802.281 | -
poor / best / best | 3/3 | 411.214 | 813.265 | -
poor / best / off | 3/3 | 432.011 | 768.366 | -
poor / best / poor | 3/3 | 404.915 | 807.656 | -
poor / joint_best / joint_best | 3/3 | 403.882 | 807.656 | -
poor / joint_poor / joint_poor | 3/3 | 411.705 | 787.355 | -
poor / off / best | 3/3 | 425.161 | 813.265 | -
poor / off / off | 3/3 | 452.703 | 768.366 | -
poor / off / poor | 3/3 | 431.100 | 808.406 | -
poor / poor / best | 3/3 | 411.438 | 813.265 | -
poor / poor / off | 3/3 | 431.850 | 768.366 | -
poor / poor / poor | 3/3 | 404.153 | 807.656 | -

Batch 1, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 652.130 | 815.515 | 0.810
best / best / off | 3/3 | 668.509 | 770.616 | 0.789
best / best / poor | 3/3 | 638.761 | 809.906 | 0.827
best / joint_best / joint_best | 3/3 | 637.209 | 809.906 | 0.829
best / joint_poor / joint_poor | 3/3 | 654.394 | 790.730 | 0.807
best / off / best | 3/3 | 685.022 | 815.515 | 0.771
best / off / off | 3/3 | 714.909 | 770.616 | 0.739
best / off / poor | 3/3 | 689.249 | 810.656 | 0.766
best / poor / best | 3/3 | 658.383 | 815.515 | 0.802
best / poor / off | 3/3 | 725.870 | 770.616 | 0.726
best / poor / poor | 3/3 | 636.316 | 809.906 | 0.829
off / best / best | 2/3 | 480.047 | 803.640 | -
off / best / off | 2/3 | 508.081 | 762.991 | -
off / best / poor | 2/3 | 460.977 | 802.281 | -
off / off / best | 3/3 | 515.234 | 803.640 | 1.022
off / off / off | 3/3 | 527.000 | 762.991 | 1.000
off / off / poor | 3/3 | 522.605 | 803.031 | 1.008
off / poor / best | 3/3 | 480.602 | 803.640 | 1.096
off / poor / off | 3/3 | 674.121 | 762.991 | 0.782
off / poor / poor | 3/3 | 460.779 | 802.281 | 1.140
poor / best / best | 2/3 | 814.627 | 813.265 | -
poor / best / off | 2/3 | 856.554 | 768.366 | -
poor / best / poor | 2/3 | 799.357 | 807.656 | -
poor / joint_best / joint_best | 2/3 | 798.306 | 807.656 | -
poor / joint_poor / joint_poor | 2/3 | 818.689 | 788.480 | -
poor / off / best | 3/3 | 844.262 | 813.265 | 0.625
poor / off / off | 3/3 | 902.785 | 768.366 | 0.585
poor / off / poor | 3/3 | 853.064 | 808.406 | 0.619
poor / poor / best | 2/3 | 816.398 | 813.265 | -
poor / poor / off | 2/3 | 860.585 | 768.366 | -
poor / poor / poor | 2/3 | 800.175 | 807.656 | -

Batch 1, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 1/3 | 327.978 | 813.870 | -
best / best / off | 3/3 | 479.158 | 773.025 | 0.969
best / best / poor | 1/3 | 317.654 | 854.573 | -
best / joint_best / joint_best | 2/3 | 317.057 | 854.573 | -
best / joint_poor / joint_poor | 1/3 | 328.450 | 813.870 | -
best / off / best | 2/3 | 345.753 | 823.511 | -
best / off / off | 3/3 | 495.814 | 773.025 | 0.936
best / off / poor | 2/3 | 346.609 | 854.579 | -
best / poor / best | 2/3 | 329.177 | 813.870 | -
best / poor / off | 3/3 | 711.087 | 773.025 | 0.653
best / poor / poor | 2/3 | 317.079 | 854.573 | -
off / best / best | 3/3 | 241.653 | 807.643 | 1.924
off / best / off | 3/3 | 446.613 | 766.060 | 1.040
off / best / poor | 3/3 | 230.553 | 847.509 | 2.014
off / off / best | 3/3 | 260.389 | 814.472 | 1.789
off / off / off | 3/3 | 464.512 | 766.060 | 1.000
off / off / poor | 3/3 | 261.611 | 846.633 | 1.780
off / poor / best | 3/3 | 241.710 | 807.643 | 1.927
off / poor / off | 3/3 | 678.750 | 766.060 | 0.684
off / poor / poor | 3/3 | 230.674 | 847.509 | 2.014
poor / best / best | 3/3 | 405.216 | 813.649 | 1.146
poor / best / off | 2/3 | 522.715 | 770.775 | -
poor / best / poor | 3/3 | 394.585 | 852.323 | 1.177
poor / joint_best / joint_best | 2/3 | 397.641 | 852.323 | -
poor / joint_poor / joint_poor | 1/3 | 408.826 | 811.620 | -
poor / off / best | 1/3 | 424.263 | 823.739 | -
poor / off / off | 3/3 | 540.212 | 770.775 | 0.860
poor / off / poor | 1/3 | 424.632 | 852.329 | -
poor / poor / best | 2/3 | 404.534 | 813.649 | -
poor / poor / off | 3/3 | 754.950 | 770.775 | 0.615
poor / poor / poor | 2/3 | 394.823 | 852.323 | -

Batch 1, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 2/3 | 631.425 | 854.573 | -
best / best / off | 2/3 | 973.247 | 773.307 | -
best / best / poor | 2/3 | 653.091 | 814.292 | -
best / joint_best / joint_best | 2/3 | 627.307 | 854.573 | -
best / joint_poor / joint_poor | 2/3 | 653.274 | 814.292 | -
best / off / best | 1/3 | 684.770 | 854.579 | -
best / off / off | 3/3 | 1007.607 | 773.307 | 0.937
best / off / poor | 1/3 | 685.305 | 823.792 | -
best / poor / best | 2/3 | 628.212 | 854.573 | -
best / poor / off | 2/3 | 1454.462 | 773.307 | -
best / poor / poor | 2/3 | 652.832 | 814.292 | -
off / best / best | 2/3 | 454.930 | 847.509 | -
off / best / off | 2/3 | 908.960 | 766.247 | -
off / best / poor | 2/3 | 478.266 | 812.149 | -
off / off / best | 2/3 | 516.551 | 846.633 | -
off / off / off | 3/3 | 943.801 | 766.247 | 1.000
off / off / poor | 2/3 | 514.637 | 815.989 | -
off / poor / best | 2/3 | 454.800 | 847.509 | -
off / poor / off | 2/3 | 1389.806 | 766.247 | -
off / poor / poor | 2/3 | 478.821 | 812.149 | -
poor / best / best | 3/3 | 805.738 | 812.042 | 1.171
poor / best / off | 3/3 | 1063.183 | 771.057 | 0.887
poor / best / poor | 3/3 | 782.286 | 852.323 | 1.206
poor / joint_best / joint_best | 3/3 | 783.402 | 852.323 | 1.204
poor / joint_poor / joint_poor | 3/3 | 804.065 | 812.042 | 1.173
poor / off / best | 3/3 | 839.069 | 821.667 | 1.124
poor / off / off | 3/3 | 1096.169 | 771.057 | 0.860
poor / off / poor | 3/3 | 839.521 | 852.329 | 1.123
poor / poor / best | 3/3 | 805.194 | 812.042 | 1.171
poor / poor / off | 3/3 | 1544.419 | 771.057 | 0.611
poor / poor / poor | 3/3 | 781.567 | 852.323 | 1.207

Batch 4, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 347.247 | 911.467 | 0.762
best / best / off | 3/3 | 334.312 | 767.670 | 0.788
best / best / poor | 3/3 | 339.324 | 783.614 | 0.779
best / joint_best / joint_best | 3/3 | 338.438 | 783.614 | 0.781
best / joint_poor / joint_poor | 3/3 | 349.611 | 775.327 | 0.756
best / off / best | 3/3 | 363.487 | 911.467 | 0.729
best / off / off | 3/3 | 363.060 | 767.670 | 0.728
best / off / poor | 3/3 | 367.417 | 783.614 | 0.720
best / poor / best | 3/3 | 347.859 | 911.467 | 0.760
best / poor / off | 3/3 | 333.783 | 767.670 | 0.796
best / poor / poor | 3/3 | 338.457 | 783.614 | 0.781
off / best / best | 2/3 | 254.159 | 902.842 | -
off / best / off | 2/3 | 236.723 | 760.045 | -
off / best / poor | 2/3 | 256.153 | 767.702 | -
off / off / best | 3/3 | 272.545 | 902.842 | 0.970
off / off / off | 3/3 | 264.457 | 760.045 | 1.000
off / off / poor | 3/3 | 273.362 | 767.702 | 0.971
off / poor / best | 1/3 | 254.093 | 902.842 | -
off / poor / off | 2/3 | 236.368 | 760.045 | -
off / poor / poor | 1/3 | 255.070 | 767.702 | -
poor / best / best | 1/3 | 433.607 | 909.217 | -
poor / best / off | 2/3 | 422.820 | 765.420 | -
poor / best / poor | 1/3 | 424.917 | 781.364 | -
poor / joint_best / joint_best | 2/3 | 425.352 | 781.364 | -
poor / joint_poor / joint_poor | 2/3 | 433.788 | 909.217 | -
poor / off / best | 1/3 | 451.046 | 909.217 | -
poor / off / off | 3/3 | 451.230 | 765.420 | 0.588
poor / off / poor | 1/3 | 452.933 | 781.364 | -
poor / poor / best | 2/3 | 434.154 | 909.217 | -
poor / poor / off | 2/3 | 423.041 | 765.420 | -
poor / poor / poor | 2/3 | 424.725 | 781.364 | -

Batch 4, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 1/3 | 690.438 | 911.468 | -
best / best / off | 2/3 | 669.923 | 770.040 | -
best / best / poor | 1/3 | 673.398 | 792.616 | -
best / joint_best / joint_best | 2/3 | 674.443 | 792.616 | -
best / joint_poor / joint_poor | 2/3 | 690.754 | 779.828 | -
best / off / best | 1/3 | 723.721 | 911.468 | -
best / off / off | 3/3 | 725.897 | 770.040 | 0.741
best / off / poor | 1/3 | 731.544 | 792.616 | -
best / poor / best | 1/3 | 691.534 | 911.468 | -
best / poor / off | 2/3 | 670.575 | 770.040 | -
best / poor / poor | 1/3 | 675.196 | 792.616 | -
off / best / best | 2/3 | 503.285 | 902.843 | -
off / best / off | 3/3 | 476.599 | 762.415 | 1.129
off / best / poor | 2/3 | 489.148 | 784.991 | -
off / off / best | 3/3 | 542.902 | 902.843 | 0.991
off / off / off | 3/3 | 538.210 | 762.415 | 1.000
off / off / poor | 3/3 | 550.631 | 784.991 | 0.978
off / poor / best | 3/3 | 504.623 | 902.843 | 1.065
off / poor / off | 2/3 | 476.554 | 762.415 | -
off / poor / poor | 3/3 | 488.780 | 784.991 | 1.101
poor / best / best | 0/3 | 864.515 | 777.578 | -
poor / best / off | 1/3 | 846.588 | 767.790 | -
poor / best / poor | 0/3 | 845.125 | 790.366 | -
poor / joint_best / joint_best | 0/3 | 846.781 | 790.366 | -
poor / joint_poor / joint_poor | 0/3 | 866.289 | 777.578 | -
poor / off / best | 0/3 | 895.546 | 777.578 | -
poor / off / off | 3/3 | 901.052 | 767.790 | 0.598
poor / off / poor | 0/3 | 901.136 | 790.366 | -
poor / poor / best | 0/3 | 864.210 | 777.578 | -
poor / poor / off | 1/3 | 846.263 | 767.790 | -
poor / poor / poor | 0/3 | 845.215 | 790.366 | -

Batch 4, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 1/3 | 348.970 | 913.755 | -
best / best / off | 0/3 | 338.723 | 770.485 | -
best / best / poor | 1/3 | 342.557 | 811.185 | -
best / joint_best / joint_best | 1/3 | 342.611 | 811.185 | -
best / joint_poor / joint_poor | 1/3 | 348.594 | 913.755 | -
best / off / best | 1/3 | 363.989 | 913.755 | -
best / off / off | 3/3 | 367.845 | 770.485 | 0.748
best / off / poor | 1/3 | 370.039 | 811.185 | -
best / poor / best | 1/3 | 349.094 | 913.755 | -
best / poor / off | 0/3 | 339.816 | 770.485 | -
best / poor / poor | 1/3 | 341.966 | 811.185 | -
off / best / best | 1/3 | 255.517 | 906.380 | -
off / best / off | 1/3 | 243.910 | 762.860 | -
off / best / poor | 1/3 | 249.009 | 803.560 | -
off / off / best | 1/3 | 273.015 | 906.380 | -
off / off / off | 3/3 | 275.263 | 762.860 | 1.000
off / off / poor | 1/3 | 280.249 | 803.560 | -
off / poor / best | 1/3 | 255.612 | 906.380 | -
off / poor / off | 1/3 | 243.506 | 762.860 | -
off / poor / poor | 1/3 | 249.336 | 803.560 | -
poor / best / best | 0/3 | 430.195 | 789.864 | -
poor / best / off | 2/3 | 432.753 | 768.235 | -
poor / best / poor | 0/3 | 428.750 | 808.935 | -
poor / joint_best / joint_best | 0/3 | 428.257 | 808.935 | -
poor / joint_poor / joint_poor | 0/3 | 434.922 | 789.864 | -
poor / off / best | 1/3 | 451.610 | 789.864 | -
poor / off / off | 3/3 | 456.753 | 768.235 | 0.598
poor / off / poor | 1/3 | 455.015 | 808.935 | -
poor / poor / best | 0/3 | 435.091 | 789.864 | -
poor / poor / off | 2/3 | 431.792 | 768.235 | -
poor / poor / poor | 0/3 | 423.816 | 808.935 | -

Batch 4, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 688.801 | 807.471 | -
best / best / off | 0/3 | 674.453 | 771.057 | -
best / best / poor | 0/3 | 674.848 | 834.189 | -
best / joint_best / joint_best | 1/3 | 674.793 | 834.189 | -
best / joint_poor / joint_poor | 0/3 | 691.661 | 913.756 | -
best / off / best | 0/3 | 722.815 | 807.471 | -
best / off / off | 3/3 | 734.055 | 771.057 | 0.750
best / off / poor | 0/3 | 731.019 | 834.189 | -
best / poor / best | 0/3 | 689.147 | 807.471 | -
best / poor / off | 0/3 | 674.326 | 771.057 | -
best / poor / poor | 0/3 | 673.431 | 834.189 | -
off / best / best | 3/3 | 504.255 | 800.732 | 1.091
off / best / off | 3/3 | 487.640 | 763.432 | 1.129
off / best / poor | 3/3 | 490.280 | 824.546 | 1.123
off / off / best | 2/3 | 540.588 | 800.732 | -
off / off / off | 3/3 | 550.628 | 763.432 | 1.000
off / off / poor | 2/3 | 550.185 | 824.546 | -
off / poor / best | 3/3 | 504.317 | 800.732 | 1.090
off / poor / off | 3/3 | 488.363 | 763.432 | 1.126
off / poor / poor | 3/3 | 490.223 | 824.546 | 1.123
poor / best / best | 1/3 | 854.274 | 911.506 | -
poor / best / off | 1/3 | 851.191 | 768.807 | -
poor / best / poor | 1/3 | 836.199 | 831.939 | -
poor / joint_best / joint_best | 1/3 | 837.921 | 831.939 | -
poor / joint_poor / joint_poor | 1/3 | 851.873 | 911.506 | -
poor / off / best | 0/3 | 885.291 | 911.506 | -
poor / off / off | 3/3 | 908.443 | 768.807 | 0.602
poor / off / poor | 0/3 | 890.876 | 831.939 | -
poor / poor / best | 1/3 | 853.654 | 911.506 | -
poor / poor / off | 1/3 | 850.514 | 768.807 | -
poor / poor / poor | 1/3 | 837.492 | 831.939 | -

Batch 4, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 350.140 | 937.017 | 2.325
best / best / off | 3/3 | 654.191 | 800.869 | 1.245
best / best / poor | 3/3 | 342.106 | 947.208 | 2.380
best / joint_best / joint_best | 2/3 | 342.178 | 947.208 | -
best / joint_poor / joint_poor | 2/3 | 349.689 | 937.017 | -
best / off / best | 2/3 | 365.650 | 964.017 | -
best / off / off | 3/3 | 865.841 | 811.856 | 0.940
best / off / poor | 2/3 | 367.999 | 947.208 | -
best / poor / best | 3/3 | 349.936 | 937.017 | 2.327
best / poor / off | 3/3 | 674.323 | 800.869 | 1.207
best / poor / poor | 3/3 | 342.015 | 947.208 | 2.381
off / best / best | 3/3 | 257.349 | 928.767 | 3.164
off / best / off | 2/3 | 593.707 | 791.697 | -
off / best / poor | 3/3 | 248.682 | 938.964 | 3.274
off / off / best | 2/3 | 273.767 | 955.392 | -
off / off / off | 3/3 | 814.201 | 801.967 | 1.000
off / off / poor | 2/3 | 278.199 | 938.964 | -
off / poor / best | 3/3 | 256.729 | 928.767 | 3.171
off / poor / off | 2/3 | 671.857 | 791.697 | -
off / poor / poor | 3/3 | 248.613 | 938.964 | 3.275
poor / best / best | 2/3 | 431.994 | 934.767 | -
poor / best / off | 2/3 | 733.813 | 797.708 | -
poor / best / poor | 2/3 | 422.944 | 944.958 | -
poor / joint_best / joint_best | 2/3 | 422.953 | 944.958 | -
poor / joint_poor / joint_poor | 2/3 | 431.218 | 867.923 | -
poor / off / best | 2/3 | 447.082 | 961.767 | -
poor / off / off | 3/3 | 954.528 | 809.606 | 0.853
poor / off / poor | 2/3 | 449.974 | 944.958 | -
poor / poor / best | 2/3 | 430.697 | 934.767 | -
poor / poor / off | 2/3 | 811.302 | 797.708 | -
poor / poor / poor | 2/3 | 424.463 | 944.958 | -

Batch 4, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 2/3 | 694.439 | 874.770 | -
best / best / off | 3/3 | 1328.183 | 804.863 | 1.271
best / best / poor | 2/3 | 674.546 | 947.209 | -
best / joint_best / joint_best | 2/3 | 675.032 | 947.209 | -
best / joint_poor / joint_poor | 2/3 | 690.819 | 937.018 | -
best / off / best | 2/3 | 723.282 | 902.293 | -
best / off / off | 3/3 | 1797.105 | 821.967 | 0.940
best / off / poor | 2/3 | 727.035 | 947.209 | -
best / poor / best | 2/3 | 693.680 | 874.770 | -
best / poor / off | 2/3 | 1495.517 | 804.863 | -
best / poor / poor | 2/3 | 674.029 | 947.209 | -
off / best / best | 3/3 | 508.003 | 928.768 | 3.324
off / best / off | 3/3 | 1235.904 | 796.976 | 1.366
off / best / poor | 3/3 | 489.664 | 938.965 | 3.448
off / off / best | 2/3 | 542.647 | 955.393 | -
off / off / off | 3/3 | 1688.582 | 813.670 | 1.000
off / off / poor | 2/3 | 548.665 | 938.965 | -
off / poor / best | 3/3 | 507.879 | 928.768 | 3.325
off / poor / off | 3/3 | 1279.943 | 796.976 | 1.319
off / poor / poor | 3/3 | 488.600 | 938.965 | 3.456
poor / best / best | 1/3 | 857.270 | 934.768 | -
poor / best / off | 1/3 | 1507.683 | 802.613 | -
poor / best / poor | 1/3 | 838.824 | 944.959 | -
poor / joint_best / joint_best | 2/3 | 838.420 | 944.959 | -
poor / joint_poor / joint_poor | 1/3 | 856.479 | 934.768 | -
poor / off / best | 2/3 | 886.475 | 961.768 | -
poor / off / off | 3/3 | 1976.463 | 819.717 | 0.854
poor / off / poor | 2/3 | 888.146 | 944.959 | -
poor / poor / best | 1/3 | 856.367 | 934.768 | -
poor / poor / off | 1/3 | 1533.377 | 802.613 | -
poor / poor / poor | 1/3 | 838.446 | 944.959 | -

Batch 4, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 1/3 | 354.999 | 1000.232 | -
best / best / off | 2/3 | 1156.345 | 874.759 | -
best / best / poor | 1/3 | 348.408 | 1083.743 | -
best / joint_best / joint_best | 1/3 | 349.319 | 1083.743 | -
best / joint_poor / joint_poor | 2/3 | 362.545 | 1000.232 | -
best / off / best | 3/3 | 383.209 | 1173.414 | 4.378
best / off / off | 3/3 | 1771.595 | 990.844 | 0.946
best / off / poor | 3/3 | 388.047 | 1147.918 | 4.323
best / poor / best | 2/3 | 362.539 | 1000.232 | -
best / poor / off | 1/3 | 1412.378 | 874.759 | -
best / poor / poor | 2/3 | 355.695 | 1083.743 | -
off / best / best | 3/3 | 262.607 | 993.051 | 6.388
off / best / off | 3/3 | 1065.717 | 867.793 | 1.575
off / best / poor | 3/3 | 256.396 | 1075.868 | 6.543
off / off / best | 3/3 | 293.092 | 1165.664 | 5.724
off / off / off | 3/3 | 1677.659 | 983.878 | 1.000
off / off / poor | 3/3 | 298.585 | 1140.293 | 5.619
off / poor / best | 3/3 | 270.186 | 993.051 | 6.209
off / poor / off | 3/3 | 1327.499 | 867.793 | 1.264
off / poor / poor | 3/3 | 263.972 | 1075.868 | 6.355
poor / best / best | 2/3 | 440.722 | 1000.801 | -
poor / best / off | 1/3 | 1305.174 | 872.783 | -
poor / best / poor | 2/3 | 440.429 | 1082.487 | -
poor / joint_best / joint_best | 2/3 | 433.153 | 1082.487 | -
poor / joint_poor / joint_poor | 1/3 | 454.615 | 1000.801 | -
poor / off / best | 2/3 | 466.622 | 1171.164 | -
poor / off / off | 3/3 | 1919.798 | 988.594 | 0.873
poor / off / poor | 2/3 | 471.105 | 1145.668 | -
poor / poor / best | 1/3 | 447.384 | 1000.801 | -
poor / poor / off | 2/3 | 1561.729 | 872.783 | -
poor / poor / poor | 1/3 | 441.083 | 1082.487 | -

Batch 4, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 1/3 | 699.766 | 1006.206 | -
best / best / off | 1/3 | 2366.592 | 882.234 | -
best / best / poor | 1/3 | 681.210 | 1083.744 | -
best / joint_best / joint_best | 1/3 | 681.924 | 1083.744 | -
best / joint_poor / joint_poor | 1/3 | 702.942 | 1013.544 | -
best / off / best | 2/3 | 742.423 | 1179.569 | -
best / off / off | 3/3 | 3626.264 | 1011.211 | 0.950
best / off / poor | 2/3 | 748.866 | 1147.919 | -
best / poor / best | 2/3 | 707.531 | 1006.206 | -
best / poor / off | 2/3 | 2909.994 | 882.234 | -
best / poor / poor | 2/3 | 688.474 | 1083.744 | -
off / best / best | 2/3 | 517.197 | 998.599 | -
off / best / off | 2/3 | 2223.606 | 875.174 | -
off / best / poor | 2/3 | 498.458 | 1075.869 | -
off / off / best | 2/3 | 564.464 | 1171.683 | -
off / off / off | 3/3 | 3443.518 | 1004.152 | 1.000
off / off / poor | 2/3 | 569.617 | 1140.294 | -
off / poor / best | 2/3 | 524.299 | 998.599 | -
off / poor / off | 2/3 | 2734.394 | 875.174 | -
off / poor / poor | 2/3 | 505.245 | 1075.869 | -
poor / best / best | 2/3 | 868.592 | 1007.474 | -
poor / best / off | 1/3 | 2911.950 | 879.984 | -
poor / best / poor | 2/3 | 850.700 | 1082.488 | -
poor / joint_best / joint_best | 2/3 | 847.541 | 1082.488 | -
poor / joint_poor / joint_poor | 2/3 | 873.034 | 1013.544 | -
poor / off / best | 1/3 | 906.759 | 1177.319 | -
poor / off / off | 3/3 | 3926.701 | 1008.961 | 0.878
poor / off / poor | 1/3 | 911.113 | 1145.669 | -
poor / poor / best | 2/3 | 873.347 | 1007.474 | -
poor / poor / off | 1/3 | 3215.559 | 879.984 | -
poor / poor / poor | 2/3 | 854.908 | 1082.488 | -

Batch 8, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 2/3 | 344.440 | 1056.376 | -
best / best / off | 1/3 | 336.287 | 771.488 | -
best / best / poor | 2/3 | 340.906 | 802.759 | -
best / joint_best / joint_best | 2/3 | 341.007 | 802.759 | -
best / joint_poor / joint_poor | 2/3 | 345.227 | 786.095 | -
best / off / best | 1/3 | 359.451 | 1056.376 | -
best / off / off | 3/3 | 364.527 | 771.488 | 0.746
best / off / poor | 1/3 | 367.619 | 802.759 | -
best / poor / best | 1/3 | 345.543 | 1056.376 | -
best / poor / off | 1/3 | 337.178 | 771.488 | -
best / poor / poor | 1/3 | 341.246 | 802.759 | -
off / best / best | 3/3 | 254.588 | 778.470 | 1.071
off / best / off | 3/3 | 240.841 | 763.863 | 1.124
off / best / poor | 3/3 | 249.078 | 795.134 | 1.082
off / off / best | 3/3 | 272.683 | 778.470 | 0.999
off / off / off | 3/3 | 269.431 | 763.863 | 1.000
off / off / poor | 3/3 | 279.776 | 795.134 | 0.982
off / poor / best | 3/3 | 255.061 | 778.470 | 1.066
off / poor / off | 3/3 | 241.288 | 763.863 | 1.128
off / poor / poor | 3/3 | 249.802 | 795.134 | 1.082
poor / best / best | 0/3 | 430.828 | 1054.126 | -
poor / best / off | 1/3 | 424.356 | 769.238 | -
poor / best / poor | 0/3 | 426.615 | 800.509 | -
poor / joint_best / joint_best | 0/3 | 426.285 | 800.509 | -
poor / joint_poor / joint_poor | 1/3 | 430.814 | 783.845 | -
poor / off / best | 2/3 | 443.666 | 1054.126 | -
poor / off / off | 3/3 | 450.596 | 769.238 | 0.597
poor / off / poor | 2/3 | 452.688 | 800.509 | -
poor / poor / best | 0/3 | 430.707 | 1054.126 | -
poor / poor / off | 1/3 | 423.201 | 769.238 | -
poor / poor / poor | 0/3 | 426.404 | 800.509 | -

Batch 8, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 1/3 | 685.693 | 1056.378 | -
best / best / off | 0/3 | 670.251 | 772.289 | -
best / best / poor | 1/3 | 674.329 | 834.537 | -
best / joint_best / joint_best | 1/3 | 672.771 | 834.537 | -
best / joint_poor / joint_poor | 1/3 | 687.779 | 1056.378 | -
best / off / best | 0/3 | 717.774 | 1056.378 | -
best / off / off | 3/3 | 726.058 | 772.289 | 0.753
best / off / poor | 0/3 | 727.779 | 834.537 | -
best / poor / best | 1/3 | 686.191 | 1056.378 | -
best / poor / off | 0/3 | 670.078 | 772.289 | -
best / poor / poor | 1/3 | 673.089 | 834.537 | -
off / best / best | 2/3 | 501.813 | 797.683 | -
off / best / off | 2/3 | 482.426 | 764.664 | -
off / best / poor | 2/3 | 491.476 | 825.021 | -
off / off / best | 2/3 | 535.816 | 797.683 | -
off / off / off | 3/3 | 543.206 | 764.664 | 1.000
off / off / poor | 2/3 | 549.899 | 825.021 | -
off / poor / best | 2/3 | 503.272 | 797.683 | -
off / poor / off | 2/3 | 478.127 | 764.664 | -
off / poor / poor | 2/3 | 488.614 | 825.021 | -
poor / best / best | 2/3 | 849.441 | 804.468 | -
poor / best / off | 1/3 | 849.607 | 770.039 | -
poor / best / poor | 2/3 | 845.127 | 832.287 | -
poor / joint_best / joint_best | 2/3 | 842.420 | 832.287 | -
poor / joint_poor / joint_poor | 2/3 | 854.915 | 1054.128 | -
poor / off / best | 2/3 | 887.130 | 804.468 | -
poor / off / off | 3/3 | 905.985 | 770.039 | 0.602
poor / off / poor | 2/3 | 897.673 | 832.287 | -
poor / poor / best | 2/3 | 853.817 | 804.468 | -
poor / poor / off | 1/3 | 849.068 | 770.039 | -
poor / poor / poor | 2/3 | 843.654 | 832.287 | -

Batch 8, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 2/3 | 346.326 | 821.384 | -
best / best / off | 1/3 | 358.611 | 775.491 | -
best / best / poor | 2/3 | 336.617 | 865.439 | -
best / joint_best / joint_best | 2/3 | 335.672 | 865.439 | -
best / joint_poor / joint_poor | 0/3 | 345.965 | 821.384 | -
best / off / best | 0/3 | 360.820 | 819.849 | -
best / off / off | 3/3 | 393.171 | 775.491 | 0.904
best / off / poor | 0/3 | 362.789 | 865.439 | -
best / poor / best | 0/3 | 345.993 | 821.384 | -
best / poor / off | 0/3 | 366.943 | 775.491 | -
best / poor / poor | 0/3 | 336.384 | 865.439 | -
off / best / best | 3/3 | 254.857 | 813.533 | 1.395
off / best / off | 2/3 | 320.698 | 767.866 | -
off / best / poor | 3/3 | 245.506 | 857.076 | 1.448
off / off / best | 3/3 | 273.064 | 815.771 | 1.302
off / off / off | 3/3 | 355.611 | 767.866 | 1.000
off / off / poor | 3/3 | 275.084 | 857.076 | 1.293
off / poor / best | 2/3 | 254.342 | 813.533 | -
off / poor / off | 2/3 | 323.910 | 767.866 | -
off / poor / poor | 2/3 | 244.797 | 857.076 | -
poor / best / best | 3/3 | 431.974 | 819.134 | 0.823
poor / best / off | 2/3 | 424.634 | 773.241 | -
poor / best / poor | 3/3 | 422.874 | 863.189 | 0.841
poor / joint_best / joint_best | 2/3 | 422.046 | 863.189 | -
poor / joint_poor / joint_poor | 3/3 | 432.563 | 1059.419 | 0.822
poor / off / best | 2/3 | 447.771 | 818.009 | -
poor / off / off | 3/3 | 456.085 | 773.241 | 0.778
poor / off / poor | 2/3 | 447.689 | 863.189 | -
poor / poor / best | 2/3 | 431.988 | 819.134 | -
poor / poor / off | 2/3 | 427.175 | 773.241 | -
poor / poor / poor | 2/3 | 422.044 | 863.189 | -

Batch 8, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 686.253 | 1061.671 | -
best / best / off | 0/3 | 787.466 | 777.088 | -
best / best / poor | 0/3 | 667.872 | 880.160 | -
best / joint_best / joint_best | 0/3 | 666.908 | 880.160 | -
best / joint_poor / joint_poor | 0/3 | 685.150 | 830.988 | -
best / off / best | 0/3 | 715.896 | 1061.671 | -
best / off / off | 3/3 | 863.553 | 777.088 | 0.910
best / off / poor | 0/3 | 723.319 | 880.160 | -
best / poor / best | 0/3 | 686.235 | 1061.671 | -
best / poor / off | 0/3 | 789.911 | 777.088 | -
best / poor / poor | 0/3 | 667.066 | 880.160 | -
off / best / best | 1/3 | 504.914 | 827.906 | -
off / best / off | 2/3 | 709.855 | 769.463 | -
off / best / poor | 1/3 | 484.948 | 872.992 | -
off / off / best | 2/3 | 540.494 | 827.906 | -
off / off / off | 3/3 | 785.367 | 769.463 | 1.000
off / off / poor | 2/3 | 542.886 | 872.992 | -
off / poor / best | 1/3 | 503.812 | 827.906 | -
off / poor / off | 1/3 | 727.095 | 769.463 | -
off / poor / poor | 1/3 | 483.513 | 872.992 | -
poor / best / best | 2/3 | 837.680 | 878.718 | -
poor / best / off | 2/3 | 908.029 | 774.838 | -
poor / best / poor | 2/3 | 857.459 | 828.667 | -
poor / joint_best / joint_best | 2/3 | 837.535 | 878.718 | -
poor / joint_poor / joint_poor | 2/3 | 859.529 | 828.667 | -
poor / off / best | 2/3 | 888.255 | 878.718 | -
poor / off / off | 3/3 | 987.462 | 774.838 | 0.795
poor / off / poor | 2/3 | 891.202 | 827.214 | -
poor / poor / best | 2/3 | 836.334 | 878.718 | -
poor / poor / off | 2/3 | 927.228 | 774.838 | -
poor / poor / poor | 2/3 | 856.641 | 828.667 | -

Batch 8, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 2/3 | 355.660 | 1179.815 | -
best / best / off | 1/3 | 1181.418 | 904.604 | -
best / best / poor | 2/3 | 349.612 | 1128.959 | -
best / joint_best / joint_best | 2/3 | 349.265 | 1128.959 | -
best / joint_poor / joint_poor | 2/3 | 359.891 | 1045.058 | -
best / off / best | 2/3 | 378.855 | 1233.815 | -
best / off / off | 3/3 | 1649.344 | 928.148 | 0.935
best / off / poor | 2/3 | 383.625 | 1128.578 | -
best / poor / best | 2/3 | 359.419 | 1179.815 | -
best / poor / off | 2/3 | 1311.271 | 904.604 | -
best / poor / poor | 2/3 | 351.502 | 1128.959 | -
off / best / best | 2/3 | 265.197 | 1037.706 | -
off / best / off | 2/3 | 1135.204 | 896.979 | -
off / best / poor | 2/3 | 257.119 | 1120.346 | -
off / off / best | 3/3 | 287.863 | 1091.819 | 5.362
off / off / off | 3/3 | 1543.634 | 919.886 | 1.000
off / off / poor | 3/3 | 292.428 | 1119.964 | 5.279
off / poor / best | 2/3 | 267.090 | 1037.706 | -
off / poor / off | 2/3 | 1204.172 | 896.979 | -
off / poor / poor | 2/3 | 258.524 | 1120.346 | -
poor / best / best | 2/3 | 443.892 | 1178.565 | -
poor / best / off | 3/3 | 1349.480 | 902.354 | 1.141
poor / best / poor | 2/3 | 436.925 | 1126.709 | -
poor / joint_best / joint_best | 1/3 | 437.976 | 1126.709 | -
poor / joint_poor / joint_poor | 3/3 | 447.836 | 1042.808 | 3.445
poor / off / best | 2/3 | 464.726 | 1231.565 | -
poor / off / off | 3/3 | 1817.625 | 925.898 | 0.849
poor / off / poor | 2/3 | 470.967 | 1126.328 | -
poor / poor / best | 3/3 | 447.393 | 1178.565 | 3.450
poor / poor / off | 2/3 | 1478.822 | 902.354 | -
poor / poor / poor | 3/3 | 440.293 | 1126.709 | 3.506

Batch 8, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 1/3 | 700.051 | 1179.817 | -
best / best / off | 0/3 | 2435.931 | 917.077 | -
best / best / poor | 1/3 | 680.262 | 1128.961 | -
best / joint_best / joint_best | 1/3 | 680.980 | 1128.961 | -
best / joint_poor / joint_poor | 0/3 | 702.963 | 1053.798 | -
best / off / best | 0/3 | 737.003 | 1233.817 | -
best / off / off | 3/3 | 3427.700 | 952.375 | 0.936
best / off / poor | 0/3 | 740.911 | 1128.580 | -
best / poor / best | 0/3 | 701.750 | 1179.817 | -
best / poor / off | 1/3 | 2715.434 | 917.077 | -
best / poor / poor | 0/3 | 681.541 | 1128.961 | -
off / best / best | 2/3 | 512.338 | 1046.435 | -
off / best / off | 2/3 | 2221.070 | 909.452 | -
off / best / poor | 2/3 | 495.281 | 1120.348 | -
off / off / best | 2/3 | 559.461 | 1101.267 | -
off / off / off | 3/3 | 3206.858 | 944.488 | 1.000
off / off / poor | 2/3 | 561.739 | 1119.966 | -
off / poor / best | 2/3 | 516.350 | 1046.435 | -
off / poor / off | 3/3 | 2499.925 | 909.452 | 1.283
off / poor / poor | 2/3 | 500.499 | 1120.348 | -
poor / best / best | 1/3 | 873.445 | 1178.567 | -
poor / best / off | 2/3 | 2826.125 | 914.827 | -
poor / best / poor | 1/3 | 853.821 | 1126.711 | -
poor / joint_best / joint_best | 1/3 | 853.993 | 1126.711 | -
poor / joint_poor / joint_poor | 1/3 | 872.918 | 1051.548 | -
poor / off / best | 1/3 | 907.947 | 1231.567 | -
poor / off / off | 3/3 | 3767.408 | 950.125 | 0.851
poor / off / poor | 1/3 | 912.138 | 1126.330 | -
poor / poor / best | 1/3 | 876.290 | 1178.567 | -
poor / poor / off | 1/3 | 3056.966 | 914.827 | -
poor / poor / poor | 1/3 | 857.320 | 1126.711 | -

Batch 8, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 1/3 | 383.658 | 1329.240 | -
best / best / off | 2/3 | 2091.719 | 1054.964 | -
best / best / poor | 1/3 | 375.028 | 1422.740 | -
best / joint_best / joint_best | 1/3 | 374.058 | 1422.740 | -
best / joint_poor / joint_poor | 1/3 | 395.476 | 1329.240 | -
best / off / best | 1/3 | 426.552 | 1678.740 | -
best / off / off | 3/3 | 3401.064 | 1288.016 | 0.948
best / off / poor | 1/3 | 429.234 | 1601.740 | -
best / poor / best | 1/3 | 394.033 | 1329.240 | -
best / poor / off | 1/3 | 2501.445 | 1054.964 | -
best / poor / poor | 1/3 | 385.026 | 1422.740 | -
off / best / best | 2/3 | 286.364 | 1323.365 | -
off / best / off | 1/3 | 1924.670 | 1048.271 | -
off / best / poor | 2/3 | 283.302 | 1413.865 | -
off / off / best | 2/3 | 331.471 | 1669.865 | -
off / off / off | 3/3 | 3225.836 | 1281.050 | 1.000
off / off / poor | 2/3 | 338.428 | 1594.365 | -
off / poor / best | 1/3 | 298.500 | 1323.365 | -
off / poor / off | 1/3 | 2334.775 | 1048.271 | -
off / poor / poor | 1/3 | 294.440 | 1413.865 | -
poor / best / best | 0/3 | 474.630 | 1327.490 | -
poor / best / off | 2/3 | 2376.316 | 1053.261 | -
poor / best / poor | 0/3 | 467.603 | 1418.990 | -
poor / joint_best / joint_best | 0/3 | 467.942 | 1418.990 | -
poor / joint_poor / joint_poor | 0/3 | 477.087 | 1327.490 | -
poor / off / best | 0/3 | 516.399 | 1676.990 | -
poor / off / off | 3/3 | 3685.772 | 1285.766 | 0.876
poor / off / poor | 0/3 | 521.927 | 1599.490 | -
poor / poor / best | 2/3 | 478.759 | 1327.490 | -
poor / poor / off | 0/3 | 2515.355 | 1053.261 | -
poor / poor / poor | 2/3 | 472.035 | 1418.990 | -

Batch 8, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 2/3 | 728.093 | 1312.984 | -
best / best / off | 3/3 | 4382.587 | 1066.804 | 1.509
best / best / poor | 2/3 | 707.340 | 1422.742 | -
best / joint_best / joint_best | 2/3 | 711.523 | 1422.742 | -
best / joint_poor / joint_poor | 2/3 | 737.677 | 1329.242 | -
best / off / best | 2/3 | 782.468 | 1660.984 | -
best / off / off | 3/3 | 6975.020 | 1325.332 | 0.949
best / off / poor | 2/3 | 789.378 | 1601.742 | -
best / poor / best | 2/3 | 737.518 | 1312.984 | -
best / poor / off | 2/3 | 5113.327 | 1066.804 | -
best / poor / poor | 2/3 | 718.346 | 1422.742 | -
off / best / best | 3/3 | 537.510 | 1323.367 | 12.307
off / best / off | 2/3 | 3914.624 | 1060.506 | -
off / best / poor | 3/3 | 521.573 | 1413.867 | 12.683
off / off / best | 2/3 | 600.548 | 1669.867 | -
off / off / off | 3/3 | 6614.971 | 1319.034 | 1.000
off / off / poor | 2/3 | 606.571 | 1594.367 | -
off / poor / best | 2/3 | 548.690 | 1323.367 | -
off / poor / off | 2/3 | 4773.326 | 1060.506 | -
off / poor / poor | 2/3 | 534.012 | 1413.867 | -
poor / best / best | 1/3 | 901.752 | 1327.492 | -
poor / best / off | 0/3 | 4840.742 | 1064.554 | -
poor / best / poor | 1/3 | 884.085 | 1418.992 | -
poor / joint_best / joint_best | 1/3 | 882.617 | 1418.992 | -
poor / joint_poor / joint_poor | 1/3 | 910.179 | 1327.492 | -
poor / off / best | 1/3 | 956.232 | 1676.992 | -
poor / off / off | 3/3 | 7554.202 | 1323.082 | 0.876
poor / off / poor | 1/3 | 963.015 | 1599.492 | -
poor / poor / best | 1/3 | 910.975 | 1327.492 | -
poor / poor / off | 1/3 | 5700.514 | 1064.554 | -
poor / poor / poor | 1/3 | 893.794 | 1418.992 | -

## Source and provenance
Study: 20261116_ax_reference_v1
Source and dataset hashes: ../SNAPSHOT_SHA256.json; frozen plans include prior selection/trial hashes.
Raw timings, numerical errors and dtype audits: calibration-*.json and confirmation-*.json.
Natural-task outputs: quality-*.json. Training and checkpoint hashes: training.json.
No test score is used to select configurations. Diagnostic results are retained.
