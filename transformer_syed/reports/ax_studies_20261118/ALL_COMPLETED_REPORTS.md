# Completed Ax studies: combined report
Prepared November 23, 2026. This is a snapshot of completed reports.
SMS spam FP16/FP32 are complete and included. Synthetic serving timings are separate from one-label classification quality.
COMPLETE denotes measurement coverage, not universal numerical, token, or task-quality acceptance.
The combined PDF is a 15-page illustrated hyperparameter report. Full report text remains in the combined Markdown; original PDFs and measurements are preserved in the ZIP.
Plots, exact settings and every plotted value are included as figures/ and TUNING_*.csv; E2E_TRANSFER.csv retains exact transfer comparisons.
Rebuild with: install report-requirements.txt, then run python build_bundle.py. No experiment is rerun by this builder.
Combination tuning holds selected LoRA training settings fixed; a global joint optimum over training and serving is not established.

## Included reports
- Basketball FP32: transformer_syed/minGPT/experiments/ax_optimization/runs/20261116_ax_reference_v1/basketball_fp32/PERFORMANCE_REVIEW.pdf
- Basketball FP16: transformer_syed/minGPT/experiments/ax_optimization/runs/20261116_ax_reference_v1/basketball_fp16/PERFORMANCE_REVIEW.pdf
- E2E restaurants FP32: transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/PERFORMANCE_REVIEW.pdf
- E2E restaurants FP16: transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/PERFORMANCE_REVIEW.pdf
- SMS spam FP32: transformer_syed/minGPT/experiments/ax_optimization/runs/20261116_ax_reference_v1/spam_fp32/PERFORMANCE_REVIEW.pdf
- SMS spam FP16: transformer_syed/minGPT/experiments/ax_optimization/runs/20261116_ax_reference_v1/spam_fp16/PERFORMANCE_REVIEW.pdf
- E2E optimization comparison, both precisions: transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/OPTIMIZATION_COMPARISON.pdf

## Serving confirmation coverage
| Study | Passing parity | Parity mismatches |
|---|---:|---:|
| Basketball FP32 | 2226 | 6 |
| Basketball FP16 | 1514 | 718 |
| E2E restaurants FP32 | 2232 | 0 |
| E2E restaurants FP16 | 560 | 1672 |
| SMS spam FP32 | 2232 | 0 |
| SMS spam FP16 | 2217 | 15 |

## Does Basketball FP32 match Owen's hyperparameter search?
It shares the GPT-2 basketball task, FP32 with TF32 disabled, and use of Ax, but is not a matched replication.
Dataset verification: all three frozen basketball split files reproduce the hashes in Owen's saved reports when converted from LF to CRLF. The hash differences are line endings, not different split contents.

| Item | Current Basketball FP32 | Owen's saved multi_paradigm search |
|---|---|---|
| Objective | Validation NLL only; serving measured separately | Five objectives: validation loss, validation field correctness, inference time, training time, training memory |
| Search budget | 90 screening attempts at 1,200 examples; 25 full-budget attempts at 9,600 examples | 20 trials per optimization setup; 300 optimizer steps per trial |
| Seed handling | Search seed 42; top three candidates confirmed on 42/43/44 | Seed changes with trial index: 42 through 61 |
| Learning-rate range | 0.0001 to 0.001, logarithmic | 0.00001 to 0.003, logarithmic |
| Batch choices | Screening 4/8/16; full budget also 32 | 2/4/8/16 |
| Padded length | Fixed 128 | 128/256/512 |
| LoRA choices | Rank 2/4/8/16/32; alpha/rank 1/2/4; attention/all targets; dropout and weight decay searched | Rank 2/4/8/16/32; alpha 4/8/16/32/64 |
| Attention/cache | Serving factors after training selection | Separate benchmark optimization setups, including custom attention during training when enabled |
| Hardware | NVIDIA A30 | NVIDIA A100-SXM4-80GB |

Owen's search returns a predicted Pareto frontier, so it does not define one universal best configuration. The following examples use the lowest observed validation loss, not a Pareto-selected winner.

Current three-seed-selected LoRA configuration: {"alpha": 32.0, "batch": 4, "dropout": 0.04114217087360278, "length": 128, "lr": 0.0003674601086786985, "method": "lora", "microbatch": 4, "rank": 32, "scale": 1.0, "targets": "all", "weight_decay": 0.0}
Current selected three-seed mean validation NLL: 0.018012741871524778
parameter_report_lora.json: lowest observed validation-loss configuration {"alpha": 16.0, "batch_size": 8, "learning_rate": 0.0003900381491347341, "length": 128, "rank": 16}; validation loss 0.07298417959756509
parameter_report_lora_kvcache_flash.json: lowest observed validation-loss configuration {"alpha": 64.0, "batch_size": 8, "learning_rate": 0.0006792145653488365, "length": 128, "rank": 32}; validation loss 0.04134177534665664

The selected settings do not match exactly. Different objectives, training budgets, seeds, search spaces, and hardware prevent a direct claim that one search outperformed the other.
Sources: experiments/multi_paradigm/parameter_search.py and results/parameter_report*.json; current ax_selection.json, trial ledgers and frozen run sources.

================================================================================
# Basketball FP32
================================================================================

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


================================================================================
# Basketball FP16
================================================================================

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


================================================================================
# E2E restaurants FP32
================================================================================

# E2E restaurant generation: e2e_fp32
Status: COMPLETE

Contribution: measured integration of LoRA, a local FA1-derived prototype and KV caching; no new algorithm is claimed.
Best/poor means observed within a warm-started Ax Bayesian search. Equal example budgets do not imply equal updates.
FP32 precedes FP16; FP16 starts only after successful completion of the FP32 report gate.
FP16 means autocast with FP32 master parameters/gradients/AdamW state and stable reductions. TF32 is disabled in both policies.
Search selects by validation token NLL. Semantic slot accuracy is a separate measured generation objective.
Fact grading uses the pinned upstream E2E heuristic scorer; it allows paraphrases but is not a complete factuality judge.
Semantic error includes missing, added, wrong and repeated slot realizations. No exact reference-string requirement.
Human audits are exported but remain UNREVIEWED until independently annotated. Fluency is not established by slot accuracy.
Full fine-tuning has fewer search candidates; method-only superiority is not established.

## Training hyperparameter sensitivity
Ax uses 90 grid initialization trials plus 30 model-based screening attempts; nine finalists retrained at full budget plus 16 model-based full-budget attempts. Budgets use separate surrogates. Imported grid points were not proposed by Ax.
Microbatch and padded length are measured separately after selection; AdamW remains fixed.
Budget 1200: 120 observed candidates; best/worst validation NLL 1.59883/2.39251; ratio 1.496. This is NLL sensitivity, not an accuracy multiplier.
Best configuration: {"rank": 32, "scale": 4.0, "lr": 0.0006174240180376975, "targets": "all", "dropout": 0.0, "weight_decay": 0.1, "batch": 16, "microbatch": 8, "length": 256}
Poor configuration: {"rank": 2, "scale": 1.0, "lr": 0.0001, "targets": "attention", "dropout": 0.0, "weight_decay": 0.0, "batch": 8, "microbatch": 8, "length": 256}
Budget 9600: 30 observed candidates; best/worst validation NLL 1.49685/1.57221; ratio 1.050. This is NLL sensitivity, not an accuracy multiplier.
Best configuration: {"rank": 32, "scale": 1.0, "lr": 0.00024105828837838592, "targets": "all", "dropout": 0.0, "weight_decay": 0.1, "batch": 16, "microbatch": 2, "length": 256}
Poor configuration: {"rank": 32, "scale": 1.0, "lr": 0.0002452658582562582, "targets": "attention", "dropout": 0.009902585520565967, "weight_decay": 0.1, "batch": 16, "microbatch": 8, "length": 256}

## Does AdamW learning rate matter?
29 matched three-rate groups; median worst/best NLL ratio 1.151; median absolute NLL spread 0.250343.
Best-rate frequencies: {"0.001": 28, "0.0003": 1}
These screening contrasts fix rank, scale, target projections, seed, GPU class, example budget and sample stream. One seed and checkpoint selection limit causal/generalization claims. AdamW itself is held fixed.

## Different user priorities
TRAINING_PARETO.csv separates validation NLL, total successful-update compute and peak allocated training memory; frontiers are computed within each adaptation method.
Training compute excludes evaluation/checkpoint overhead; trajectory wall time is also retained. Median update latency alone is not total training time when batch changes update count.
Serving latency/memory are separate from training cost. Inferior quality cannot be exchanged for speed without explicitly stating the quality requirement.
PRIORITY_PROFILES.csv gives fastest-compute and lowest-memory candidates under 0%, 10%, or 25% relative validation-NLL allowances. These are illustrative NLL constraints, not established acceptable semantic-quality losses.

## Individual versus combined settings
See CALIBRATION.csv, CONFIRMATION.csv, COMPARISONS.csv and the full factorial section below. Independent attention/cache choices and joint choices use the same checkpoint/workload, separate calibration/confirmation prompts, randomized case order and seven confirmation timings.
Only strict parity-passing cells can substantiate output-preserving speed claims. Direct combined measurements are used; isolated speedups are never multiplied.
144 passing paired seed/workload comparisons; median independent/joint latency ratio 1.028. This may show a gain, no change or a reversal; no win is assumed.

## Full integration matrix
# Optimization matrix: e2e / fp32
Status: COMPLETE

Design: 27 off/best/poor combinations plus four jointly selected attention/cache cases.
Best and poor are observed finite-grid choices. Training configurations were fixed from prior validation.
Poor LoRA was selected by worst seed-42 full-budget validation loss, then retrained on three seeds.
Off LoRA means the selected full-fine-tuning control; this is not an unadapted pretrained model.
Attention/cache best and poor are calibrated independently per checkpoint and workload; joint cases use paired settings.
Calibration uses a distinct prompt stream and three timings; confirmation uses seven timings and three training seeds.
Strict parity is checked against each checkpoint on eager/no-cache, not between different trained checkpoints.
Failures remain diagnostic. Complete artifact coverage does not mean every optimization passed correctness.
Task quality uses natural held-out examples with canonical serving choices (batch 1, canonical prompt 128/output 32; natural output budget 96).
E2E generates descriptions; natural quality and synthetic serving costs are reported separately.
Timing SD within an allocation and variation across model seeds are not independent hardware replications.
Official cleaned E2E splits are MR-disjoint; full/LoRA search budgets are unequal.

Coverage: {"actual": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "confirmation_status": {"ok": 2232}, "expected": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "repetitions_ok": true, "status": "COMPLETE"}

## Frozen training configurations
off: {"batch": 16, "dropout": 0.0, "length": 256, "lr": 0.0001, "method": "full", "microbatch": 8, "rank": 32, "scale": 1.0, "targets": "all", "weight_decay": 0.1}
best: {"batch": 16, "dropout": 0.0, "length": 256, "lr": 0.00024105828837838592, "method": "lora", "microbatch": 8, "rank": 32, "scale": 1.0, "targets": "all", "weight_decay": 0.1}
poor: {"batch": 16, "dropout": 0.009902585520565967, "length": 256, "lr": 0.0002452658582562582, "method": "lora", "microbatch": 8, "rank": 32, "scale": 1.0, "targets": "attention", "weight_decay": 0.1}

## Task quality by state (mean across available seeds)

LoRA / Attention / Cache | seeds | metrics
best / best / best | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
best / best / off | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
best / best / poor | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
best / joint_best / joint_best | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
best / joint_poor / joint_poor | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
best / off / best | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
best / off / off | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
best / off / poor | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
best / poor / best | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
best / poor / off | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
best / poor / poor | 3/3 | added=0.0096732, missing=0.075817, wrong=0.0018301, repeated=0, slot_error_rate=0.08732, semantic_exact=0.535, slot_coverage=0.92853, termination_rate=0.99833, mean_output_tokens=27.907
off / best / best | 3/3 | added=0.021961, missing=0.10379, wrong=0.0033987, repeated=0, slot_error_rate=0.12915, semantic_exact=0.39833, slot_coverage=0.8989, termination_rate=0.995, mean_output_tokens=26.265
off / best / off | 3/3 | added=0.021961, missing=0.10379, wrong=0.0033987, repeated=0, slot_error_rate=0.12915, semantic_exact=0.39833, slot_coverage=0.8989, termination_rate=0.995, mean_output_tokens=26.265
off / best / poor | 3/3 | added=0.021961, missing=0.10379, wrong=0.0033987, repeated=0, slot_error_rate=0.12915, semantic_exact=0.39833, slot_coverage=0.8989, termination_rate=0.995, mean_output_tokens=26.265
off / off / best | 3/3 | added=0.021961, missing=0.10379, wrong=0.0033987, repeated=0, slot_error_rate=0.12915, semantic_exact=0.39833, slot_coverage=0.8989, termination_rate=0.995, mean_output_tokens=26.265
off / off / off | 3/3 | added=0.021961, missing=0.10379, wrong=0.0033987, repeated=0, slot_error_rate=0.12915, semantic_exact=0.39833, slot_coverage=0.8989, termination_rate=0.995, mean_output_tokens=26.265
off / off / poor | 3/3 | added=0.021961, missing=0.10379, wrong=0.0033987, repeated=0, slot_error_rate=0.12915, semantic_exact=0.39833, slot_coverage=0.8989, termination_rate=0.995, mean_output_tokens=26.265
off / poor / best | 3/3 | added=0.021961, missing=0.10379, wrong=0.0033987, repeated=0, slot_error_rate=0.12915, semantic_exact=0.39833, slot_coverage=0.8989, termination_rate=0.995, mean_output_tokens=26.265
off / poor / off | 3/3 | added=0.021961, missing=0.10379, wrong=0.0033987, repeated=0, slot_error_rate=0.12915, semantic_exact=0.39833, slot_coverage=0.8989, termination_rate=0.995, mean_output_tokens=26.265
off / poor / poor | 3/3 | added=0.021961, missing=0.10379, wrong=0.0033987, repeated=0, slot_error_rate=0.12915, semantic_exact=0.39833, slot_coverage=0.8989, termination_rate=0.995, mean_output_tokens=26.265
poor / best / best | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572
poor / best / off | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572
poor / best / poor | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572
poor / joint_best / joint_best | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572
poor / joint_poor / joint_poor | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572
poor / off / best | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572
poor / off / off | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572
poor / off / poor | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572
poor / poor / best | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572
poor / poor / off | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572
poor / poor / poor | 3/3 | added=0.010458, missing=0.11556, wrong=0.0033987, repeated=0, slot_error_rate=0.12941, semantic_exact=0.38833, slot_coverage=0.88901, termination_rate=0.99833, mean_output_tokens=27.572

## Confirmation by workload

Latency and peak memory are medians across seed medians. Speed ratio uses the all-off control.
Each row reports passing seeds; partial passing coverage cannot support a blanket speed claim.

Batch 1, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 310.836 | 776.594 | 0.639
best / best / off | 3/3 | 301.504 | 705.784 | 0.660
best / best / poor | 3/3 | 310.518 | 708.023 | 0.640
best / joint_best / joint_best | 3/3 | 299.098 | 710.713 | 0.664
best / joint_poor / joint_poor | 3/3 | 309.967 | 708.023 | 0.641
best / off / best | 3/3 | 321.633 | 776.594 | 0.621
best / off / off | 3/3 | 315.300 | 705.784 | 0.631
best / off / poor | 3/3 | 321.450 | 708.023 | 0.617
best / poor / best | 3/3 | 311.845 | 776.594 | 0.637
best / poor / off | 3/3 | 303.474 | 705.784 | 0.657
best / poor / poor | 3/3 | 310.403 | 708.023 | 0.640
off / best / best | 3/3 | 179.250 | 692.213 | 1.111
off / best / off | 3/3 | 184.263 | 687.284 | 1.080
off / best / poor | 3/3 | 191.828 | 757.094 | 1.039
off / off / best | 3/3 | 203.804 | 692.213 | 0.976
off / off / off | 3/3 | 198.659 | 687.284 | 1.000
off / off / poor | 3/3 | 204.551 | 757.094 | 0.971
off / poor / best | 3/3 | 179.459 | 692.213 | 1.114
off / poor / off | 3/3 | 189.757 | 687.284 | 1.047
off / poor / poor | 3/3 | 192.208 | 757.094 | 1.035
poor / best / best | 3/3 | 256.082 | 696.773 | 0.782
poor / best / off | 3/3 | 246.741 | 694.534 | 0.811
poor / best / poor | 3/3 | 244.932 | 699.463 | 0.820
poor / joint_best / joint_best | 3/3 | 244.341 | 699.463 | 0.819
poor / joint_poor / joint_poor | 3/3 | 256.166 | 696.773 | 0.781
poor / off / best | 3/3 | 265.720 | 696.773 | 0.749
poor / off / off | 3/3 | 258.056 | 694.534 | 0.770
poor / off / poor | 3/3 | 265.283 | 699.463 | 0.752
poor / poor / best | 3/3 | 255.952 | 696.773 | 0.780
poor / poor / off | 3/3 | 246.436 | 694.534 | 0.811
poor / poor / poor | 3/3 | 244.369 | 699.463 | 0.822

Batch 1, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 598.243 | 715.214 | 0.665
best / best / off | 3/3 | 605.093 | 711.395 | 0.654
best / best / poor | 3/3 | 619.631 | 776.594 | 0.639
best / joint_best / joint_best | 3/3 | 594.666 | 715.214 | 0.665
best / joint_poor / joint_poor | 3/3 | 618.563 | 776.594 | 0.646
best / off / best | 3/3 | 643.087 | 715.214 | 0.616
best / off / off | 3/3 | 627.728 | 711.395 | 0.630
best / off / poor | 3/3 | 637.693 | 776.594 | 0.622
best / poor / best | 3/3 | 590.653 | 715.214 | 0.669
best / poor / off | 3/3 | 650.750 | 711.395 | 0.608
best / poor / poor | 3/3 | 617.401 | 776.594 | 0.640
off / best / best | 3/3 | 378.973 | 691.774 | 1.043
off / best / off | 3/3 | 366.100 | 692.645 | 1.080
off / best / poor | 3/3 | 379.106 | 757.094 | 1.043
off / off / best | 3/3 | 404.067 | 691.774 | 0.981
off / off / off | 3/3 | 395.287 | 692.645 | 1.000
off / off / poor | 3/3 | 403.752 | 757.094 | 0.979
off / poor / best | 3/3 | 379.841 | 691.774 | 1.041
off / poor / off | 3/3 | 481.249 | 692.645 | 0.821
off / poor / poor | 3/3 | 378.919 | 757.094 | 1.043
poor / best / best | 3/3 | 484.233 | 703.964 | 0.826
poor / best / off | 3/3 | 489.721 | 700.145 | 0.812
poor / best / poor | 3/3 | 505.886 | 699.024 | 0.784
poor / joint_best / joint_best | 3/3 | 484.065 | 703.964 | 0.825
poor / joint_poor / joint_poor | 3/3 | 507.480 | 765.344 | 0.785
poor / off / best | 3/3 | 525.579 | 703.964 | 0.752
poor / off / off | 3/3 | 514.566 | 700.145 | 0.769
poor / off / poor | 3/3 | 526.897 | 699.024 | 0.750
poor / poor / best | 3/3 | 483.737 | 703.964 | 0.824
poor / poor / off | 3/3 | 567.031 | 700.145 | 0.698
poor / poor / poor | 3/3 | 507.378 | 699.024 | 0.784

Batch 1, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 299.918 | 735.122 | 0.725
best / best / off | 3/3 | 302.752 | 712.522 | 0.718
best / best / poor | 3/3 | 312.723 | 722.963 | 0.695
best / joint_best / joint_best | 3/3 | 299.278 | 735.122 | 0.726
best / joint_poor / joint_poor | 3/3 | 311.510 | 722.963 | 0.697
best / off / best | 3/3 | 320.614 | 735.122 | 0.678
best / off / off | 3/3 | 313.856 | 712.522 | 0.692
best / off / poor | 3/3 | 321.366 | 722.963 | 0.676
best / poor / best | 3/3 | 299.920 | 735.122 | 0.725
best / poor / off | 3/3 | 583.546 | 712.522 | 0.372
best / poor / poor | 3/3 | 311.358 | 722.963 | 0.698
off / best / best | 3/3 | 192.016 | 765.033 | 1.132
off / best / off | 3/3 | 229.215 | 694.022 | 0.948
off / best / poor | 3/3 | 180.820 | 715.372 | 1.202
off / off / best | 3/3 | 202.670 | 765.033 | 1.073
off / off / off | 3/3 | 217.392 | 694.022 | 1.000
off / off / poor | 3/3 | 204.099 | 715.372 | 1.065
off / poor / best | 3/3 | 191.325 | 765.033 | 1.136
off / poor / off | 3/3 | 535.069 | 694.022 | 0.406
off / poor / poor | 3/3 | 180.441 | 715.372 | 1.205
poor / best / best | 3/3 | 254.726 | 773.533 | 0.853
poor / best / off | 3/3 | 252.412 | 701.272 | 0.861
poor / best / poor | 3/3 | 254.288 | 711.713 | 0.855
poor / joint_best / joint_best | 3/3 | 244.173 | 723.872 | 0.890
poor / joint_poor / joint_poor | 3/3 | 254.524 | 711.713 | 0.854
poor / off / best | 3/3 | 264.417 | 773.533 | 0.822
poor / off / off | 3/3 | 257.484 | 701.272 | 0.844
poor / off / poor | 3/3 | 264.734 | 711.713 | 0.821
poor / poor / best | 3/3 | 254.582 | 773.533 | 0.854
poor / poor / off | 3/3 | 558.187 | 701.272 | 0.389
poor / poor / poor | 3/3 | 254.051 | 711.713 | 0.856

Batch 1, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 592.562 | 735.122 | 0.752
best / best / off | 3/3 | 602.503 | 714.323 | 0.740
best / best / poor | 3/3 | 617.614 | 725.213 | 0.722
best / joint_best / joint_best | 3/3 | 597.272 | 735.122 | 0.746
best / joint_poor / joint_poor | 3/3 | 620.589 | 725.213 | 0.718
best / off / best | 3/3 | 639.415 | 735.122 | 0.697
best / off / off | 3/3 | 626.344 | 714.323 | 0.712
best / off / poor | 3/3 | 639.989 | 725.213 | 0.697
best / poor / best | 3/3 | 592.482 | 735.122 | 0.752
best / poor / off | 3/3 | 1286.632 | 714.323 | 0.346
best / poor / poor | 3/3 | 619.105 | 725.213 | 0.720
off / best / best | 3/3 | 381.451 | 765.033 | 1.169
off / best / off | 3/3 | 478.014 | 695.538 | 0.933
off / best / poor | 3/3 | 380.632 | 706.463 | 1.172
off / off / best | 3/3 | 403.472 | 765.033 | 1.105
off / off / off | 3/3 | 445.812 | 695.538 | 1.000
off / off / poor | 3/3 | 404.963 | 706.463 | 1.101
off / poor / best | 3/3 | 381.412 | 765.033 | 1.169
off / poor / off | 3/3 | 1190.473 | 695.538 | 0.374
off / poor / poor | 3/3 | 381.167 | 706.463 | 1.170
poor / best / best | 3/3 | 507.516 | 773.533 | 0.878
poor / best / off | 3/3 | 523.515 | 703.073 | 0.852
poor / best / poor | 3/3 | 486.286 | 723.872 | 0.917
poor / joint_best / joint_best | 3/3 | 484.599 | 723.872 | 0.920
poor / joint_poor / joint_poor | 3/3 | 505.858 | 713.963 | 0.881
poor / off / best | 3/3 | 526.495 | 773.533 | 0.847
poor / off / off | 3/3 | 513.972 | 703.073 | 0.867
poor / off / poor | 3/3 | 526.897 | 723.872 | 0.846
poor / poor / best | 3/3 | 505.150 | 773.533 | 0.883
poor / poor / off | 3/3 | 1235.519 | 703.073 | 0.361
poor / poor / poor | 3/3 | 485.728 | 723.872 | 0.918

Batch 1, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 300.707 | 801.072 | 1.985
best / best / off | 3/3 | 833.782 | 740.739 | 0.716
best / best / poor | 3/3 | 313.789 | 811.042 | 1.902
best / joint_best / joint_best | 3/3 | 300.872 | 801.072 | 1.984
best / joint_poor / joint_poor | 3/3 | 316.141 | 811.042 | 1.888
best / off / best | 3/3 | 324.260 | 799.581 | 1.841
best / off / off | 3/3 | 677.873 | 742.290 | 0.881
best / off / poor | 3/3 | 323.531 | 813.042 | 1.845
best / poor / best | 3/3 | 299.753 | 801.072 | 1.991
best / poor / off | 3/3 | 3557.326 | 740.739 | 0.168
best / poor / poor | 3/3 | 312.437 | 811.042 | 1.910
off / best / best | 3/3 | 178.179 | 780.197 | 3.350
off / best / off | 3/3 | 754.695 | 721.352 | 0.791
off / best / poor | 3/3 | 190.270 | 758.654 | 3.137
off / off / best | 3/3 | 202.777 | 778.724 | 2.943
off / off / off | 3/3 | 596.821 | 724.042 | 1.000
off / off / poor | 3/3 | 202.654 | 762.359 | 2.945
off / poor / best | 3/3 | 178.274 | 780.197 | 3.348
off / poor / off | 3/3 | 3477.223 | 721.352 | 0.172
off / poor / poor | 3/3 | 190.088 | 758.654 | 3.140
poor / best / best | 3/3 | 256.198 | 767.825 | 2.330
poor / best / off | 3/3 | 789.336 | 729.489 | 0.756
poor / best / poor | 3/3 | 256.031 | 799.792 | 2.331
poor / joint_best / joint_best | 3/3 | 242.953 | 789.822 | 2.457
poor / joint_poor / joint_poor | 3/3 | 257.098 | 799.792 | 2.321
poor / off / best | 3/3 | 265.286 | 770.916 | 2.250
poor / off / off | 3/3 | 633.297 | 731.040 | 0.943
poor / off / poor | 3/3 | 265.663 | 801.792 | 2.247
poor / poor / best | 3/3 | 255.415 | 767.825 | 2.337
poor / poor / off | 3/3 | 3512.703 | 729.489 | 0.170
poor / poor / poor | 3/3 | 256.000 | 799.792 | 2.331

Batch 1, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 597.388 | 801.072 | 2.052
best / best / off | 3/3 | 1709.485 | 740.954 | 0.717
best / best / poor | 3/3 | 621.309 | 780.905 | 1.969
best / joint_best / joint_best | 3/3 | 596.363 | 801.072 | 2.056
best / joint_poor / joint_poor | 3/3 | 627.253 | 811.042 | 1.954
best / off / best | 3/3 | 637.589 | 799.581 | 1.919
best / off / off | 3/3 | 1382.999 | 746.243 | 0.885
best / off / poor | 3/3 | 644.051 | 783.959 | 1.899
best / poor / best | 3/3 | 594.337 | 801.072 | 2.062
best / poor / off | 3/3 | 7457.243 | 740.954 | 0.164
best / poor / poor | 3/3 | 623.139 | 780.905 | 1.963
off / best / best | 3/3 | 352.760 | 780.197 | 3.475
off / best / off | 3/3 | 1549.924 | 721.942 | 0.791
off / best / poor | 3/3 | 378.221 | 761.221 | 3.241
off / off / best | 3/3 | 402.706 | 778.724 | 3.044
off / off / off | 3/3 | 1225.296 | 728.358 | 1.000
off / off / poor | 3/3 | 402.167 | 763.203 | 3.048
off / poor / best | 3/3 | 352.840 | 780.197 | 3.474
off / poor / off | 3/3 | 7300.375 | 721.942 | 0.168
off / poor / poor | 3/3 | 378.427 | 761.221 | 3.239
poor / best / best | 3/3 | 486.105 | 789.822 | 2.521
poor / best / off | 3/3 | 1619.394 | 729.704 | 0.756
poor / best / poor | 3/3 | 513.979 | 799.792 | 2.384
poor / joint_best / joint_best | 3/3 | 484.717 | 789.822 | 2.529
poor / joint_poor / joint_poor | 3/3 | 512.260 | 799.792 | 2.393
poor / off / best | 3/3 | 532.854 | 788.331 | 2.299
poor / off / off | 3/3 | 1294.178 | 734.993 | 0.946
poor / off / poor | 3/3 | 534.546 | 801.792 | 2.292
poor / poor / best | 3/3 | 486.675 | 789.822 | 2.518
poor / poor / off | 3/3 | 7367.492 | 729.704 | 0.166
poor / poor / poor | 3/3 | 513.505 | 799.792 | 2.386

Batch 1, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 333.470 | 824.480 | 3.403
best / best / off | 3/3 | 1714.964 | 762.488 | 0.662
best / best / poor | 3/3 | 334.424 | 832.176 | 3.394
best / joint_best / joint_best | 3/3 | 320.832 | 859.515 | 3.535
best / joint_poor / joint_poor | 3/3 | 356.610 | 824.480 | 3.182
best / off / best | 3/3 | 329.242 | 861.936 | 3.445
best / off / off | 3/3 | 1251.386 | 801.581 | 0.908
best / off / poor | 3/3 | 330.586 | 868.301 | 3.431
best / poor / best | 3/3 | 335.689 | 824.480 | 3.380
best / poor / off | 3/3 | 9283.689 | 762.488 | 0.122
best / poor / poor | 3/3 | 337.786 | 832.176 | 3.360
off / best / best | 3/3 | 197.432 | 841.015 | 5.748
off / best / off | 3/3 | 1599.687 | 742.999 | 0.710
off / best / poor | 3/3 | 210.661 | 805.980 | 5.387
off / off / best | 3/3 | 208.324 | 862.316 | 5.448
off / off / off | 3/3 | 1134.880 | 784.070 | 1.000
off / off / poor | 3/3 | 209.013 | 843.345 | 5.430
off / poor / best | 3/3 | 200.209 | 841.015 | 5.668
off / poor / off | 3/3 | 9192.427 | 742.999 | 0.123
off / poor / poor | 3/3 | 213.282 | 805.980 | 5.321
poor / best / best | 3/3 | 278.186 | 813.230 | 4.087
poor / best / off | 3/3 | 1647.645 | 750.249 | 0.689
poor / best / poor | 3/3 | 265.001 | 848.265 | 4.291
poor / joint_best / joint_best | 3/3 | 264.923 | 848.265 | 4.292
poor / joint_poor / joint_poor | 3/3 | 301.014 | 820.176 | 3.777
poor / off / best | 3/3 | 278.901 | 850.595 | 4.077
poor / off / off | 3/3 | 1182.422 | 790.331 | 0.959
poor / off / poor | 3/3 | 280.284 | 869.566 | 4.057
poor / poor / best | 3/3 | 280.741 | 813.230 | 4.050
poor / poor / off | 3/3 | 9213.412 | 750.249 | 0.123
poor / poor / poor | 3/3 | 268.293 | 848.265 | 4.238

Batch 1, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 618.417 | 859.515 | 3.724
best / best / off | 3/3 | 3498.615 | 766.179 | 0.658
best / best / poor | 3/3 | 642.122 | 827.617 | 3.586
best / joint_best / joint_best | 3/3 | 620.110 | 859.515 | 3.713
best / joint_poor / joint_poor | 3/3 | 669.818 | 832.176 | 3.438
best / off / best | 3/3 | 652.915 | 880.816 | 3.527
best / off / off | 3/3 | 2538.326 | 806.495 | 0.910
best / off / poor | 3/3 | 652.750 | 864.510 | 3.529
best / poor / best | 3/3 | 622.051 | 859.515 | 3.702
best / poor / off | 3/3 | 19147.084 | 766.179 | 0.120
best / poor / poor | 3/3 | 647.807 | 827.617 | 3.555
off / best / best | 3/3 | 371.842 | 841.015 | 6.193
off / best / off | 3/3 | 3264.892 | 748.745 | 0.705
off / best / poor | 3/3 | 399.508 | 814.676 | 5.764
off / off / best | 3/3 | 405.556 | 862.316 | 5.680
off / off / off | 3/3 | 2304.286 | 788.632 | 1.000
off / off / poor | 3/3 | 409.091 | 850.676 | 5.651
off / poor / best | 3/3 | 373.409 | 841.015 | 6.167
off / poor / off | 3/3 | 18958.678 | 748.745 | 0.121
off / poor / poor | 3/3 | 401.562 | 814.676 | 5.734
poor / best / best | 3/3 | 505.287 | 848.265 | 4.560
poor / best / off | 3/3 | 3362.252 | 754.596 | 0.685
poor / best / poor | 3/3 | 534.840 | 820.176 | 4.308
poor / joint_best / joint_best | 3/3 | 509.333 | 848.265 | 4.524
poor / joint_poor / joint_poor | 3/3 | 556.434 | 820.176 | 4.141
poor / off / best | 3/3 | 536.984 | 869.566 | 4.291
poor / off / off | 3/3 | 2407.980 | 795.245 | 0.960
poor / off / poor | 3/3 | 543.542 | 858.176 | 4.239
poor / poor / best | 3/3 | 509.206 | 848.265 | 4.525
poor / poor / off | 3/3 | 18997.348 | 754.596 | 0.121
poor / poor / poor | 3/3 | 536.510 | 820.176 | 4.295

Batch 4, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 309.805 | 1000.077 | 0.742
best / best / off | 3/3 | 313.995 | 718.566 | 0.736
best / best / poor | 3/3 | 304.639 | 738.827 | 0.755
best / joint_best / joint_best | 3/3 | 311.126 | 738.827 | 0.743
best / joint_poor / joint_poor | 3/3 | 311.802 | 729.796 | 0.738
best / off / best | 3/3 | 329.171 | 1000.077 | 0.702
best / off / off | 3/3 | 331.433 | 718.566 | 0.694
best / off / poor | 3/3 | 334.405 | 738.827 | 0.691
best / poor / best | 3/3 | 310.814 | 1000.077 | 0.740
best / poor / off | 3/3 | 368.541 | 718.566 | 0.624
best / poor / poor | 3/3 | 311.609 | 738.827 | 0.742
off / best / best | 3/3 | 199.239 | 711.046 | 1.154
off / best / off | 3/3 | 223.521 | 700.128 | 1.029
off / best / poor | 3/3 | 191.269 | 720.327 | 1.203
off / off / best | 3/3 | 212.247 | 711.046 | 1.084
off / off / off | 3/3 | 230.013 | 700.128 | 1.000
off / off / poor | 3/3 | 216.368 | 720.327 | 1.063
off / poor / best | 3/3 | 199.398 | 711.046 | 1.153
off / poor / off | 3/3 | 316.750 | 700.128 | 0.726
off / poor / poor | 3/3 | 191.637 | 720.327 | 1.200
poor / best / best | 3/3 | 262.026 | 718.546 | 0.882
poor / best / off | 3/3 | 258.404 | 707.316 | 0.890
poor / best / poor | 3/3 | 251.073 | 727.577 | 0.916
poor / joint_best / joint_best | 3/3 | 251.915 | 727.577 | 0.913
poor / joint_poor / joint_poor | 3/3 | 260.543 | 988.827 | 0.887
poor / off / best | 3/3 | 270.574 | 718.546 | 0.850
poor / off / off | 3/3 | 278.466 | 707.316 | 0.830
poor / off / poor | 3/3 | 276.688 | 727.577 | 0.831
poor / poor / best | 3/3 | 259.598 | 718.546 | 0.886
poor / poor / off | 3/3 | 341.085 | 707.316 | 0.674
poor / poor / poor | 3/3 | 251.969 | 727.577 | 0.913

Batch 4, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 616.074 | 747.781 | 0.912
best / best / off | 3/3 | 690.294 | 730.971 | 0.814
best / best / poor | 3/3 | 601.753 | 770.724 | 0.933
best / joint_best / joint_best | 3/3 | 603.272 | 770.724 | 0.931
best / joint_poor / joint_poor | 3/3 | 615.597 | 747.781 | 0.912
best / off / best | 3/3 | 640.879 | 747.781 | 0.876
best / off / off | 3/3 | 719.979 | 730.971 | 0.781
best / off / poor | 3/3 | 647.007 | 770.724 | 0.868
best / poor / best | 3/3 | 615.240 | 747.781 | 0.913
best / poor / off | 3/3 | 929.442 | 730.971 | 0.605
best / poor / poor | 3/3 | 602.053 | 770.724 | 0.933
off / best / best | 3/3 | 390.190 | 981.328 | 1.440
off / best / off | 3/3 | 548.973 | 712.221 | 1.023
off / best / poor | 3/3 | 376.677 | 751.771 | 1.491
off / off / best | 3/3 | 421.109 | 981.328 | 1.334
off / off / off | 3/3 | 562.403 | 712.221 | 1.000
off / off / poor | 3/3 | 427.042 | 751.771 | 1.315
off / poor / best | 3/3 | 391.048 | 981.328 | 1.436
off / poor / off | 3/3 | 818.922 | 712.221 | 0.687
off / poor / poor | 3/3 | 375.712 | 751.771 | 1.495
poor / best / best | 3/3 | 514.210 | 988.828 | 1.094
poor / best / off | 3/3 | 612.420 | 719.721 | 0.918
poor / best / poor | 3/3 | 504.200 | 759.474 | 1.115
poor / joint_best / joint_best | 3/3 | 501.041 | 759.474 | 1.122
poor / joint_poor / joint_poor | 3/3 | 504.207 | 759.474 | 1.117
poor / off / best | 3/3 | 537.693 | 988.828 | 1.046
poor / off / off | 3/3 | 637.964 | 719.721 | 0.882
poor / off / poor | 3/3 | 548.354 | 759.474 | 1.026
poor / poor / best | 3/3 | 512.137 | 988.828 | 1.098
poor / poor / off | 3/3 | 869.569 | 719.721 | 0.647
poor / poor / poor | 3/3 | 497.444 | 759.474 | 1.131

Batch 4, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 308.316 | 1025.490 | 1.807
best / best / off | 3/3 | 612.364 | 743.166 | 0.910
best / best / poor | 3/3 | 300.565 | 802.851 | 1.853
best / joint_best / joint_best | 3/3 | 299.976 | 802.851 | 1.857
best / joint_poor / joint_poor | 3/3 | 309.208 | 783.068 | 1.801
best / off / best | 3/3 | 320.887 | 1025.490 | 1.736
best / off / off | 3/3 | 640.365 | 743.166 | 0.872
best / off / poor | 3/3 | 323.849 | 802.851 | 1.720
best / poor / best | 3/3 | 308.280 | 1025.490 | 1.807
best / poor / off | 3/3 | 1022.119 | 743.166 | 0.545
best / poor / poor | 3/3 | 299.879 | 802.851 | 1.857
off / best / best | 3/3 | 194.969 | 1005.740 | 2.857
off / best / off | 3/3 | 531.811 | 724.666 | 1.048
off / best / poor | 3/3 | 186.362 | 781.976 | 2.989
off / off / best | 3/3 | 209.192 | 1005.740 | 2.663
off / off / off | 3/3 | 557.008 | 724.666 | 1.000
off / off / poor | 3/3 | 211.552 | 781.976 | 2.635
off / poor / best | 3/3 | 194.939 | 1005.740 | 2.857
off / poor / off | 3/3 | 942.457 | 724.666 | 0.591
off / poor / poor | 3/3 | 186.322 | 781.976 | 2.989
poor / best / best | 3/3 | 248.065 | 791.601 | 2.244
poor / best / off | 3/3 | 568.037 | 731.916 | 0.981
poor / best / poor | 3/3 | 259.875 | 771.365 | 2.152
poor / joint_best / joint_best | 3/3 | 247.928 | 791.601 | 2.246
poor / joint_poor / joint_poor | 3/3 | 258.196 | 771.365 | 2.156
poor / off / best | 3/3 | 272.302 | 791.601 | 2.050
poor / off / off | 3/3 | 594.979 | 731.916 | 0.936
poor / off / poor | 3/3 | 271.176 | 771.728 | 2.062
poor / poor / best | 3/3 | 249.923 | 791.601 | 2.237
poor / poor / off | 3/3 | 978.278 | 731.916 | 0.569
poor / poor / poor | 3/3 | 258.094 | 771.365 | 2.157

Batch 4, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 615.990 | 1025.491 | 2.005
best / best / off | 3/3 | 1355.841 | 750.738 | 0.911
best / best / poor | 3/3 | 595.589 | 811.166 | 2.074
best / joint_best / joint_best | 3/3 | 596.535 | 811.166 | 2.070
best / joint_poor / joint_poor | 3/3 | 617.265 | 791.420 | 2.001
best / off / best | 3/3 | 638.825 | 1025.491 | 1.933
best / off / off | 3/3 | 1408.647 | 750.738 | 0.877
best / off / poor | 3/3 | 644.192 | 811.166 | 1.916
best / poor / best | 3/3 | 615.015 | 1025.491 | 2.008
best / poor / off | 3/3 | 2298.562 | 750.738 | 0.537
best / poor / poor | 3/3 | 595.955 | 811.166 | 2.072
off / best / best | 3/3 | 389.790 | 1005.741 | 3.169
off / best / off | 3/3 | 1184.498 | 732.636 | 1.044
off / best / poor | 3/3 | 369.727 | 793.154 | 3.341
off / off / best | 3/3 | 417.380 | 1005.741 | 2.959
off / off / off | 3/3 | 1235.089 | 732.636 | 1.000
off / off / poor | 3/3 | 422.692 | 793.154 | 2.922
off / poor / best | 3/3 | 389.057 | 1005.741 | 3.175
off / poor / off | 3/3 | 2132.524 | 732.636 | 0.579
off / poor / poor | 3/3 | 370.147 | 793.154 | 3.337
poor / best / best | 3/3 | 515.607 | 780.170 | 2.399
poor / best / off | 3/3 | 1259.595 | 739.488 | 0.981
poor / best / poor | 3/3 | 496.383 | 799.916 | 2.492
poor / joint_best / joint_best | 3/3 | 494.811 | 799.916 | 2.500
poor / joint_poor / joint_poor | 3/3 | 516.930 | 780.170 | 2.393
poor / off / best | 3/3 | 539.081 | 780.170 | 2.295
poor / off / off | 3/3 | 1311.258 | 739.488 | 0.940
poor / off / poor | 3/3 | 540.940 | 799.916 | 2.287
poor / poor / best | 3/3 | 512.748 | 780.170 | 2.413
poor / poor / off | 3/3 | 2209.416 | 739.488 | 0.559
poor / poor / poor | 3/3 | 496.445 | 799.916 | 2.488

Batch 4, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 350.579 | 983.497 | 6.561
best / best / off | 3/3 | 2327.172 | 841.378 | 0.985
best / best / poor | 3/3 | 340.255 | 1064.984 | 6.727
best / joint_best / joint_best | 3/3 | 340.567 | 1064.984 | 6.718
best / joint_poor / joint_poor | 3/3 | 357.393 | 1119.141 | 6.413
best / off / best | 3/3 | 363.865 | 994.497 | 6.311
best / off / off | 3/3 | 2544.461 | 852.023 | 0.902
best / off / poor | 3/3 | 367.799 | 1064.984 | 6.254
best / poor / best | 3/3 | 350.859 | 983.497 | 6.546
best / poor / off | 3/3 | 6032.127 | 841.378 | 0.382
best / poor / poor | 3/3 | 341.006 | 1064.984 | 6.728
off / best / best | 3/3 | 230.810 | 964.907 | 9.961
off / best / off | 3/3 | 2069.005 | 821.992 | 1.110
off / best / poor | 3/3 | 221.351 | 1045.496 | 10.391
off / off / best | 3/3 | 246.298 | 976.907 | 9.317
off / off / off | 3/3 | 2292.691 | 834.457 | 1.000
off / off / poor | 3/3 | 249.641 | 1045.496 | 9.231
off / poor / best | 3/3 | 230.955 | 964.907 | 9.933
off / poor / off | 3/3 | 5775.817 | 821.992 | 0.399
off / poor / poor | 3/3 | 222.523 | 1045.496 | 10.303
poor / best / best | 3/3 | 295.196 | 1107.891 | 7.767
poor / best / off | 3/3 | 2176.877 | 830.128 | 1.053
poor / best / poor | 3/3 | 287.623 | 1053.734 | 7.971
poor / joint_best / joint_best | 3/3 | 288.211 | 1053.734 | 7.950
poor / joint_poor / joint_poor | 3/3 | 301.808 | 972.247 | 7.597
poor / off / best | 3/3 | 308.783 | 1118.891 | 7.425
poor / off / off | 3/3 | 2396.408 | 840.773 | 0.958
poor / off / poor | 3/3 | 311.919 | 1053.734 | 7.350
poor / poor / best | 3/3 | 297.340 | 1107.891 | 7.694
poor / poor / off | 3/3 | 5880.183 | 830.128 | 0.392
poor / poor / poor | 3/3 | 286.155 | 1053.734 | 8.012

Batch 4, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 658.008 | 1119.142 | 7.176
best / best / off | 3/3 | 4764.800 | 846.693 | 0.991
best / best / poor | 3/3 | 636.808 | 1064.985 | 7.399
best / joint_best / joint_best | 3/3 | 637.030 | 1064.985 | 7.412
best / joint_poor / joint_poor | 3/3 | 663.115 | 1119.142 | 7.108
best / off / best | 3/3 | 684.157 | 1130.142 | 6.897
best / off / off | 3/3 | 5224.357 | 867.013 | 0.901
best / off / poor | 3/3 | 687.523 | 1064.985 | 6.868
best / poor / best | 3/3 | 660.533 | 1119.142 | 7.149
best / poor / off | 3/3 | 12574.851 | 846.693 | 0.375
best / poor / poor | 3/3 | 637.490 | 1064.985 | 7.388
off / best / best | 3/3 | 426.729 | 1099.392 | 11.065
off / best / off | 3/3 | 4246.837 | 827.681 | 1.111
off / best / poor | 3/3 | 405.435 | 1045.497 | 11.646
off / off / best | 3/3 | 455.148 | 1111.392 | 10.374
off / off / off | 3/3 | 4718.049 | 848.001 | 1.000
off / off / poor | 3/3 | 459.019 | 1045.497 | 10.287
off / poor / best | 3/3 | 425.824 | 1099.392 | 11.080
off / poor / off | 3/3 | 12042.463 | 827.681 | 0.392
off / poor / poor | 3/3 | 406.199 | 1045.497 | 11.624
poor / best / best | 3/3 | 555.384 | 981.611 | 8.470
poor / best / off | 3/3 | 4458.094 | 835.443 | 1.059
poor / best / poor | 3/3 | 555.569 | 1107.892 | 8.492
poor / joint_best / joint_best | 3/3 | 535.289 | 1053.735 | 8.814
poor / joint_poor / joint_poor | 3/3 | 561.187 | 1107.892 | 8.374
poor / off / best | 3/3 | 575.388 | 993.611 | 8.206
poor / off / off | 3/3 | 4920.711 | 855.763 | 0.959
poor / off / poor | 3/3 | 579.286 | 1118.892 | 8.145
poor / poor / best | 3/3 | 556.421 | 981.611 | 8.469
poor / poor / off | 3/3 | 12262.618 | 835.443 | 0.385
poor / poor / poor | 3/3 | 555.804 | 1107.892 | 8.465

Batch 4, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 407.673 | 1213.792 | 10.362
best / best / off | 3/3 | 4104.782 | 935.996 | 1.029
best / best / poor | 3/3 | 392.106 | 1335.496 | 10.758
best / joint_best / joint_best | 3/3 | 392.403 | 1335.496 | 10.753
best / joint_poor / joint_poor | 3/3 | 425.309 | 1186.011 | 9.938
best / off / best | 3/3 | 426.076 | 1362.792 | 9.895
best / off / off | 3/3 | 4650.748 | 1087.679 | 0.907
best / off / poor | 3/3 | 429.459 | 1412.058 | 9.825
best / poor / best | 3/3 | 405.703 | 1213.792 | 10.426
best / poor / off | 3/3 | 14454.292 | 935.996 | 0.293
best / poor / poor | 3/3 | 399.996 | 1335.496 | 10.560
off / best / best | 3/3 | 279.367 | 1167.511 | 15.148
off / best / off | 3/3 | 3679.686 | 917.496 | 1.150
off / best / poor | 3/3 | 269.312 | 1316.031 | 15.709
off / off / best | 3/3 | 303.692 | 1317.511 | 13.935
off / off / off | 3/3 | 4224.130 | 1069.179 | 1.000
off / off / poor | 3/3 | 308.465 | 1394.058 | 13.719
off / poor / best | 3/3 | 283.199 | 1167.511 | 14.916
off / poor / off | 3/3 | 14024.950 | 917.496 | 0.302
off / poor / poor | 3/3 | 279.871 | 1316.031 | 15.117
poor / best / best | 3/3 | 343.611 | 1202.542 | 12.298
poor / best / off | 3/3 | 3855.895 | 924.746 | 1.095
poor / best / poor | 3/3 | 336.466 | 1324.246 | 12.554
poor / joint_best / joint_best | 3/3 | 336.837 | 1324.246 | 12.541
poor / joint_poor / joint_poor | 3/3 | 369.353 | 1202.542 | 11.431
poor / off / best | 3/3 | 368.318 | 1352.417 | 11.449
poor / off / off | 3/3 | 4395.117 | 1076.429 | 0.962
poor / off / poor | 3/3 | 372.655 | 1401.308 | 11.335
poor / poor / best | 3/3 | 349.804 | 1202.542 | 12.076
poor / poor / off | 3/3 | 14209.131 | 924.746 | 0.298
poor / poor / poor | 3/3 | 337.657 | 1324.246 | 12.510

Batch 4, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 722.358 | 1213.793 | 11.870
best / best / off | 3/3 | 8338.728 | 944.064 | 1.027
best / best / poor | 3/3 | 715.620 | 1197.797 | 11.982
best / joint_best / joint_best | 3/3 | 702.780 | 1335.497 | 12.200
best / joint_poor / joint_poor | 3/3 | 742.473 | 1197.797 | 11.508
best / off / best | 3/3 | 752.854 | 1362.793 | 11.389
best / off / off | 3/3 | 9446.392 | 1113.165 | 0.908
best / off / poor | 3/3 | 747.868 | 1346.036 | 11.465
best / poor / best | 3/3 | 725.196 | 1213.793 | 11.813
best / poor / off | 3/3 | 29717.138 | 944.064 | 0.289
best / poor / poor | 3/3 | 720.044 | 1197.797 | 11.908
off / best / best | 3/3 | 477.847 | 1181.844 | 17.912
off / best / off | 3/3 | 7451.902 | 926.962 | 1.148
off / best / poor | 3/3 | 454.037 | 1316.032 | 18.883
off / off / best | 3/3 | 513.400 | 1329.559 | 16.699
off / off / off | 3/3 | 8573.513 | 1094.540 | 1.000
off / off / poor | 3/3 | 520.961 | 1394.059 | 16.457
off / poor / best | 3/3 | 477.424 | 1181.844 | 17.958
off / poor / off | 3/3 | 28860.396 | 926.962 | 0.297
off / poor / poor | 3/3 | 456.172 | 1316.032 | 18.794
poor / best / best | 3/3 | 601.270 | 1202.543 | 14.261
poor / best / off | 3/3 | 7824.405 | 932.814 | 1.095
poor / best / poor | 3/3 | 600.782 | 1186.547 | 14.208
poor / joint_best / joint_best | 3/3 | 584.348 | 1324.247 | 14.671
poor / joint_poor / joint_poor | 3/3 | 629.333 | 1186.547 | 13.584
poor / off / best | 3/3 | 638.577 | 1352.418 | 13.427
poor / off / off | 3/3 | 8929.407 | 1101.915 | 0.960
poor / off / poor | 3/3 | 636.781 | 1334.286 | 13.405
poor / poor / best | 3/3 | 607.839 | 1202.543 | 14.072
poor / poor / off | 3/3 | 29206.176 | 932.814 | 0.294
poor / poor / poor | 3/3 | 603.683 | 1186.547 | 14.204

Batch 8, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 313.293 | 1294.563 | 1.178
best / best / off | 3/3 | 431.095 | 738.533 | 0.856
best / best / poor | 3/3 | 306.845 | 781.407 | 1.203
best / joint_best / joint_best | 3/3 | 307.154 | 781.407 | 1.202
best / joint_poor / joint_poor | 3/3 | 313.970 | 1294.563 | 1.175
best / off / best | 3/3 | 324.354 | 1294.563 | 1.138
best / off / off | 3/3 | 435.811 | 738.533 | 0.847
best / off / poor | 3/3 | 328.448 | 781.407 | 1.124
best / poor / best | 3/3 | 313.539 | 1294.563 | 1.177
best / poor / off | 3/3 | 615.114 | 738.533 | 0.600
best / poor / poor | 3/3 | 307.064 | 781.407 | 1.201
off / best / best | 3/3 | 197.451 | 741.875 | 1.851
off / best / off | 3/3 | 364.964 | 720.408 | 1.010
off / best / poor | 3/3 | 190.889 | 765.024 | 1.915
off / off / best | 3/3 | 211.520 | 741.875 | 1.735
off / off / off | 3/3 | 369.062 | 720.408 | 1.000
off / off / poor | 3/3 | 214.241 | 765.024 | 1.714
off / poor / best | 3/3 | 197.206 | 741.875 | 1.853
off / poor / off | 3/3 | 549.812 | 720.408 | 0.671
off / poor / poor | 3/3 | 190.893 | 765.024 | 1.915
poor / best / best | 3/3 | 259.020 | 1283.313 | 1.427
poor / best / off | 3/3 | 394.942 | 727.283 | 0.934
poor / best / poor | 3/3 | 252.740 | 770.157 | 1.461
poor / joint_best / joint_best | 3/3 | 253.118 | 770.157 | 1.461
poor / joint_poor / joint_poor | 3/3 | 259.340 | 1283.313 | 1.423
poor / off / best | 3/3 | 271.693 | 1283.313 | 1.360
poor / off / off | 3/3 | 399.823 | 727.283 | 0.925
poor / off / poor | 3/3 | 275.515 | 770.157 | 1.344
poor / poor / best | 3/3 | 259.008 | 1283.313 | 1.425
poor / poor / off | 3/3 | 579.262 | 727.283 | 0.637
poor / poor / poor | 3/3 | 252.389 | 770.157 | 1.462

Batch 8, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 625.987 | 772.463 | 1.540
best / best / off | 3/3 | 1101.250 | 752.061 | 0.874
best / best / poor | 3/3 | 607.918 | 814.722 | 1.586
best / joint_best / joint_best | 3/3 | 608.078 | 814.722 | 1.585
best / joint_poor / joint_poor | 3/3 | 625.358 | 1294.565 | 1.541
best / off / best | 3/3 | 646.508 | 772.463 | 1.491
best / off / off | 3/3 | 1118.948 | 752.152 | 0.860
best / off / poor | 3/3 | 653.812 | 814.722 | 1.474
best / poor / best | 3/3 | 623.837 | 772.463 | 1.545
best / poor / off | 3/3 | 1633.314 | 752.061 | 0.590
best / poor / poor | 3/3 | 608.841 | 814.722 | 1.583
off / best / best | 3/3 | 392.549 | 754.846 | 2.441
off / best / off | 3/3 | 951.481 | 734.631 | 1.012
off / best / poor | 3/3 | 376.944 | 796.175 | 2.549
off / off / best | 3/3 | 420.819 | 754.846 | 2.277
off / off / off | 3/3 | 963.959 | 734.631 | 1.000
off / off / poor | 3/3 | 427.641 | 796.175 | 2.241
off / poor / best | 3/3 | 392.388 | 754.846 | 2.442
off / poor / off | 3/3 | 1479.216 | 734.631 | 0.651
off / poor / poor | 3/3 | 375.658 | 796.175 | 2.551
poor / best / best | 3/3 | 514.632 | 1283.315 | 1.870
poor / best / off | 3/3 | 1017.626 | 740.811 | 0.943
poor / best / poor | 3/3 | 513.924 | 761.213 | 1.874
poor / joint_best / joint_best | 3/3 | 499.940 | 803.472 | 1.929
poor / joint_poor / joint_poor | 3/3 | 514.517 | 1283.315 | 1.874
poor / off / best | 3/3 | 540.232 | 1283.315 | 1.783
poor / off / off | 3/3 | 1033.803 | 740.902 | 0.928
poor / off / poor | 3/3 | 538.377 | 761.213 | 1.790
poor / poor / best | 3/3 | 515.428 | 1283.315 | 1.871
poor / poor / off | 3/3 | 1548.137 | 740.811 | 0.623
poor / poor / poor | 3/3 | 515.042 | 761.213 | 1.869

Batch 8, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 315.282 | 858.825 | 3.447
best / best / off | 3/3 | 1193.394 | 783.465 | 0.913
best / best / poor | 3/3 | 307.561 | 896.212 | 3.536
best / joint_best / joint_best | 3/3 | 306.381 | 896.212 | 3.544
best / joint_poor / joint_poor | 3/3 | 316.604 | 1342.106 | 3.430
best / off / best | 3/3 | 326.434 | 858.825 | 3.327
best / off / off | 3/3 | 1241.858 | 785.106 | 0.877
best / off / poor | 3/3 | 328.519 | 896.212 | 3.312
best / poor / best | 3/3 | 315.203 | 858.825 | 3.456
best / poor / off | 3/3 | 1955.524 | 783.465 | 0.557
best / poor / poor | 3/3 | 307.183 | 896.212 | 3.545
off / best / best | 3/3 | 199.428 | 841.497 | 5.458
off / best / off | 3/3 | 1042.430 | 766.161 | 1.044
off / best / poor | 3/3 | 189.775 | 878.158 | 5.732
off / off / best | 3/3 | 212.713 | 843.138 | 5.105
off / off / off | 3/3 | 1089.998 | 766.161 | 1.000
off / off / poor | 3/3 | 214.280 | 878.158 | 5.067
off / poor / best | 3/3 | 199.327 | 841.497 | 5.449
off / poor / off | 3/3 | 1806.638 | 766.161 | 0.603
off / poor / poor | 3/3 | 189.806 | 878.158 | 5.734
poor / best / best | 3/3 | 260.376 | 848.396 | 4.186
poor / best / off | 3/3 | 1106.831 | 772.215 | 0.985
poor / best / poor | 3/3 | 252.114 | 884.962 | 4.323
poor / joint_best / joint_best | 3/3 | 251.901 | 884.962 | 4.318
poor / joint_poor / joint_poor | 3/3 | 261.953 | 1330.856 | 4.159
poor / off / best | 3/3 | 270.109 | 848.396 | 4.035
poor / off / off | 3/3 | 1153.827 | 773.856 | 0.945
poor / off / poor | 3/3 | 273.418 | 884.962 | 3.978
poor / poor / best | 3/3 | 259.896 | 848.396 | 4.194
poor / poor / off | 3/3 | 1867.822 | 772.215 | 0.584
poor / poor / poor | 3/3 | 252.617 | 884.962 | 4.314

Batch 8, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 606.970 | 921.380 | 4.019
best / best / off | 3/3 | 2671.042 | 799.774 | 0.913
best / best / poor | 3/3 | 624.930 | 1342.108 | 3.903
best / joint_best / joint_best | 3/3 | 605.745 | 921.380 | 4.023
best / joint_poor / joint_poor | 3/3 | 625.127 | 874.304 | 3.902
best / off / best | 3/3 | 651.341 | 921.380 | 3.745
best / off / off | 3/3 | 2773.117 | 799.774 | 0.880
best / off / poor | 3/3 | 647.729 | 1342.108 | 3.762
best / poor / best | 3/3 | 605.487 | 921.380 | 4.024
best / poor / off | 3/3 | 4444.725 | 799.774 | 0.549
best / poor / poor | 3/3 | 625.510 | 1342.108 | 3.895
off / best / best | 3/3 | 393.202 | 855.812 | 6.203
off / best / off | 3/3 | 2339.122 | 782.047 | 1.042
off / best / poor | 3/3 | 373.696 | 903.654 | 6.527
off / off / best | 3/3 | 418.955 | 855.858 | 5.822
off / off / off | 3/3 | 2439.193 | 782.047 | 1.000
off / off / poor | 3/3 | 423.091 | 903.654 | 5.765
off / poor / best | 3/3 | 393.171 | 855.812 | 6.204
off / poor / off | 3/3 | 4125.852 | 782.047 | 0.591
off / poor / poor | 3/3 | 374.277 | 903.654 | 6.517
poor / best / best | 3/3 | 515.150 | 863.054 | 4.730
poor / best / off | 3/3 | 2476.994 | 788.524 | 0.985
poor / best / poor | 3/3 | 497.308 | 910.130 | 4.905
poor / joint_best / joint_best | 3/3 | 496.807 | 910.130 | 4.910
poor / joint_poor / joint_poor | 3/3 | 515.696 | 1330.858 | 4.728
poor / off / best | 3/3 | 536.026 | 863.530 | 4.546
poor / off / off | 3/3 | 2574.370 | 788.524 | 0.947
poor / off / poor | 3/3 | 537.976 | 910.130 | 4.529
poor / poor / best | 3/3 | 514.251 | 863.054 | 4.743
poor / poor / off | 3/3 | 4256.426 | 788.524 | 0.573
poor / poor / poor | 3/3 | 495.887 | 910.130 | 4.914

Batch 8, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 411.710 | 1532.781 | 10.260
best / best / off | 3/3 | 4274.001 | 974.073 | 0.987
best / best / poor | 3/3 | 399.687 | 1427.398 | 10.553
best / joint_best / joint_best | 3/3 | 400.369 | 1427.398 | 10.551
best / joint_poor / joint_poor | 3/3 | 419.962 | 1262.219 | 10.050
best / off / best | 3/3 | 429.959 | 1556.781 | 9.825
best / off / off | 3/3 | 4727.317 | 999.456 | 0.894
best / off / poor | 3/3 | 433.006 | 1427.398 | 9.756
best / poor / best | 3/3 | 410.538 | 1532.781 | 10.289
best / poor / off | 3/3 | 11324.883 | 974.073 | 0.373
best / poor / poor | 3/3 | 400.901 | 1427.398 | 10.528
off / best / best | 3/3 | 287.582 | 1514.656 | 14.702
off / best / off | 3/3 | 3783.595 | 955.948 | 1.117
off / best / poor | 3/3 | 299.829 | 1409.273 | 14.107
off / off / best | 3/3 | 302.872 | 1538.656 | 13.957
off / off / off | 3/3 | 4224.217 | 981.331 | 1.000
off / off / poor | 3/3 | 308.433 | 1409.273 | 13.694
off / poor / best | 3/3 | 287.779 | 1514.656 | 14.696
off / poor / off | 3/3 | 10834.326 | 955.948 | 0.390
off / poor / poor | 3/3 | 301.958 | 1409.273 | 13.989
poor / best / best | 3/3 | 349.658 | 1250.969 | 12.087
poor / best / off | 3/3 | 3988.205 | 962.823 | 1.059
poor / best / poor | 3/3 | 339.315 | 1416.148 | 12.431
poor / joint_best / joint_best | 3/3 | 339.574 | 1416.148 | 12.443
poor / joint_poor / joint_poor | 3/3 | 368.878 | 1416.148 | 11.454
poor / off / best | 3/3 | 369.848 | 1274.969 | 11.440
poor / off / off | 3/3 | 4440.387 | 988.206 | 0.951
poor / off / poor | 3/3 | 372.074 | 1416.148 | 11.358
poor / poor / best | 3/3 | 348.688 | 1250.969 | 12.124
poor / poor / off | 3/3 | 11038.248 | 962.823 | 0.383
poor / poor / poor | 3/3 | 339.753 | 1416.148 | 12.440

Batch 8, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 700.395 | 1427.400 | 12.530
best / best / off | 3/3 | 8853.740 | 990.202 | 0.990
best / best / poor | 3/3 | 722.491 | 1532.783 | 12.144
best / joint_best / joint_best | 3/3 | 700.407 | 1427.400 | 12.500
best / joint_poor / joint_poor | 3/3 | 730.847 | 1280.221 | 12.008
best / off / best | 3/3 | 753.910 | 1427.400 | 11.641
best / off / off | 3/3 | 9783.355 | 1031.994 | 0.895
best / off / poor | 3/3 | 752.745 | 1556.783 | 11.659
best / poor / best | 3/3 | 698.706 | 1427.400 | 12.560
best / poor / off | 3/3 | 23763.907 | 990.202 | 0.369
best / poor / poor | 3/3 | 721.677 | 1532.783 | 12.132
off / best / best | 3/3 | 482.368 | 1514.658 | 18.171
off / best / off | 3/3 | 7846.264 | 972.077 | 1.117
off / best / poor | 3/3 | 489.129 | 1409.275 | 17.921
off / off / best | 3/3 | 513.575 | 1538.658 | 17.048
off / off / off | 3/3 | 8765.145 | 1013.869 | 1.000
off / off / poor | 3/3 | 521.440 | 1409.275 | 16.791
off / poor / best | 3/3 | 486.914 | 1514.658 | 18.024
off / poor / off | 3/3 | 22766.225 | 972.077 | 0.385
off / poor / poor | 3/3 | 493.797 | 1409.275 | 17.745
poor / best / best | 3/3 | 605.420 | 1521.533 | 14.463
poor / best / off | 3/3 | 8268.494 | 978.952 | 1.061
poor / best / poor | 3/3 | 582.398 | 1416.150 | 15.069
poor / joint_best / joint_best | 3/3 | 586.017 | 1416.150 | 14.976
poor / joint_poor / joint_poor | 3/3 | 616.856 | 1521.533 | 14.195
poor / off / best | 3/3 | 637.560 | 1545.533 | 13.765
poor / off / off | 3/3 | 9182.583 | 1020.744 | 0.955
poor / off / poor | 3/3 | 637.889 | 1416.150 | 13.742
poor / poor / best | 3/3 | 605.685 | 1521.533 | 14.471
poor / poor / off | 3/3 | 23182.970 | 978.952 | 0.378
poor / poor / poor | 3/3 | 583.925 | 1416.150 | 15.011

Batch 8, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 517.640 | 1669.714 | 15.919
best / best / off | 3/3 | 7802.076 | 1164.682 | 1.057
best / best / poor | 3/3 | 547.213 | 1979.211 | 15.066
best / joint_best / joint_best | 3/3 | 512.621 | 1979.211 | 16.070
best / joint_poor / joint_poor | 3/3 | 633.788 | 1979.211 | 12.995
best / off / best | 3/3 | 554.678 | 1962.440 | 14.859
best / off / off | 3/3 | 9070.942 | 1468.995 | 0.909
best / off / poor | 3/3 | 558.291 | 2118.222 | 14.744
best / poor / best | 3/3 | 522.151 | 1669.714 | 15.786
best / poor / off | 3/3 | 27913.688 | 1164.682 | 0.295
best / poor / poor | 3/3 | 550.377 | 1979.211 | 14.977
off / best / best | 3/3 | 437.508 | 1708.581 | 18.836
off / best / off | 3/3 | 7015.845 | 1147.104 | 1.174
off / best / poor | 3/3 | 463.328 | 1962.086 | 17.790
off / off / best | 3/3 | 423.498 | 1999.581 | 19.436
off / off / off | 3/3 | 8242.694 | 1450.870 | 1.000
off / off / poor | 3/3 | 425.830 | 2097.347 | 19.330
off / poor / best | 3/3 | 441.164 | 1708.581 | 18.669
off / poor / off | 3/3 | 27061.906 | 1147.104 | 0.305
off / poor / poor | 3/3 | 466.837 | 1962.086 | 17.656
poor / best / best | 3/3 | 466.426 | 1659.464 | 17.659
poor / best / off | 3/3 | 7361.812 | 1153.432 | 1.119
poor / best / poor | 3/3 | 494.474 | 1967.961 | 16.671
poor / joint_best / joint_best | 3/3 | 451.635 | 1712.206 | 18.249
poor / joint_poor / joint_poor | 3/3 | 582.929 | 1967.961 | 14.140
poor / off / best | 3/3 | 488.440 | 1951.464 | 16.852
poor / off / off | 3/3 | 8597.606 | 1457.745 | 0.958
poor / off / poor | 3/3 | 493.848 | 2105.972 | 16.695
poor / poor / best | 3/3 | 470.440 | 1659.464 | 17.509
poor / poor / off | 3/3 | 27418.606 | 1153.432 | 0.300
poor / poor / poor | 3/3 | 498.688 | 1967.961 | 16.529

Batch 8, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 3/3 | 826.672 | 1687.896 | 20.280
best / best / off | 3/3 | 15941.450 | 1180.084 | 1.052
best / best / poor | 3/3 | 868.465 | 1979.213 | 19.304
best / joint_best / joint_best | 3/3 | 805.653 | 1979.213 | 20.809
best / joint_poor / joint_poor | 3/3 | 1024.927 | 1979.213 | 16.364
best / off / best | 3/3 | 876.228 | 1980.896 | 19.142
best / off / off | 3/3 | 18483.509 | 1517.033 | 0.907
best / off / poor | 3/3 | 879.053 | 2118.224 | 19.080
best / poor / best | 3/3 | 827.316 | 1687.896 | 20.264
best / poor / off | 3/3 | 57462.003 | 1180.084 | 0.292
best / poor / poor | 3/3 | 876.733 | 1979.213 | 19.122
off / best / best | 3/3 | 670.686 | 1708.583 | 24.996
off / best / off | 3/3 | 14291.961 | 1162.089 | 1.174
off / best / poor | 3/3 | 724.713 | 1962.088 | 23.133
off / off / best | 3/3 | 633.101 | 1999.583 | 26.492
off / off / off | 3/3 | 16772.348 | 1498.908 | 1.000
off / off / poor | 3/3 | 633.668 | 2097.349 | 26.469
off / poor / best | 3/3 | 678.688 | 1708.583 | 24.710
off / poor / off | 3/3 | 55693.365 | 1162.089 | 0.301
off / poor / poor | 3/3 | 732.582 | 1962.088 | 22.895
poor / best / best | 3/3 | 721.905 | 1675.646 | 23.233
poor / best / off | 3/3 | 15030.118 | 1168.834 | 1.116
poor / best / poor | 3/3 | 777.613 | 1967.963 | 21.565
poor / joint_best / joint_best | 3/3 | 708.839 | 1967.963 | 23.663
poor / joint_poor / joint_poor | 3/3 | 932.861 | 1967.963 | 17.971
poor / off / best | 3/3 | 757.558 | 1969.646 | 22.142
poor / off / off | 3/3 | 17459.379 | 1505.783 | 0.961
poor / off / poor | 3/3 | 763.690 | 2105.974 | 21.962
poor / poor / best | 3/3 | 728.881 | 1675.646 | 23.011
poor / poor / off | 3/3 | 56443.814 | 1168.834 | 0.297
poor / poor / poor | 3/3 | 785.380 | 1967.963 | 21.355

## Source and provenance
Study: 20261116_e2e_ax_v1
Source and dataset hashes: ../SNAPSHOT_SHA256.json; search plans and matrix-plan hashes retain selection provenance.
Raw timings, numerical errors and dtype audits: calibration-*.json and confirmation-*.json.
Natural-task outputs: quality-*.json. Training and checkpoint hashes: training.json.
No test score is used to select configurations. Diagnostic results are retained.


## Measured sensitivity figures
![Measured sensitivity](core_sensitivity.png)
![Measured sensitivity](quality_cost.png)
![Measured sensitivity](lr_sensitivity.png)
![Measured sensitivity](joint_vs_individual.png)


================================================================================
# E2E restaurants FP16
================================================================================

# E2E restaurant generation: e2e_fp16
Status: COMPLETE

Contribution: measured integration of LoRA, a local FA1-derived prototype and KV caching; no new algorithm is claimed.
Best/poor means observed within a warm-started Ax Bayesian search. Equal example budgets do not imply equal updates.
FP32 precedes FP16; FP16 starts only after successful completion of the FP32 report gate.
FP16 means autocast with FP32 master parameters/gradients/AdamW state and stable reductions. TF32 is disabled in both policies.
Search selects by validation token NLL. Semantic slot accuracy is a separate measured generation objective.
Fact grading uses the pinned upstream E2E heuristic scorer; it allows paraphrases but is not a complete factuality judge.
Semantic error includes missing, added, wrong and repeated slot realizations. No exact reference-string requirement.
Human audits are exported but remain UNREVIEWED until independently annotated. Fluency is not established by slot accuracy.
Full fine-tuning has fewer search candidates; method-only superiority is not established.

## Training hyperparameter sensitivity
Ax uses 90 grid initialization trials plus 30 model-based screening attempts; nine finalists retrained at full budget plus 16 model-based full-budget attempts. Budgets use separate surrogates. Imported grid points were not proposed by Ax.
Microbatch and padded length are measured separately after selection; AdamW remains fixed.
Budget 1200: 120 observed candidates; best/worst validation NLL 1.60327/2.39098; ratio 1.491. This is NLL sensitivity, not an accuracy multiplier.
Best configuration: {"rank": 32, "scale": 4.0, "lr": 0.0005909856419340376, "targets": "all", "dropout": 0.0, "weight_decay": 0.1, "batch": 8, "microbatch": 8, "length": 256}
Poor configuration: {"rank": 2, "scale": 1.0, "lr": 0.0001, "targets": "attention", "dropout": 0.0, "weight_decay": 0.0, "batch": 8, "microbatch": 8, "length": 256}
Budget 9600: 30 observed candidates; best/worst validation NLL 1.48709/1.59206; ratio 1.071. This is NLL sensitivity, not an accuracy multiplier.
Best configuration: {"rank": 16, "scale": 2.0, "lr": 0.0007429436763203308, "targets": "all", "dropout": 0.06178985888128291, "weight_decay": 0.1, "batch": 32, "microbatch": 8, "length": 256}
Poor configuration: {"rank": 16, "scale": 4.0, "lr": 0.001, "targets": "all", "dropout": 0.0, "weight_decay": 0.0, "batch": 8, "microbatch": 8, "length": 256}

## Does AdamW learning rate matter?
27 matched three-rate groups; median worst/best NLL ratio 1.151; median absolute NLL spread 0.259079.
Best-rate frequencies: {"0.001": 27}
These screening contrasts fix rank, scale, target projections, seed, GPU class, example budget and sample stream. One seed and checkpoint selection limit causal/generalization claims. AdamW itself is held fixed.

## Different user priorities
TRAINING_PARETO.csv separates validation NLL, total successful-update compute and peak allocated training memory; frontiers are computed within each adaptation method.
Training compute excludes evaluation/checkpoint overhead; trajectory wall time is also retained. Median update latency alone is not total training time when batch changes update count.
Serving latency/memory are separate from training cost. Inferior quality cannot be exchanged for speed without explicitly stating the quality requirement.
PRIORITY_PROFILES.csv gives fastest-compute and lowest-memory candidates under 0%, 10%, or 25% relative validation-NLL allowances. These are illustrative NLL constraints, not established acceptable semantic-quality losses.

## Individual versus combined settings
See CALIBRATION.csv, CONFIRMATION.csv, COMPARISONS.csv and the full factorial section below. Independent attention/cache choices and joint choices use the same checkpoint/workload, separate calibration/confirmation prompts, randomized case order and seven confirmation timings.
Only strict parity-passing cells can substantiate output-preserving speed claims. Direct combined measurements are used; isolated speedups are never multiplied.

## Full integration matrix
# Optimization matrix: e2e / fp16
Status: COMPLETE

Design: 27 off/best/poor combinations plus four jointly selected attention/cache cases.
Best and poor are observed finite-grid choices. Training configurations were fixed from prior validation.
Poor LoRA was selected by worst seed-42 full-budget validation loss, then retrained on three seeds.
Off LoRA means the selected full-fine-tuning control; this is not an unadapted pretrained model.
Attention/cache best and poor are calibrated independently per checkpoint and workload; joint cases use paired settings.
Calibration uses a distinct prompt stream and three timings; confirmation uses seven timings and three training seeds.
Strict parity is checked against each checkpoint on eager/no-cache, not between different trained checkpoints.
Failures remain diagnostic. Complete artifact coverage does not mean every optimization passed correctness.
Task quality uses natural held-out examples with canonical serving choices (batch 1, canonical prompt 128/output 32; natural output budget 96).
E2E generates descriptions; natural quality and synthetic serving costs are reported separately.
Timing SD within an allocation and variation across model seeds are not independent hardware replications.
Official cleaned E2E splits are MR-disjoint; full/LoRA search budgets are unequal.

Coverage: {"actual": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "confirmation_status": {"ok": 560, "parity_failed": 1672}, "expected": {"calibration": 2592, "confirmation": 2232, "quality": 93, "training": 9}, "repetitions_ok": true, "status": "COMPLETE"}

## Frozen training configurations
off: {"batch": 32, "dropout": 0.06178985888128291, "length": 256, "lr": 0.0001, "method": "full", "microbatch": 8, "rank": 16, "scale": 2.0, "targets": "all", "weight_decay": 0.1}
best: {"batch": 32, "dropout": 0.06178985888128291, "length": 256, "lr": 0.0007429436763203308, "method": "lora", "microbatch": 8, "rank": 16, "scale": 2.0, "targets": "all", "weight_decay": 0.1}
poor: {"batch": 8, "dropout": 0.0, "length": 256, "lr": 0.001, "method": "lora", "microbatch": 8, "rank": 16, "scale": 4.0, "targets": "all", "weight_decay": 0.0}

## Task quality by state (mean across available seeds)

LoRA / Attention / Cache | seeds | metrics
best / best / best | 3/3 | added=0.013856, missing=0.039216, wrong=0.0033987, repeated=0, slot_error_rate=0.056471, semantic_exact=0.69333, slot_coverage=0.96062, termination_rate=0.995, mean_output_tokens=30.802
best / best / off | 3/3 | added=0.013856, missing=0.040784, wrong=0.0039216, repeated=0, slot_error_rate=0.058562, semantic_exact=0.685, slot_coverage=0.95854, termination_rate=0.99667, mean_output_tokens=30.632
best / best / poor | 3/3 | added=0.013856, missing=0.039216, wrong=0.0033987, repeated=0, slot_error_rate=0.056471, semantic_exact=0.69333, slot_coverage=0.96062, termination_rate=0.995, mean_output_tokens=30.802
best / joint_best / joint_best | 3/3 | added=0.013856, missing=0.039216, wrong=0.0033987, repeated=0, slot_error_rate=0.056471, semantic_exact=0.69333, slot_coverage=0.96062, termination_rate=0.995, mean_output_tokens=30.802
best / joint_poor / joint_poor | 3/3 | added=0.013595, missing=0.04, wrong=0.0033987, repeated=0, slot_error_rate=0.056993, semantic_exact=0.68667, slot_coverage=0.96007, termination_rate=0.995, mean_output_tokens=30.698
best / off / best | 3/3 | added=0.013333, missing=0.039739, wrong=0.0033987, repeated=0, slot_error_rate=0.056471, semantic_exact=0.695, slot_coverage=0.96015, termination_rate=0.995, mean_output_tokens=30.712
best / off / off | 3/3 | added=0.013333, missing=0.040261, wrong=0.0033987, repeated=0, slot_error_rate=0.056993, semantic_exact=0.69, slot_coverage=0.9599, termination_rate=0.995, mean_output_tokens=30.782
best / off / poor | 3/3 | added=0.013333, missing=0.039739, wrong=0.0033987, repeated=0, slot_error_rate=0.056471, semantic_exact=0.695, slot_coverage=0.96015, termination_rate=0.995, mean_output_tokens=30.712
best / poor / best | 3/3 | added=0.013856, missing=0.039216, wrong=0.0033987, repeated=0, slot_error_rate=0.056471, semantic_exact=0.69333, slot_coverage=0.96062, termination_rate=0.995, mean_output_tokens=30.802
best / poor / off | 3/3 | added=0.013856, missing=0.040784, wrong=0.0039216, repeated=0, slot_error_rate=0.058562, semantic_exact=0.685, slot_coverage=0.95854, termination_rate=0.99667, mean_output_tokens=30.632
best / poor / poor | 3/3 | added=0.013856, missing=0.039216, wrong=0.0033987, repeated=0, slot_error_rate=0.056471, semantic_exact=0.69333, slot_coverage=0.96062, termination_rate=0.995, mean_output_tokens=30.802
off / best / best | 3/3 | added=0.012549, missing=0.079477, wrong=0.0020915, repeated=0.00052288, slot_error_rate=0.094641, semantic_exact=0.515, slot_coverage=0.92509, termination_rate=0.99833, mean_output_tokens=28.04
off / best / off | 3/3 | added=0.011765, missing=0.080523, wrong=0.0018301, repeated=0.00052288, slot_error_rate=0.094641, semantic_exact=0.51667, slot_coverage=0.92444, termination_rate=0.99833, mean_output_tokens=28.103
off / best / poor | 3/3 | added=0.012549, missing=0.079477, wrong=0.0020915, repeated=0.00052288, slot_error_rate=0.094641, semantic_exact=0.515, slot_coverage=0.92509, termination_rate=0.99833, mean_output_tokens=28.04
off / off / best | 3/3 | added=0.011765, missing=0.08, wrong=0.0018301, repeated=0.00052288, slot_error_rate=0.094118, semantic_exact=0.515, slot_coverage=0.92475, termination_rate=0.99833, mean_output_tokens=27.988
off / off / off | 3/3 | added=0.012288, missing=0.079216, wrong=0.0018301, repeated=0.00052288, slot_error_rate=0.093856, semantic_exact=0.51667, slot_coverage=0.92568, termination_rate=0.99833, mean_output_tokens=28.083
off / off / poor | 3/3 | added=0.011765, missing=0.08, wrong=0.0018301, repeated=0.00052288, slot_error_rate=0.094118, semantic_exact=0.515, slot_coverage=0.92475, termination_rate=0.99833, mean_output_tokens=27.988
off / poor / best | 3/3 | added=0.011765, missing=0.080784, wrong=0.0018301, repeated=0.00052288, slot_error_rate=0.094902, semantic_exact=0.51333, slot_coverage=0.92443, termination_rate=0.99833, mean_output_tokens=28.045
off / poor / off | 3/3 | added=0.012549, missing=0.079477, wrong=0.0018301, repeated=0.00052288, slot_error_rate=0.094379, semantic_exact=0.515, slot_coverage=0.92532, termination_rate=0.99833, mean_output_tokens=28.072
off / poor / poor | 3/3 | added=0.011765, missing=0.080784, wrong=0.0018301, repeated=0.00052288, slot_error_rate=0.094902, semantic_exact=0.51333, slot_coverage=0.92443, termination_rate=0.99833, mean_output_tokens=28.045
poor / best / best | 3/3 | added=0.0091503, missing=0.082353, wrong=0.0026144, repeated=0, slot_error_rate=0.094118, semantic_exact=0.49833, slot_coverage=0.92153, termination_rate=1, mean_output_tokens=27.613
poor / best / off | 3/3 | added=0.0091503, missing=0.081307, wrong=0.0026144, repeated=0, slot_error_rate=0.093072, semantic_exact=0.50667, slot_coverage=0.92219, termination_rate=1, mean_output_tokens=27.757
poor / best / poor | 3/3 | added=0.0091503, missing=0.082353, wrong=0.0026144, repeated=0, slot_error_rate=0.094118, semantic_exact=0.49833, slot_coverage=0.92153, termination_rate=1, mean_output_tokens=27.613
poor / joint_best / joint_best | 3/3 | added=0.0091503, missing=0.082353, wrong=0.0026144, repeated=0, slot_error_rate=0.094118, semantic_exact=0.49833, slot_coverage=0.92153, termination_rate=1, mean_output_tokens=27.613
poor / joint_poor / joint_poor | 3/3 | added=0.0091503, missing=0.082353, wrong=0.0026144, repeated=0, slot_error_rate=0.094118, semantic_exact=0.49833, slot_coverage=0.92153, termination_rate=1, mean_output_tokens=27.613
poor / off / best | 3/3 | added=0.0086275, missing=0.081046, wrong=0.0023529, repeated=0, slot_error_rate=0.092026, semantic_exact=0.50833, slot_coverage=0.92296, termination_rate=1, mean_output_tokens=27.713
poor / off / off | 3/3 | added=0.0088889, missing=0.08183, wrong=0.0023529, repeated=0, slot_error_rate=0.093072, semantic_exact=0.50167, slot_coverage=0.92198, termination_rate=1, mean_output_tokens=27.682
poor / off / poor | 3/3 | added=0.0086275, missing=0.081046, wrong=0.0023529, repeated=0, slot_error_rate=0.092026, semantic_exact=0.50833, slot_coverage=0.92296, termination_rate=1, mean_output_tokens=27.713
poor / poor / best | 3/3 | added=0.0088889, missing=0.081307, wrong=0.0023529, repeated=0, slot_error_rate=0.092549, semantic_exact=0.50833, slot_coverage=0.92278, termination_rate=1, mean_output_tokens=27.715
poor / poor / off | 3/3 | added=0.0096732, missing=0.081307, wrong=0.0023529, repeated=0, slot_error_rate=0.093333, semantic_exact=0.50333, slot_coverage=0.92285, termination_rate=1, mean_output_tokens=27.723
poor / poor / poor | 3/3 | added=0.0088889, missing=0.081307, wrong=0.0023529, repeated=0, slot_error_rate=0.092549, semantic_exact=0.50833, slot_coverage=0.92278, termination_rate=1, mean_output_tokens=27.715

## Confirmation by workload

Latency and peak memory are medians across seed medians. Speed ratio uses the all-off control.
Each row reports passing seeds; partial passing coverage cannot support a blanket speed claim.

Batch 1, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 399.418 | 769.404 | -
best / best / off | 0/3 | 418.270 | 767.559 | -
best / best / poor | 0/3 | 391.457 | 771.408 | -
best / joint_best / joint_best | 0/3 | 391.297 | 771.408 | -
best / joint_poor / joint_poor | 0/3 | 400.394 | 810.439 | -
best / off / best | 2/3 | 413.373 | 769.404 | -
best / off / off | 3/3 | 435.394 | 767.559 | 0.596
best / off / poor | 2/3 | 417.132 | 771.408 | -
best / poor / best | 0/3 | 399.321 | 769.404 | -
best / poor / off | 0/3 | 419.367 | 767.559 | -
best / poor / poor | 0/3 | 391.332 | 771.408 | -
off / best / best | 0/3 | 236.711 | 799.939 | -
off / best / off | 0/3 | 237.125 | 757.684 | -
off / best / poor | 0/3 | 225.808 | 761.533 | -
off / off / best | 3/3 | 255.169 | 799.939 | 1.019
off / off / off | 3/3 | 260.109 | 757.684 | 1.000
off / off / poor | 3/3 | 255.681 | 761.533 | 1.015
off / poor / best | 0/3 | 236.249 | 799.939 | -
off / poor / off | 0/3 | 237.352 | 757.684 | -
off / poor / poor | 0/3 | 226.167 | 761.533 | -
poor / best / best | 0/3 | 402.668 | 769.404 | -
poor / best / off | 0/3 | 419.965 | 767.559 | -
poor / best / poor | 0/3 | 394.468 | 771.408 | -
poor / joint_best / joint_best | 0/3 | 393.073 | 771.408 | -
poor / joint_poor / joint_poor | 0/3 | 402.908 | 810.439 | -
poor / off / best | 3/3 | 412.659 | 769.404 | 0.627
poor / off / off | 3/3 | 438.217 | 767.559 | 0.593
poor / off / poor | 3/3 | 420.302 | 771.408 | 0.613
poor / poor / best | 0/3 | 403.244 | 769.404 | -
poor / poor / off | 0/3 | 420.052 | 767.559 | -
poor / poor / poor | 0/3 | 393.085 | 771.408 | -

Batch 1, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 794.772 | 770.530 | -
best / best / off | 0/3 | 835.537 | 767.841 | -
best / best / poor | 0/3 | 780.155 | 773.659 | -
best / joint_best / joint_best | 0/3 | 781.271 | 773.659 | -
best / joint_poor / joint_poor | 0/3 | 798.250 | 810.440 | -
best / off / best | 3/3 | 824.152 | 770.530 | 0.623
best / off / off | 3/3 | 868.715 | 767.841 | 0.591
best / off / poor | 3/3 | 831.102 | 773.659 | 0.618
best / poor / best | 0/3 | 794.217 | 770.530 | -
best / poor / off | 0/3 | 836.123 | 767.841 | -
best / poor / poor | 0/3 | 779.507 | 773.659 | -
off / best / best | 0/3 | 471.694 | 799.940 | -
off / best / off | 0/3 | 470.881 | 757.966 | -
off / best / poor | 0/3 | 447.879 | 763.784 | -
off / off / best | 3/3 | 507.827 | 799.940 | 1.020
off / off / off | 3/3 | 516.746 | 757.966 | 1.000
off / off / poor | 3/3 | 509.712 | 763.784 | 1.012
off / poor / best | 0/3 | 472.145 | 799.940 | -
off / poor / off | 0/3 | 470.024 | 757.966 | -
off / poor / poor | 0/3 | 449.938 | 763.784 | -
poor / best / best | 0/3 | 798.766 | 770.530 | -
poor / best / off | 0/3 | 839.200 | 767.841 | -
poor / best / poor | 0/3 | 784.619 | 773.659 | -
poor / joint_best / joint_best | 0/3 | 783.033 | 773.659 | -
poor / joint_poor / joint_poor | 0/3 | 802.743 | 810.440 | -
poor / off / best | 2/3 | 827.534 | 770.530 | -
poor / off / off | 3/3 | 871.486 | 767.841 | 0.588
poor / off / poor | 2/3 | 836.798 | 773.659 | -
poor / poor / best | 0/3 | 801.310 | 770.530 | -
poor / poor / off | 0/3 | 835.922 | 767.841 | -
poor / poor / poor | 0/3 | 785.015 | 773.659 | -

Batch 1, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 405.037 | 773.625 | -
best / best / off | 0/3 | 415.667 | 768.406 | -
best / best / poor | 0/3 | 392.911 | 778.301 | -
best / joint_best / joint_best | 0/3 | 392.571 | 778.301 | -
best / joint_poor / joint_poor | 0/3 | 405.313 | 773.625 | -
best / off / best | 3/3 | 416.936 | 773.625 | 0.603
best / off / off | 3/3 | 433.123 | 768.406 | 0.581
best / off / poor | 3/3 | 419.329 | 778.301 | 0.598
best / poor / best | 0/3 | 405.040 | 773.625 | -
best / poor / off | 0/3 | 415.128 | 768.406 | -
best / poor / poor | 0/3 | 392.804 | 778.301 | -
off / best / best | 0/3 | 237.467 | 800.785 | -
off / best / off | 0/3 | 230.118 | 758.531 | -
off / best / poor | 0/3 | 227.667 | 768.426 | -
off / off / best | 3/3 | 255.943 | 800.785 | 0.983
off / off / off | 3/3 | 251.438 | 758.531 | 1.000
off / off / poor | 3/3 | 258.056 | 768.426 | 0.974
off / poor / best | 0/3 | 237.312 | 800.785 | -
off / poor / off | 0/3 | 230.667 | 758.531 | -
off / poor / poor | 0/3 | 227.676 | 768.426 | -
poor / best / best | 0/3 | 406.285 | 773.625 | -
poor / best / off | 0/3 | 415.738 | 768.406 | -
poor / best / poor | 0/3 | 395.091 | 778.301 | -
poor / joint_best / joint_best | 0/3 | 395.518 | 778.301 | -
poor / joint_poor / joint_poor | 0/3 | 407.437 | 773.625 | -
poor / off / best | 2/3 | 418.982 | 773.625 | -
poor / off / off | 3/3 | 434.715 | 768.406 | 0.580
poor / off / poor | 2/3 | 421.091 | 778.301 | -
poor / poor / best | 0/3 | 407.238 | 773.625 | -
poor / poor / off | 0/3 | 415.497 | 768.406 | -
poor / poor / poor | 0/3 | 395.817 | 778.301 | -

Batch 1, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 798.559 | 811.285 | -
best / best / off | 0/3 | 829.317 | 768.687 | -
best / best / poor | 0/3 | 779.363 | 780.411 | -
best / joint_best / joint_best | 0/3 | 779.181 | 780.411 | -
best / joint_poor / joint_poor | 0/3 | 806.475 | 774.750 | -
best / off / best | 3/3 | 825.352 | 811.285 | 0.605
best / off / off | 3/3 | 862.612 | 768.687 | 0.581
best / off / poor | 3/3 | 830.313 | 780.411 | 0.600
best / poor / best | 0/3 | 797.167 | 811.285 | -
best / poor / off | 0/3 | 828.420 | 768.687 | -
best / poor / poor | 0/3 | 781.108 | 780.411 | -
off / best / best | 0/3 | 472.423 | 800.785 | -
off / best / off | 0/3 | 458.853 | 758.812 | -
off / best / poor | 0/3 | 450.730 | 770.536 | -
off / off / best | 3/3 | 507.537 | 800.785 | 0.987
off / off / off | 3/3 | 501.912 | 758.812 | 1.000
off / off / poor | 3/3 | 511.374 | 770.536 | 0.979
off / poor / best | 0/3 | 471.455 | 800.785 | -
off / poor / off | 0/3 | 458.947 | 758.812 | -
off / poor / poor | 0/3 | 450.223 | 770.536 | -
poor / best / best | 0/3 | 800.764 | 811.285 | -
poor / best / off | 0/3 | 829.617 | 768.687 | -
poor / best / poor | 0/3 | 782.530 | 780.411 | -
poor / joint_best / joint_best | 0/3 | 783.179 | 780.411 | -
poor / joint_poor / joint_poor | 0/3 | 812.795 | 774.750 | -
poor / off / best | 3/3 | 827.251 | 811.285 | 0.606
poor / off / off | 3/3 | 862.445 | 768.687 | 0.578
poor / off / poor | 3/3 | 833.954 | 780.411 | 0.599
poor / poor / best | 0/3 | 801.530 | 811.285 | -
poor / poor / off | 0/3 | 830.494 | 768.687 | -
poor / poor / poor | 0/3 | 783.679 | 780.411 | -

Batch 1, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 401.117 | 817.669 | -
best / best / off | 0/3 | 421.077 | 772.770 | -
best / best / poor | 0/3 | 395.889 | 812.060 | -
best / joint_best / joint_best | 0/3 | 395.604 | 812.060 | -
best / joint_poor / joint_poor | 0/3 | 403.201 | 791.759 | -
best / off / best | 3/3 | 414.701 | 817.669 | 0.625
best / off / off | 3/3 | 439.124 | 772.770 | 0.588
best / off / poor | 3/3 | 420.425 | 812.810 | 0.616
best / poor / best | 0/3 | 401.908 | 817.669 | -
best / poor / off | 0/3 | 420.895 | 772.770 | -
best / poor / poor | 0/3 | 395.767 | 812.060 | -
off / best / best | 0/3 | 238.278 | 803.544 | -
off / best / off | 0/3 | 249.527 | 762.895 | -
off / best / poor | 0/3 | 230.865 | 802.185 | -
off / off / best | 3/3 | 257.402 | 803.544 | 1.013
off / off / off | 3/3 | 260.738 | 762.895 | 1.000
off / off / poor | 3/3 | 260.181 | 802.935 | 0.996
off / poor / best | 0/3 | 238.157 | 803.544 | -
off / poor / off | 0/3 | 327.135 | 762.895 | -
off / poor / poor | 0/3 | 230.806 | 802.185 | -
poor / best / best | 0/3 | 403.883 | 817.669 | -
poor / best / off | 0/3 | 423.917 | 772.770 | -
poor / best / poor | 0/3 | 405.946 | 791.759 | -
poor / joint_best / joint_best | 0/3 | 397.511 | 812.060 | -
poor / joint_poor / joint_poor | 0/3 | 405.779 | 791.759 | -
poor / off / best | 3/3 | 417.253 | 817.669 | 0.621
poor / off / off | 3/3 | 442.867 | 772.770 | 0.584
poor / off / poor | 3/3 | 420.873 | 791.759 | 0.616
poor / poor / best | 0/3 | 403.522 | 817.669 | -
poor / poor / off | 0/3 | 423.254 | 772.770 | -
poor / poor / poor | 0/3 | 405.286 | 791.759 | -

Batch 1, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 799.514 | 817.669 | -
best / best / off | 0/3 | 835.732 | 772.770 | -
best / best / poor | 0/3 | 782.155 | 812.060 | -
best / joint_best / joint_best | 0/3 | 782.248 | 812.060 | -
best / joint_poor / joint_poor | 0/3 | 803.748 | 792.884 | -
best / off / best | 3/3 | 823.493 | 817.669 | 0.625
best / off / off | 3/3 | 876.880 | 772.770 | 0.587
best / off / poor | 3/3 | 833.203 | 812.810 | 0.620
best / poor / best | 0/3 | 797.075 | 817.669 | -
best / poor / off | 0/3 | 837.584 | 772.770 | -
best / poor / poor | 0/3 | 781.329 | 812.060 | -
off / best / best | 0/3 | 473.032 | 803.544 | -
off / best / off | 0/3 | 507.514 | 762.895 | -
off / best / poor | 0/3 | 454.000 | 802.185 | -
off / off / best | 3/3 | 509.114 | 803.544 | 1.018
off / off / off | 3/3 | 518.512 | 762.895 | 1.000
off / off / poor | 3/3 | 513.427 | 802.935 | 1.010
off / poor / best | 0/3 | 473.621 | 803.544 | -
off / poor / off | 0/3 | 673.850 | 762.895 | -
off / poor / poor | 0/3 | 453.758 | 802.185 | -
poor / best / best | 0/3 | 799.961 | 817.669 | -
poor / best / off | 0/3 | 841.431 | 772.770 | -
poor / best / poor | 0/3 | 781.910 | 812.060 | -
poor / joint_best / joint_best | 0/3 | 786.021 | 812.060 | -
poor / joint_poor / joint_poor | 0/3 | 808.050 | 792.884 | -
poor / off / best | 3/3 | 826.008 | 817.669 | 0.625
poor / off / off | 3/3 | 882.270 | 772.770 | 0.585
poor / off / poor | 3/3 | 836.641 | 812.810 | 0.616
poor / poor / best | 0/3 | 799.895 | 817.669 | -
poor / poor / off | 0/3 | 844.226 | 772.770 | -
poor / poor / poor | 0/3 | 789.181 | 812.060 | -

Batch 1, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 400.528 | 816.024 | -
best / best / off | 0/3 | 524.097 | 775.179 | -
best / best / poor | 0/3 | 390.319 | 856.727 | -
best / joint_best / joint_best | 0/3 | 389.963 | 856.727 | -
best / joint_poor / joint_poor | 0/3 | 400.845 | 816.024 | -
best / off / best | 3/3 | 419.219 | 825.665 | 1.108
best / off / off | 3/3 | 541.377 | 775.179 | 0.862
best / off / poor | 3/3 | 418.617 | 856.733 | 1.110
best / poor / best | 0/3 | 399.819 | 816.024 | -
best / poor / off | 0/3 | 757.105 | 775.179 | -
best / poor / poor | 0/3 | 389.409 | 856.727 | -
off / best / best | 0/3 | 237.412 | 807.547 | -
off / best / off | 0/3 | 447.210 | 765.963 | -
off / best / poor | 0/3 | 226.317 | 847.413 | -
off / off / best | 3/3 | 257.489 | 814.375 | 1.804
off / off / off | 3/3 | 467.220 | 765.963 | 1.000
off / off / poor | 3/3 | 257.825 | 846.537 | 1.802
off / poor / best | 0/3 | 237.184 | 807.547 | -
off / poor / off | 0/3 | 679.123 | 765.963 | -
off / poor / poor | 0/3 | 226.490 | 847.413 | -
poor / best / best | 0/3 | 402.039 | 816.024 | -
poor / best / off | 0/3 | 524.130 | 775.179 | -
poor / best / poor | 0/3 | 392.373 | 856.727 | -
poor / joint_best / joint_best | 0/3 | 390.737 | 856.727 | -
poor / joint_poor / joint_poor | 0/3 | 401.636 | 816.024 | -
poor / off / best | 3/3 | 418.285 | 825.665 | 1.111
poor / off / off | 3/3 | 541.259 | 775.179 | 0.862
poor / off / poor | 3/3 | 420.382 | 856.733 | 1.107
poor / poor / best | 0/3 | 402.405 | 816.024 | -
poor / poor / off | 0/3 | 757.094 | 775.179 | -
poor / poor / poor | 0/3 | 390.815 | 856.727 | -

Batch 1, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 802.500 | 816.446 | -
best / best / off | 0/3 | 1064.786 | 775.460 | -
best / best / poor | 0/3 | 796.273 | 818.053 | -
best / joint_best / joint_best | 0/3 | 778.158 | 856.727 | -
best / joint_poor / joint_poor | 0/3 | 796.947 | 818.053 | -
best / off / best | 3/3 | 834.224 | 826.071 | 1.139
best / off / off | 3/3 | 1101.062 | 775.460 | 0.866
best / off / poor | 3/3 | 831.314 | 828.143 | 1.139
best / poor / best | 0/3 | 797.795 | 816.446 | -
best / poor / off | 0/3 | 1546.334 | 775.460 | -
best / poor / poor | 0/3 | 801.865 | 818.053 | -
off / best / best | 0/3 | 470.342 | 807.734 | -
off / best / off | 0/3 | 910.125 | 766.151 | -
off / best / poor | 0/3 | 446.607 | 847.413 | -
off / off / best | 3/3 | 508.670 | 814.422 | 1.855
off / off / off | 3/3 | 953.156 | 766.151 | 1.000
off / off / poor | 3/3 | 507.159 | 846.537 | 1.861
off / poor / best | 0/3 | 469.858 | 807.734 | -
off / poor / off | 0/3 | 1391.284 | 766.151 | -
off / poor / poor | 0/3 | 446.506 | 847.413 | -
poor / best / best | 0/3 | 799.116 | 816.446 | -
poor / best / off | 0/3 | 1064.871 | 775.460 | -
poor / best / poor | 0/3 | 775.326 | 856.727 | -
poor / joint_best / joint_best | 0/3 | 776.378 | 856.727 | -
poor / joint_poor / joint_poor | 0/3 | 796.836 | 818.053 | -
poor / off / best | 3/3 | 830.513 | 826.071 | 1.136
poor / off / off | 3/3 | 1100.949 | 775.460 | 0.866
poor / off / poor | 3/3 | 830.758 | 856.733 | 1.142
poor / poor / best | 0/3 | 798.692 | 816.446 | -
poor / poor / off | 0/3 | 1546.290 | 775.460 | -
poor / poor / poor | 0/3 | 776.492 | 856.727 | -

Batch 4, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 432.814 | 913.333 | -
best / best / off | 0/3 | 420.228 | 769.537 | -
best / best / poor | 0/3 | 424.426 | 785.480 | -
best / joint_best / joint_best | 0/3 | 425.070 | 785.480 | -
best / joint_poor / joint_poor | 0/3 | 433.371 | 913.333 | -
best / off / best | 3/3 | 445.964 | 913.333 | 0.591
best / off / off | 3/3 | 445.989 | 769.537 | 0.592
best / off / poor | 3/3 | 450.732 | 785.480 | 0.587
best / poor / best | 0/3 | 432.496 | 913.333 | -
best / poor / off | 0/3 | 419.992 | 769.537 | -
best / poor / poor | 0/3 | 424.719 | 785.480 | -
off / best / best | 0/3 | 253.202 | 902.458 | -
off / best / off | 0/3 | 234.821 | 759.662 | -
off / best / poor | 0/3 | 245.090 | 775.605 | -
off / off / best | 0/3 | 271.135 | 902.458 | -
off / off / off | 3/3 | 264.840 | 759.662 | 1.000
off / off / poor | 0/3 | 274.400 | 775.605 | -
off / poor / best | 0/3 | 253.260 | 902.458 | -
off / poor / off | 0/3 | 235.110 | 759.662 | -
off / poor / poor | 0/3 | 244.751 | 775.605 | -
poor / best / best | 0/3 | 432.426 | 777.193 | -
poor / best / off | 0/3 | 420.603 | 769.537 | -
poor / best / poor | 0/3 | 426.198 | 785.480 | -
poor / joint_best / joint_best | 0/3 | 426.032 | 785.480 | -
poor / joint_poor / joint_poor | 0/3 | 435.084 | 913.333 | -
poor / off / best | 2/3 | 450.620 | 777.193 | -
poor / off / off | 3/3 | 447.548 | 769.537 | 0.588
poor / off / poor | 2/3 | 452.409 | 785.480 | -
poor / poor / best | 0/3 | 432.447 | 777.193 | -
poor / poor / off | 0/3 | 422.057 | 769.537 | -
poor / poor / poor | 0/3 | 425.754 | 785.480 | -

Batch 4, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 862.235 | 781.694 | -
best / best / off | 0/3 | 838.287 | 771.906 | -
best / best / poor | 0/3 | 844.633 | 794.482 | -
best / joint_best / joint_best | 0/3 | 844.521 | 794.482 | -
best / joint_poor / joint_poor | 0/3 | 861.153 | 913.334 | -
best / off / best | 0/3 | 888.782 | 781.694 | -
best / off / off | 3/3 | 894.038 | 771.906 | 0.598
best / off / poor | 0/3 | 895.165 | 794.482 | -
best / poor / best | 0/3 | 862.347 | 781.694 | -
best / poor / off | 0/3 | 839.750 | 771.906 | -
best / poor / poor | 0/3 | 844.091 | 794.482 | -
off / best / best | 0/3 | 503.734 | 902.459 | -
off / best / off | 0/3 | 474.184 | 762.031 | -
off / best / poor | 0/3 | 487.856 | 784.607 | -
off / off / best | 0/3 | 541.127 | 902.459 | -
off / off / off | 3/3 | 533.447 | 762.031 | 1.000
off / off / poor | 0/3 | 546.593 | 784.607 | -
off / poor / best | 0/3 | 504.076 | 902.459 | -
off / poor / off | 0/3 | 473.585 | 762.031 | -
off / poor / poor | 0/3 | 488.137 | 784.607 | -
poor / best / best | 0/3 | 860.968 | 781.694 | -
poor / best / off | 0/3 | 840.237 | 771.906 | -
poor / best / poor | 0/3 | 844.736 | 794.482 | -
poor / joint_best / joint_best | 0/3 | 847.933 | 794.482 | -
poor / joint_poor / joint_poor | 0/3 | 864.337 | 781.694 | -
poor / off / best | 2/3 | 890.121 | 781.694 | -
poor / off / off | 3/3 | 901.782 | 771.906 | 0.594
poor / off / poor | 2/3 | 897.255 | 794.482 | -
poor / poor / best | 0/3 | 864.276 | 781.694 | -
poor / poor / off | 0/3 | 841.280 | 771.906 | -
poor / poor / poor | 0/3 | 848.739 | 794.482 | -

Batch 4, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 432.918 | 915.621 | -
best / best / off | 0/3 | 429.843 | 772.351 | -
best / best / poor | 0/3 | 425.155 | 813.051 | -
best / joint_best / joint_best | 0/3 | 426.760 | 813.051 | -
best / joint_poor / joint_poor | 0/3 | 432.829 | 915.621 | -
best / off / best | 3/3 | 447.385 | 915.621 | 0.611
best / off / off | 3/3 | 460.036 | 772.351 | 0.596
best / off / poor | 3/3 | 452.127 | 813.051 | 0.604
best / poor / best | 0/3 | 432.230 | 915.621 | -
best / poor / off | 0/3 | 430.899 | 772.351 | -
best / poor / poor | 0/3 | 426.940 | 813.051 | -
off / best / best | 0/3 | 255.676 | 905.996 | -
off / best / off | 0/3 | 243.679 | 762.476 | -
off / best / poor | 0/3 | 248.540 | 803.176 | -
off / off / best | 3/3 | 270.930 | 905.996 | 1.010
off / off / off | 3/3 | 273.411 | 762.476 | 1.000
off / off / poor | 3/3 | 277.586 | 803.176 | 0.985
off / poor / best | 0/3 | 255.614 | 905.996 | -
off / poor / off | 0/3 | 243.831 | 762.476 | -
off / poor / poor | 0/3 | 248.307 | 803.176 | -
poor / best / best | 0/3 | 433.536 | 915.621 | -
poor / best / off | 0/3 | 431.816 | 772.351 | -
poor / best / poor | 0/3 | 430.892 | 813.051 | -
poor / joint_best / joint_best | 0/3 | 430.586 | 813.051 | -
poor / joint_poor / joint_poor | 0/3 | 437.187 | 915.621 | -
poor / off / best | 1/3 | 451.997 | 915.621 | -
poor / off / off | 3/3 | 460.442 | 772.351 | 0.594
poor / off / poor | 1/3 | 456.036 | 813.051 | -
poor / poor / best | 0/3 | 434.406 | 915.621 | -
poor / poor / off | 0/3 | 433.280 | 772.351 | -
poor / poor / poor | 0/3 | 427.882 | 813.051 | -

Batch 4, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 857.904 | 809.337 | -
best / best / off | 0/3 | 857.738 | 772.923 | -
best / best / poor | 0/3 | 841.712 | 836.055 | -
best / joint_best / joint_best | 0/3 | 842.640 | 836.055 | -
best / joint_poor / joint_poor | 0/3 | 859.909 | 915.622 | -
best / off / best | 3/3 | 888.499 | 809.337 | 0.615
best / off / off | 3/3 | 912.027 | 772.923 | 0.598
best / off / poor | 3/3 | 896.676 | 836.055 | 0.610
best / poor / best | 0/3 | 858.678 | 809.337 | -
best / poor / off | 0/3 | 857.881 | 772.923 | -
best / poor / poor | 0/3 | 843.042 | 836.055 | -
off / best / best | 0/3 | 504.309 | 800.349 | -
off / best / off | 0/3 | 485.760 | 763.048 | -
off / best / poor | 0/3 | 487.686 | 824.163 | -
off / off / best | 2/3 | 539.099 | 800.349 | -
off / off / off | 3/3 | 546.307 | 763.048 | 1.000
off / off / poor | 2/3 | 547.321 | 824.163 | -
off / poor / best | 0/3 | 504.011 | 800.349 | -
off / poor / off | 0/3 | 487.168 | 763.048 | -
off / poor / poor | 0/3 | 488.189 | 824.163 | -
poor / best / best | 0/3 | 859.925 | 809.337 | -
poor / best / off | 0/3 | 860.166 | 772.923 | -
poor / best / poor | 0/3 | 844.492 | 836.055 | -
poor / joint_best / joint_best | 0/3 | 846.573 | 836.055 | -
poor / joint_poor / joint_poor | 0/3 | 863.506 | 915.622 | -
poor / off / best | 2/3 | 890.673 | 809.337 | -
poor / off / off | 3/3 | 916.661 | 772.923 | 0.595
poor / off / poor | 2/3 | 898.958 | 836.055 | -
poor / poor / best | 0/3 | 861.096 | 809.337 | -
poor / poor / off | 0/3 | 858.603 | 772.923 | -
poor / poor / poor | 0/3 | 845.875 | 836.055 | -

Batch 4, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 432.326 | 872.039 | -
best / best / off | 0/3 | 732.939 | 801.825 | -
best / best / poor | 0/3 | 424.617 | 949.074 | -
best / joint_best / joint_best | 0/3 | 424.006 | 949.074 | -
best / joint_poor / joint_poor | 0/3 | 431.997 | 938.883 | -
best / off / best | 3/3 | 445.981 | 898.129 | 1.818
best / off / off | 3/3 | 953.372 | 813.722 | 0.850
best / off / poor | 3/3 | 449.610 | 949.074 | 1.803
best / poor / best | 0/3 | 432.617 | 872.039 | -
best / poor / off | 0/3 | 813.757 | 801.825 | -
best / poor / poor | 0/3 | 425.026 | 949.074 | -
off / best / best | 0/3 | 256.573 | 928.383 | -
off / best / off | 0/3 | 590.652 | 791.313 | -
off / best / poor | 0/3 | 248.013 | 938.580 | -
off / off / best | 3/3 | 272.221 | 955.008 | 2.978
off / off / off | 3/3 | 810.618 | 801.583 | 1.000
off / off / poor | 3/3 | 276.396 | 938.580 | 2.933
off / poor / best | 0/3 | 256.496 | 928.383 | -
off / poor / off | 0/3 | 668.631 | 791.313 | -
off / poor / poor | 0/3 | 247.847 | 938.580 | -
poor / best / best | 0/3 | 433.707 | 938.883 | -
poor / best / off | 0/3 | 732.972 | 801.825 | -
poor / best / poor | 0/3 | 426.436 | 949.074 | -
poor / joint_best / joint_best | 0/3 | 427.587 | 949.074 | -
poor / joint_poor / joint_poor | 0/3 | 433.579 | 938.883 | -
poor / off / best | 3/3 | 447.725 | 965.883 | 1.811
poor / off / off | 3/3 | 952.930 | 813.722 | 0.851
poor / off / poor | 3/3 | 449.233 | 949.074 | 1.805
poor / poor / best | 0/3 | 432.515 | 938.883 | -
poor / poor / off | 0/3 | 813.691 | 801.825 | -
poor / poor / poor | 0/3 | 423.644 | 949.074 | -

Batch 4, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 862.009 | 938.884 | -
best / best / off | 0/3 | 1506.395 | 806.729 | -
best / best / poor | 0/3 | 863.507 | 875.743 | -
best / joint_best / joint_best | 0/3 | 841.838 | 949.075 | -
best / joint_poor / joint_poor | 0/3 | 861.825 | 875.743 | -
best / off / best | 3/3 | 887.454 | 965.884 | 1.891
best / off / off | 3/3 | 1967.956 | 823.833 | 0.853
best / off / poor | 3/3 | 887.758 | 903.636 | 1.890
best / poor / best | 0/3 | 860.653 | 938.884 | -
best / poor / off | 0/3 | 1672.961 | 806.729 | -
best / poor / poor | 0/3 | 861.569 | 875.743 | -
off / best / best | 0/3 | 507.211 | 928.384 | -
off / best / off | 0/3 | 1213.644 | 796.592 | -
off / best / poor | 0/3 | 486.796 | 938.581 | -
off / off / best | 3/3 | 539.817 | 955.009 | 3.109
off / off / off | 3/3 | 1678.255 | 813.287 | 1.000
off / off / poor | 3/3 | 546.067 | 938.581 | 3.073
off / poor / best | 0/3 | 507.388 | 928.384 | -
off / poor / off | 0/3 | 1380.362 | 796.592 | -
off / poor / poor | 0/3 | 486.971 | 938.581 | -
poor / best / best | 0/3 | 863.897 | 938.884 | -
poor / best / off | 0/3 | 1507.480 | 806.729 | -
poor / best / poor | 0/3 | 849.830 | 949.075 | -
poor / joint_best / joint_best | 0/3 | 847.700 | 949.075 | -
poor / joint_poor / joint_poor | 0/3 | 860.442 | 938.884 | -
poor / off / best | 2/3 | 891.780 | 965.884 | -
poor / off / off | 3/3 | 1968.488 | 823.833 | 0.853
poor / off / poor | 2/3 | 893.665 | 949.075 | -
poor / poor / best | 0/3 | 863.759 | 938.884 | -
poor / poor / off | 0/3 | 1673.667 | 806.729 | -
poor / poor / poor | 0/3 | 845.100 | 949.075 | -

Batch 4, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 442.294 | 1004.917 | -
best / best / off | 0/3 | 1299.173 | 876.899 | -
best / best / poor | 0/3 | 435.276 | 1086.604 | -
best / joint_best / joint_best | 0/3 | 436.098 | 1086.604 | -
best / joint_poor / joint_poor | 0/3 | 449.353 | 1017.659 | -
best / off / best | 3/3 | 468.777 | 1175.280 | 3.558
best / off / off | 3/3 | 1909.566 | 992.710 | 0.874
best / off / poor | 3/3 | 472.145 | 1149.784 | 3.532
best / poor / best | 0/3 | 449.551 | 1004.917 | -
best / poor / off | 0/3 | 1556.286 | 876.899 | -
best / poor / poor | 0/3 | 443.478 | 1086.604 | -
off / best / best | 0/3 | 262.316 | 992.667 | -
off / best / off | 0/3 | 1060.804 | 867.410 | -
off / best / poor | 0/3 | 255.406 | 1075.484 | -
off / off / best | 3/3 | 291.803 | 1165.280 | 5.716
off / off / off | 3/3 | 1668.794 | 983.494 | 1.000
off / off / poor | 3/3 | 296.652 | 1139.909 | 5.622
off / poor / best | 0/3 | 269.845 | 992.667 | -
off / poor / off | 0/3 | 1319.748 | 867.410 | -
off / poor / poor | 0/3 | 263.244 | 1075.484 | -
poor / best / best | 0/3 | 443.099 | 1017.659 | -
poor / best / off | 0/3 | 1299.777 | 876.899 | -
poor / best / poor | 0/3 | 434.819 | 1086.604 | -
poor / joint_best / joint_best | 0/3 | 435.557 | 1086.604 | -
poor / joint_poor / joint_poor | 0/3 | 449.477 | 1017.659 | -
poor / off / best | 3/3 | 471.259 | 1188.659 | 3.539
poor / off / off | 3/3 | 1908.942 | 992.710 | 0.874
poor / off / poor | 3/3 | 472.371 | 1149.784 | 3.561
poor / poor / best | 0/3 | 449.990 | 1017.659 | -
poor / poor / off | 0/3 | 1556.533 | 876.899 | -
poor / poor / poor | 0/3 | 443.643 | 1086.604 | -

Batch 4, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 872.239 | 1017.660 | -
best / best / off | 0/3 | 2654.218 | 884.100 | -
best / best / poor | 0/3 | 853.725 | 1086.604 | -
best / joint_best / joint_best | 0/3 | 853.972 | 1086.604 | -
best / joint_poor / joint_poor | 0/3 | 876.845 | 1017.660 | -
best / off / best | 3/3 | 904.629 | 1188.660 | 3.786
best / off / off | 3/3 | 3906.104 | 1013.078 | 0.876
best / off / poor | 3/3 | 912.808 | 1149.785 | 3.747
best / poor / best | 0/3 | 876.638 | 1017.660 | -
best / poor / off | 0/3 | 3192.465 | 884.100 | -
best / poor / poor | 0/3 | 862.039 | 1086.604 | -
off / best / best | 0/3 | 514.936 | 1006.160 | -
off / best / off | 0/3 | 2165.396 | 874.791 | -
off / best / poor | 0/3 | 495.431 | 1075.485 | -
off / off / best | 3/3 | 560.972 | 1179.410 | 6.096
off / off / off | 3/3 | 3420.243 | 1003.768 | 1.000
off / off / poor | 3/3 | 565.419 | 1139.910 | 6.048
off / poor / best | 0/3 | 522.011 | 1006.160 | -
off / poor / off | 0/3 | 2704.509 | 874.791 | -
off / poor / poor | 0/3 | 502.962 | 1075.485 | -
poor / best / best | 0/3 | 870.410 | 1011.590 | -
poor / best / off | 0/3 | 2651.116 | 884.100 | -
poor / best / poor | 0/3 | 853.138 | 1086.604 | -
poor / joint_best / joint_best | 0/3 | 849.117 | 1086.604 | -
poor / joint_poor / joint_poor | 0/3 | 877.675 | 1011.590 | -
poor / off / best | 2/3 | 909.319 | 1181.436 | -
poor / off / off | 3/3 | 3907.765 | 1013.078 | 0.876
poor / off / poor | 2/3 | 917.042 | 1149.785 | -
poor / poor / best | 0/3 | 881.548 | 1011.590 | -
poor / poor / off | 0/3 | 3193.286 | 884.100 | -
poor / poor / poor | 0/3 | 857.918 | 1086.604 | -

Batch 8, prompt 32, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 424.329 | 1057.859 | -
best / best / off | 0/3 | 416.899 | 772.971 | -
best / best / poor | 0/3 | 420.636 | 804.242 | -
best / joint_best / joint_best | 0/3 | 421.208 | 804.242 | -
best / joint_poor / joint_poor | 0/3 | 426.819 | 787.578 | -
best / off / best | 1/3 | 440.572 | 1057.859 | -
best / off / off | 3/3 | 444.548 | 772.971 | 0.607
best / off / poor | 1/3 | 448.361 | 804.242 | -
best / poor / best | 0/3 | 425.523 | 1057.859 | -
best / poor / off | 0/3 | 417.404 | 772.971 | -
best / poor / poor | 0/3 | 421.226 | 804.242 | -
off / best / best | 0/3 | 251.536 | 1047.984 | -
off / best / off | 0/3 | 238.236 | 763.096 | -
off / best / poor | 0/3 | 244.434 | 794.367 | -
off / off / best | 2/3 | 266.917 | 1047.984 | -
off / off / off | 3/3 | 269.312 | 763.096 | 1.000
off / off / poor | 2/3 | 273.348 | 794.367 | -
off / poor / best | 0/3 | 250.147 | 1047.984 | -
off / poor / off | 0/3 | 238.471 | 763.096 | -
off / poor / poor | 0/3 | 244.715 | 794.367 | -
poor / best / best | 0/3 | 426.043 | 1057.859 | -
poor / best / off | 0/3 | 417.260 | 772.971 | -
poor / best / poor | 0/3 | 421.951 | 804.242 | -
poor / joint_best / joint_best | 0/3 | 421.573 | 804.242 | -
poor / joint_poor / joint_poor | 0/3 | 427.082 | 787.578 | -
poor / off / best | 2/3 | 440.499 | 1057.859 | -
poor / off / off | 3/3 | 443.211 | 772.971 | 0.603
poor / off / poor | 2/3 | 448.714 | 804.242 | -
poor / poor / best | 0/3 | 426.308 | 1057.859 | -
poor / poor / off | 0/3 | 417.453 | 772.971 | -
poor / poor / poor | 0/3 | 421.252 | 804.242 | -

Batch 8, prompt 32, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 844.936 | 808.201 | -
best / best / off | 0/3 | 835.233 | 773.772 | -
best / best / poor | 0/3 | 835.537 | 836.020 | -
best / joint_best / joint_best | 0/3 | 834.889 | 836.020 | -
best / joint_poor / joint_poor | 0/3 | 846.988 | 1057.861 | -
best / off / best | 1/3 | 874.916 | 808.201 | -
best / off / off | 3/3 | 890.510 | 773.772 | 0.602
best / off / poor | 1/3 | 888.854 | 836.020 | -
best / poor / best | 0/3 | 844.149 | 808.201 | -
best / poor / off | 0/3 | 839.603 | 773.772 | -
best / poor / poor | 0/3 | 835.661 | 836.020 | -
off / best / best | 0/3 | 497.496 | 796.916 | -
off / best / off | 0/3 | 475.212 | 763.897 | -
off / best / poor | 0/3 | 481.164 | 824.254 | -
off / off / best | 1/3 | 529.466 | 796.916 | -
off / off / off | 3/3 | 535.340 | 763.897 | 1.000
off / off / poor | 1/3 | 540.218 | 824.254 | -
off / poor / best | 0/3 | 496.419 | 796.916 | -
off / poor / off | 0/3 | 474.996 | 763.897 | -
off / poor / poor | 0/3 | 481.616 | 824.254 | -
poor / best / best | 0/3 | 845.039 | 808.201 | -
poor / best / off | 0/3 | 837.179 | 773.772 | -
poor / best / poor | 0/3 | 837.091 | 836.020 | -
poor / joint_best / joint_best | 0/3 | 835.435 | 836.020 | -
poor / joint_poor / joint_poor | 0/3 | 844.505 | 1057.861 | -
poor / off / best | 0/3 | 873.926 | 808.201 | -
poor / off / off | 3/3 | 889.728 | 773.772 | 0.602
poor / off / poor | 0/3 | 889.958 | 836.020 | -
poor / poor / best | 0/3 | 846.772 | 808.201 | -
poor / poor / off | 0/3 | 836.941 | 773.772 | -
poor / poor / poor | 0/3 | 838.027 | 836.020 | -

Batch 8, prompt 128, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 426.622 | 822.867 | -
best / best / off | 0/3 | 426.003 | 776.974 | -
best / best / poor | 0/3 | 416.883 | 866.922 | -
best / joint_best / joint_best | 0/3 | 417.907 | 866.922 | -
best / joint_poor / joint_poor | 0/3 | 426.512 | 822.867 | -
best / off / best | 3/3 | 445.890 | 821.742 | 0.794
best / off / off | 3/3 | 454.277 | 776.974 | 0.784
best / off / poor | 3/3 | 444.777 | 866.922 | 0.796
best / poor / best | 0/3 | 426.368 | 822.867 | -
best / poor / off | 0/3 | 427.762 | 776.974 | -
best / poor / poor | 0/3 | 416.806 | 866.922 | -
off / best / best | 0/3 | 250.468 | 812.766 | -
off / best / off | 0/3 | 321.329 | 767.099 | -
off / best / poor | 0/3 | 240.484 | 856.309 | -
off / off / best | 2/3 | 267.703 | 815.004 | -
off / off / off | 3/3 | 356.299 | 767.099 | 1.000
off / off / poor | 2/3 | 270.152 | 856.309 | -
off / poor / best | 0/3 | 251.333 | 812.766 | -
off / poor / off | 0/3 | 330.633 | 767.099 | -
off / poor / poor | 0/3 | 240.457 | 856.309 | -
poor / best / best | 0/3 | 427.160 | 1063.152 | -
poor / best / off | 0/3 | 424.413 | 776.974 | -
poor / best / poor | 0/3 | 426.912 | 822.867 | -
poor / joint_best / joint_best | 0/3 | 415.992 | 866.922 | -
poor / joint_poor / joint_poor | 0/3 | 427.082 | 822.867 | -
poor / off / best | 3/3 | 443.037 | 1063.152 | 0.804
poor / off / off | 3/3 | 455.136 | 776.974 | 0.783
poor / off / poor | 3/3 | 442.099 | 821.742 | 0.806
poor / poor / best | 0/3 | 427.999 | 1063.152 | -
poor / poor / off | 0/3 | 426.723 | 776.974 | -
poor / poor / poor | 0/3 | 426.443 | 822.867 | -

Batch 8, prompt 128, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 848.347 | 1063.154 | -
best / best / off | 0/3 | 907.307 | 778.571 | -
best / best / poor | 0/3 | 845.793 | 832.400 | -
best / joint_best / joint_best | 0/3 | 826.816 | 882.451 | -
best / joint_poor / joint_poor | 0/3 | 850.135 | 1063.154 | -
best / off / best | 1/3 | 876.206 | 1063.154 | -
best / off / off | 3/3 | 988.434 | 778.571 | 0.798
best / off / poor | 1/3 | 880.784 | 830.947 | -
best / poor / best | 0/3 | 849.922 | 1063.154 | -
best / poor / off | 0/3 | 925.740 | 778.571 | -
best / poor / poor | 0/3 | 849.736 | 832.400 | -
off / best / best | 0/3 | 497.149 | 1053.279 | -
off / best / off | 0/3 | 706.348 | 768.696 | -
off / best / poor | 0/3 | 475.039 | 872.225 | -
off / off / best | 0/3 | 532.515 | 1053.279 | -
off / off / off | 3/3 | 789.217 | 768.696 | 1.000
off / off / poor | 0/3 | 534.403 | 872.225 | -
off / poor / best | 0/3 | 496.228 | 1053.279 | -
off / poor / off | 0/3 | 731.788 | 768.696 | -
off / poor / poor | 0/3 | 475.332 | 872.225 | -
poor / best / best | 0/3 | 849.583 | 1063.154 | -
poor / best / off | 0/3 | 908.308 | 778.571 | -
poor / best / poor | 0/3 | 827.224 | 882.451 | -
poor / joint_best / joint_best | 0/3 | 826.475 | 882.451 | -
poor / joint_poor / joint_poor | 0/3 | 849.585 | 1063.154 | -
poor / off / best | 0/3 | 880.858 | 1063.154 | -
poor / off / off | 3/3 | 987.250 | 778.571 | 0.798
poor / off / poor | 0/3 | 879.497 | 882.451 | -
poor / poor / best | 0/3 | 848.748 | 1063.154 | -
poor / poor / off | 0/3 | 926.656 | 778.571 | -
poor / poor / poor | 0/3 | 826.460 | 882.451 | -

Batch 8, prompt 512, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 439.454 | 1182.298 | -
best / best / off | 0/3 | 1357.193 | 906.087 | -
best / best / poor | 0/3 | 432.509 | 1130.442 | -
best / joint_best / joint_best | 0/3 | 433.918 | 1130.442 | -
best / joint_poor / joint_poor | 0/3 | 443.373 | 1046.541 | -
best / off / best | 3/3 | 460.510 | 1235.298 | 3.378
best / off / off | 3/3 | 1828.185 | 929.631 | 0.847
best / off / poor | 3/3 | 466.777 | 1130.061 | 3.334
best / poor / best | 0/3 | 442.761 | 1182.298 | -
best / poor / off | 0/3 | 1487.297 | 906.087 | -
best / poor / poor | 0/3 | 436.965 | 1130.442 | -
off / best / best | 0/3 | 260.234 | 1036.939 | -
off / best / off | 0/3 | 1085.760 | 896.212 | -
off / best / poor | 0/3 | 251.431 | 1119.579 | -
off / off / best | 2/3 | 283.531 | 1091.052 | -
off / off / off | 3/3 | 1552.958 | 919.119 | 1.000
off / off / poor | 2/3 | 288.637 | 1119.197 | -
off / poor / best | 0/3 | 263.741 | 1036.939 | -
off / poor / off | 0/3 | 1213.251 | 896.212 | -
off / poor / poor | 0/3 | 255.051 | 1119.579 | -
poor / best / best | 0/3 | 439.883 | 1182.298 | -
poor / best / off | 0/3 | 1357.306 | 906.087 | -
poor / best / poor | 0/3 | 433.490 | 1130.442 | -
poor / joint_best / joint_best | 0/3 | 434.014 | 1130.442 | -
poor / joint_poor / joint_poor | 0/3 | 443.499 | 1046.541 | -
poor / off / best | 2/3 | 461.307 | 1235.298 | -
poor / off / off | 3/3 | 1829.074 | 929.631 | 0.848
poor / off / poor | 2/3 | 466.793 | 1130.061 | -
poor / poor / best | 0/3 | 443.658 | 1182.298 | -
poor / poor / off | 0/3 | 1486.951 | 906.087 | -
poor / poor / poor | 0/3 | 436.403 | 1130.442 | -

Batch 8, prompt 512, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 862.341 | 1182.300 | -
best / best / off | 0/3 | 2796.315 | 918.560 | -
best / best / poor | 0/3 | 846.379 | 1130.444 | -
best / joint_best / joint_best | 0/3 | 844.544 | 1130.444 | -
best / joint_poor / joint_poor | 0/3 | 864.369 | 1055.281 | -
best / off / best | 3/3 | 897.768 | 1235.300 | 3.599
best / off / off | 3/3 | 3796.699 | 953.857 | 0.851
best / off / poor | 3/3 | 903.820 | 1130.062 | 3.575
best / poor / best | 0/3 | 866.178 | 1182.300 | -
best / poor / off | 0/3 | 3079.748 | 918.560 | -
best / poor / poor | 0/3 | 849.988 | 1130.444 | -
off / best / best | 0/3 | 504.230 | 1045.667 | -
off / best / off | 0/3 | 2240.109 | 908.685 | -
off / best / poor | 0/3 | 486.702 | 1119.581 | -
off / off / best | 3/3 | 548.981 | 1100.500 | 5.881
off / off / off | 3/3 | 3228.745 | 943.721 | 1.000
off / off / poor | 3/3 | 555.113 | 1119.199 | 5.816
off / poor / best | 0/3 | 508.727 | 1045.667 | -
off / poor / off | 0/3 | 2519.035 | 908.685 | -
off / poor / poor | 0/3 | 491.013 | 1119.581 | -
poor / best / best | 0/3 | 865.348 | 1055.281 | -
poor / best / off | 0/3 | 2797.515 | 918.560 | -
poor / best / poor | 0/3 | 845.359 | 1130.444 | -
poor / joint_best / joint_best | 0/3 | 847.905 | 1130.444 | -
poor / joint_poor / joint_poor | 0/3 | 864.352 | 1055.281 | -
poor / off / best | 2/3 | 902.819 | 1109.281 | -
poor / off / off | 3/3 | 3796.426 | 953.857 | 0.851
poor / off / poor | 2/3 | 904.477 | 1130.062 | -
poor / poor / best | 0/3 | 867.504 | 1055.281 | -
poor / poor / off | 0/3 | 3078.754 | 918.560 | -
poor / poor / poor | 0/3 | 848.522 | 1130.444 | -

Batch 8, prompt 896, output 32
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 471.138 | 1331.223 | -
best / best / off | 0/3 | 2392.409 | 1056.994 | -
best / best / poor | 0/3 | 464.456 | 1422.723 | -
best / joint_best / joint_best | 0/3 | 468.261 | 1304.262 | -
best / joint_poor / joint_poor | 0/3 | 482.474 | 1331.223 | -
best / off / best | 3/3 | 513.596 | 1680.723 | 6.340
best / off / off | 3/3 | 3713.453 | 1289.499 | 0.877
best / off / poor | 3/3 | 520.493 | 1603.223 | 6.256
best / poor / best | 0/3 | 482.368 | 1331.223 | -
best / poor / off | 0/3 | 2815.053 | 1056.994 | -
best / poor / poor | 0/3 | 476.029 | 1422.723 | -
off / best / best | 0/3 | 284.234 | 1322.598 | -
off / best / off | 0/3 | 1943.979 | 1047.504 | -
off / best / poor | 0/3 | 280.861 | 1413.098 | -
off / off / best | 3/3 | 327.788 | 1669.098 | 9.966
off / off / off | 3/3 | 3256.222 | 1280.283 | 1.000
off / off / poor | 3/3 | 337.358 | 1593.598 | 9.614
off / poor / best | 0/3 | 294.368 | 1322.598 | -
off / poor / off | 0/3 | 2357.612 | 1047.504 | -
off / poor / poor | 0/3 | 292.117 | 1413.098 | -
poor / best / best | 0/3 | 471.642 | 1331.223 | -
poor / best / off | 0/3 | 2393.065 | 1056.994 | -
poor / best / poor | 0/3 | 465.006 | 1422.723 | -
poor / joint_best / joint_best | 0/3 | 464.428 | 1422.723 | -
poor / joint_poor / joint_poor | 0/3 | 482.346 | 1331.223 | -
poor / off / best | 3/3 | 513.294 | 1680.723 | 6.344
poor / off / off | 3/3 | 3711.266 | 1289.499 | 0.877
poor / off / poor | 3/3 | 518.828 | 1603.223 | 6.297
poor / poor / best | 0/3 | 481.738 | 1331.223 | -
poor / poor / off | 0/3 | 2817.607 | 1056.994 | -
poor / poor / poor | 0/3 | 475.016 | 1422.723 | -

Batch 8, prompt 896, output 64
LoRA / Attention / Cache | pass/seeds | ms | peak MiB | paired speed ratio
best / best / best | 0/3 | 894.977 | 1313.467 | -
best / best / off | 0/3 | 4886.174 | 1068.287 | -
best / best / poor | 0/3 | 876.654 | 1422.725 | -
best / joint_best / joint_best | 0/3 | 877.307 | 1422.725 | -
best / joint_poor / joint_poor | 0/3 | 903.915 | 1313.467 | -
best / off / best | 3/3 | 948.639 | 1662.467 | 7.058
best / off / off | 3/3 | 7631.317 | 1326.815 | 0.877
best / off / poor | 3/3 | 956.063 | 1603.225 | 7.003
best / poor / best | 0/3 | 906.343 | 1313.467 | -
best / poor / off | 0/3 | 5756.370 | 1068.287 | -
best / poor / poor | 0/3 | 887.358 | 1422.725 | -
off / best / best | 0/3 | 530.724 | 1322.600 | -
off / best / off | 0/3 | 3956.516 | 1059.739 | -
off / best / poor | 0/3 | 514.980 | 1413.100 | -
off / off / best | 2/3 | 592.573 | 1669.100 | -
off / off / off | 3/3 | 6695.615 | 1318.267 | 1.000
off / off / poor | 2/3 | 600.899 | 1593.600 | -
off / poor / best | 0/3 | 542.292 | 1322.600 | -
off / poor / off | 0/3 | 4826.061 | 1059.739 | -
off / poor / poor | 0/3 | 526.408 | 1413.100 | -
poor / best / best | 0/3 | 894.149 | 1331.225 | -
poor / best / off | 0/3 | 4886.177 | 1068.287 | -
poor / best / poor | 0/3 | 874.778 | 1422.725 | -
poor / joint_best / joint_best | 0/3 | 875.857 | 1422.725 | -
poor / joint_poor / joint_poor | 0/3 | 905.313 | 1313.467 | -
poor / off / best | 3/3 | 949.730 | 1680.725 | 7.050
poor / off / off | 3/3 | 7636.534 | 1326.815 | 0.877
poor / off / poor | 3/3 | 957.299 | 1603.225 | 6.994
poor / poor / best | 0/3 | 905.933 | 1331.225 | -
poor / poor / off | 0/3 | 5764.820 | 1068.287 | -
poor / poor / poor | 0/3 | 887.192 | 1422.725 | -

## Source and provenance
Study: 20261116_e2e_ax_v1
Source and dataset hashes: ../SNAPSHOT_SHA256.json; search plans and matrix-plan hashes retain selection provenance.
Raw timings, numerical errors and dtype audits: calibration-*.json and confirmation-*.json.
Natural-task outputs: quality-*.json. Training and checkpoint hashes: training.json.
No test score is used to select configurations. Diagnostic results are retained.


## Measured sensitivity figures
![Measured sensitivity](core_sensitivity.png)
![Measured sensitivity](quality_cost.png)
![Measured sensitivity](lr_sensitivity.png)


================================================================================
# SMS spam FP32
================================================================================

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


================================================================================
# SMS spam FP16
================================================================================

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


================================================================================
# E2E optimization comparison, both precisions
================================================================================

# Optimization comparison: design and interpretation

Status: COMPLETE
Questions: How fast is each optimization with fixed defaults? How fast after individual tuning? Does carrying standalone settings into the combination work as well as selecting serving settings together?
Speedup = same-allocation baseline latency / case latency, paired by seed and workload. >1x is faster; <1x is slower. All 3 seeds and 7 measured repeats per seed must pass strict logits and complete greedy-token parity for a reported speedup.
Baseline = task-adapted full fine-tuning, eager attention, cache off. It is not untouched GPT-2. A second full-tuning baseline uses fixed default training settings for the matched untuned LoRA training comparison.
Untuned means an explicitly fixed nominal configuration, not the worst observed configuration. Defaults were fixed for this extension after earlier study work; this is not a prospective independent dataset replication.
LoRA selects training settings using validation NLL. Attention/cache select serving settings using calibration latency. Joint serving search is conditional on the selected LoRA checkpoint: it is not global joint optimization of LoRA rank/LR and serving latency.
Standalone attention/cache settings come from the full-tuning control. The transfer combination applies those exact settings to the Ax-selected LoRA model. Conditional individual settings are recalibrated separately on that LoRA model. Joint settings are the best observed pair on that same model.
All combinations are directly timed; individual speedups are never multiplied. This study uses LoRA during training and attention/cache during serving. Combined training speedup is the LoRA training comparison; no combined attention-training speedup is claimed.
Training quality, training update time, total trajectory time, inference latency and peak memory remain separate. Across-checkpoint speed ratios do not establish equal quality; natural held-out semantic metrics and validation NLL are shown alongside them.
Synthetic prompt lengths isolate serving workloads. Natural descriptions use at most 96 output tokens; synthetic timing ratios are not natural-description end-to-end timing measurements. Human fluency/fact audits remain unreviewed.
No speed ranking is a global optimality or statistical significance claim. Confirmation can reverse calibration rankings. Failed parity cells remain diagnostics. Timing repeats and three model seeds do not establish independent hardware replications.
Reproducibility: comparison_source/SHA256.json and COMPARISON_PROTOCOL.md record the separately frozen extension. The main source/data manifest remains SNAPSHOT_SHA256.json. Raw measurements and exact serving choices are in each precision comparison/ directory.
Fixed LoRA: {"batch": 4, "dropout": 0.0, "length": 256, "lr": 0.001, "method": "lora", "microbatch": 4, "rank": 4, "scale": 2.0, "targets": "attention", "weight_decay": 0.0}
Fixed attention: {"backend": "fa1", "bm": 16, "bn": 32, "cache_mode": "off", "warps": 4}; fixed cache: dynamic.

# FP32: individual and combined results

Coverage: {"default_training": 6, "expected_default_training": 6, "expected_measurements": 864, "expected_natural_quality": 36, "measurements": 864, "natural_quality": 36, "repetitions_ok": true, "status": "COMPLETE"}

Case                               | valid workloads | median paired speedup across workloads
baseline_untuned                   | 24/24           | 1.000x
baseline                           | 24/24           | 1.000x
lora_untuned                       | 24/24           | 0.952x
attention_untuned                  | 24/24           | 1.016x
cache_untuned                      | 24/24           | 3.974x
all_untuned                        | 24/24           | 3.262x
lora_tuned                         | 24/24           | 0.882x
attention_tuned                    | 24/24           | 1.045x
cache_tuned                        | 24/24           | 4.031x
all_individual                     | 24/24           | 2.712x
all_conditional                    | 24/24           | 2.696x
all_joint                          | 24/24           | 2.789x

Each workload is equally weighted in this descriptive median; partial workload coverage must not be presented as a general speedup.

Matched training costs: median across three paired model seeds
Fixed defaults: update-compute speedup 1.497x; trajectory speedup 1.474x; full/LoRA peak-memory ratio 1.593x
Selected configurations: update-compute speedup 1.274x; trajectory speedup 1.260x; full/LoRA peak-memory ratio 1.385x
Selected training comparisons change hyperparameters and update counts; fixed-default pairs hold those settings fixed. Training time excludes hyperparameter-search cost.

Does the combination need different settings?
Selected settings differ in 63/72 available seed/workload pairs.
Individual / joint latency ratio: 1.024x across 72 passing pairs (partial coverage is descriptive).
>1 favors the joint-selected pair; <1 favors carrying standalone settings over. The raw CSV preserves reversals and exact configurations. This is confirmation of calibration-selected pairs, not selection by confirmation timings.

Natural task quality at canonical serving settings: mean +/- sample SD across model seeds
Case                               | seeds | semantic exact | slot error | validation NLL
baseline_untuned                   | 3/3   | 0.2767 +/- 0.0729 | 0.1893 +/- 0.0271 | 1.8948 +/- 0.0442
baseline                           | 3/3   | 0.3983 +/- 0.0475 | 0.1292 +/- 0.0127 | 1.5175 +/- 0.0187
lora_untuned                       | 3/3   | 0.5917 +/- 0.1400 | 0.0784 +/- 0.0279 | 1.5200 +/- 0.0109
attention_untuned                  | 3/3   | 0.3983 +/- 0.0475 | 0.1292 +/- 0.0127 | 1.5175 +/- 0.0187
cache_untuned                      | 3/3   | 0.3983 +/- 0.0475 | 0.1292 +/- 0.0127 | 1.5175 +/- 0.0187
all_untuned                        | 3/3   | 0.5917 +/- 0.1400 | 0.0784 +/- 0.0279 | 1.5200 +/- 0.0109
lora_tuned                         | 3/3   | 0.5350 +/- 0.1082 | 0.0873 +/- 0.0208 | 1.5122 +/- 0.0124
attention_tuned                    | 3/3   | 0.3983 +/- 0.0475 | 0.1292 +/- 0.0127 | 1.5175 +/- 0.0187
cache_tuned                        | 3/3   | 0.3983 +/- 0.0475 | 0.1292 +/- 0.0127 | 1.5175 +/- 0.0187
all_individual                     | 3/3   | 0.5350 +/- 0.1082 | 0.0873 +/- 0.0208 | 1.5122 +/- 0.0124
all_conditional                    | 3/3   | 0.5350 +/- 0.1082 | 0.0873 +/- 0.0208 | 1.5122 +/- 0.0124
all_joint                          | 3/3   | 0.5350 +/- 0.1082 | 0.0873 +/- 0.0208 | 1.5122 +/- 0.0124

Study training configs (off = selected full control, best = selected LoRA):
{"best": {"batch": 16, "dropout": 0.0, "length": 256, "lr": 0.00024105828837838592, "method": "lora", "microbatch": 8, "rank": 32, "scale": 1.0, "targets": "all", "weight_decay": 0.1}, "off": {"batch": 16, "dropout": 0.0, "length": 256, "lr": 0.0001, "method": "full", "microbatch": 8, "rank": 32, "scale": 1.0, "targets": "all", "weight_decay": 0.1}, "poor": {"batch": 16, "dropout": 0.009902585520565967, "length": 256, "lr": 0.0002452658582562582, "method": "lora", "microbatch": 8, "rank": 32, "scale": 1.0, "targets": "attention", "weight_decay": 0.1}}

# FP32 | batch 1, prompt 32, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    204.315 |   687.784 | 1.003x
baseline                           | 3/3        |    201.738 |   687.784 | 1.000x
lora_untuned                       | 3/3        |    260.193 |   688.628 | 0.775x
attention_untuned                  | 3/3        |    185.536 |   687.784 | 1.087x
cache_untuned                      | 3/3        |    208.656 |   692.713 | 0.978x
all_untuned                        | 3/3        |    247.700 |   693.557 | 0.814x
lora_tuned                         | 3/3        |    316.799 |   705.784 | 0.637x
attention_tuned                    | 3/3        |    185.398 |   687.784 | 1.071x
cache_tuned                        | 3/3        |    206.057 |   692.713 | 0.972x
all_individual                     | 3/3        |    305.601 |   710.713 | 0.660x
all_conditional                    | 3/3        |    312.845 |   776.594 | 0.641x
all_joint                          | 3/3        |    302.665 |   710.713 | 0.667x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 1, prompt 32, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    405.839 |   693.395 | 0.987x
baseline                           | 3/3        |    400.627 |   693.395 | 1.000x
lora_untuned                       | 3/3        |    515.874 |   694.239 | 0.776x
attention_untuned                  | 3/3        |    368.327 |   693.395 | 1.087x
cache_untuned                      | 3/3        |    409.573 |   697.214 | 0.979x
all_untuned                        | 3/3        |    491.476 |   698.058 | 0.820x
lora_tuned                         | 3/3        |    635.582 |   711.395 | 0.630x
attention_tuned                    | 3/3        |    376.281 |   693.395 | 1.064x
cache_tuned                        | 3/3        |    407.857 |   692.274 | 0.985x
all_individual                     | 3/3        |    624.315 |   710.274 | 0.642x
all_conditional                    | 3/3        |    608.391 |   715.214 | 0.665x
all_joint                          | 3/3        |    608.825 |   715.214 | 0.659x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 1, prompt 128, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    217.539 |   694.522 | 1.000x
baseline                           | 3/3        |    217.579 |   694.522 | 1.000x
lora_untuned                       | 3/3        |    260.063 |   695.366 | 0.836x
attention_untuned                  | 3/3        |    243.680 |   694.522 | 0.893x
cache_untuned                      | 3/3        |    209.735 |   716.997 | 1.037x
all_untuned                        | 3/3        |    248.588 |   717.966 | 0.875x
lora_tuned                         | 3/3        |    317.077 |   712.522 | 0.686x
attention_tuned                    | 3/3        |    229.357 |   694.522 | 0.949x
cache_tuned                        | 3/3        |    205.975 |   766.783 | 1.056x
all_individual                     | 3/3        |    315.149 |   784.783 | 0.690x
all_conditional                    | 3/3        |    305.886 |   735.122 | 0.711x
all_joint                          | 3/3        |    302.177 |   735.122 | 0.720x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 1, prompt 128, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    446.353 |   696.323 | 1.000x
baseline                           | 3/3        |    446.411 |   696.323 | 1.000x
lora_untuned                       | 3/3        |    516.650 |   697.167 | 0.864x
attention_untuned                  | 3/3        |    516.175 |   696.323 | 0.865x
cache_untuned                      | 3/3        |    414.730 |   716.997 | 1.076x
all_untuned                        | 3/3        |    486.913 |   717.966 | 0.916x
lora_tuned                         | 3/3        |    636.686 |   714.323 | 0.701x
attention_tuned                    | 3/3        |    478.176 |   696.323 | 0.934x
cache_tuned                        | 3/3        |    410.164 |   766.783 | 1.088x
all_individual                     | 3/3        |    621.894 |   784.783 | 0.718x
all_conditional                    | 3/3        |    608.840 |   735.122 | 0.733x
all_joint                          | 3/3        |    606.903 |   735.122 | 0.736x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 1, prompt 512, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    596.688 |   724.792 | 1.000x
baseline                           | 3/3        |    596.691 |   724.792 | 1.000x
lora_untuned                       | 3/3        |    631.936 |   725.134 | 0.944x
attention_untuned                  | 3/3        |    974.502 |   722.739 | 0.612x
cache_untuned                      | 3/3        |    205.461 |   781.590 | 2.904x
all_untuned                        | 3/3        |    243.400 |   783.916 | 2.451x
lora_tuned                         | 3/3        |    677.967 |   742.290 | 0.880x
attention_tuned                    | 3/3        |    754.853 |   722.739 | 0.790x
cache_tuned                        | 3/3        |    208.552 |   781.590 | 2.861x
all_individual                     | 3/3        |    305.566 |   801.072 | 1.953x
all_conditional                    | 3/3        |    306.362 |   801.072 | 1.948x
all_joint                          | 3/3        |    306.578 |   801.072 | 1.946x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 1, prompt 512, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   1227.865 |   729.108 | 0.999x
baseline                           | 3/3        |   1225.810 |   729.108 | 1.000x
lora_untuned                       | 3/3        |   1294.922 |   729.087 | 0.947x
attention_untuned                  | 3/3        |   2018.187 |   722.954 | 0.607x
cache_untuned                      | 3/3        |    411.152 |   781.590 | 2.989x
all_untuned                        | 3/3        |    483.808 |   783.916 | 2.534x
lora_tuned                         | 3/3        |   1384.037 |   746.243 | 0.887x
attention_tuned                    | 3/3        |   1550.189 |   722.954 | 0.791x
cache_tuned                        | 3/3        |    406.317 |   781.590 | 3.012x
all_individual                     | 3/3        |    606.534 |   801.072 | 2.026x
all_conditional                    | 3/3        |    598.880 |   801.072 | 2.044x
all_joint                          | 3/3        |    606.363 |   801.072 | 2.027x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 1, prompt 896, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   1136.668 |   784.570 | 1.000x
baseline                           | 3/3        |   1136.106 |   784.570 | 1.000x
lora_untuned                       | 3/3        |   1180.401 |   784.425 | 0.962x
attention_untuned                  | 3/3        |   2261.224 |   743.499 | 0.502x
cache_untuned                      | 3/3        |    210.187 |   862.816 | 5.406x
all_untuned                        | 3/3        |    284.776 |   842.358 | 3.989x
lora_tuned                         | 3/3        |   1253.499 |   801.581 | 0.906x
attention_tuned                    | 3/3        |   1599.367 |   743.499 | 0.710x
cache_tuned                        | 3/3        |    209.577 |   862.816 | 5.421x
all_individual                     | 3/3        |    326.097 |   859.515 | 3.494x
all_conditional                    | 3/3        |    339.399 |   824.480 | 3.348x
all_joint                          | 3/3        |    324.396 |   859.515 | 3.514x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 1, prompt 896, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   2306.405 |   788.828 | 1.002x
baseline                           | 3/3        |   2310.132 |   788.828 | 1.000x
lora_untuned                       | 3/3        |   2403.520 |   789.339 | 0.963x
attention_untuned                  | 3/3        |   4638.265 |   747.846 | 0.498x
cache_untuned                      | 3/3        |    416.573 |   862.816 | 5.560x
all_untuned                        | 3/3        |    518.127 |   842.358 | 4.458x
lora_tuned                         | 3/3        |   2555.317 |   806.495 | 0.905x
attention_tuned                    | 3/3        |   3266.349 |   747.846 | 0.707x
cache_tuned                        | 3/3        |    414.353 |   862.816 | 5.574x
all_individual                     | 3/3        |    619.273 |   859.515 | 3.730x
all_conditional                    | 3/3        |    620.937 |   859.515 | 3.720x
all_joint                          | 3/3        |    619.267 |   859.515 | 3.730x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 4, prompt 32, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    232.995 |   700.566 | 0.999x
baseline                           | 3/3        |    231.556 |   700.566 | 1.000x
lora_untuned                       | 3/3        |    273.043 |   701.410 | 0.845x
attention_untuned                  | 3/3        |    226.255 |   700.566 | 1.024x
cache_untuned                      | 3/3        |    216.364 |   720.827 | 1.066x
all_untuned                        | 3/3        |    252.148 |   721.671 | 0.917x
lora_tuned                         | 3/3        |    328.951 |   718.566 | 0.702x
attention_tuned                    | 3/3        |    225.296 |   700.566 | 1.029x
cache_tuned                        | 3/3        |    212.693 |   711.796 | 1.086x
all_individual                     | 3/3        |    310.614 |   729.796 | 0.745x
all_conditional                    | 3/3        |    309.270 |  1000.077 | 0.746x
all_joint                          | 3/3        |    305.115 |   738.827 | 0.756x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 4, prompt 32, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    566.585 |   712.971 | 1.001x
baseline                           | 3/3        |    567.400 |   712.971 | 1.000x
lora_untuned                       | 3/3        |    637.104 |   713.814 | 0.892x
attention_untuned                  | 3/3        |    557.507 |   712.971 | 1.018x
cache_untuned                      | 3/3        |    426.992 |   752.724 | 1.326x
all_untuned                        | 3/3        |    499.221 |   753.567 | 1.135x
lora_tuned                         | 3/3        |    721.018 |   730.971 | 0.786x
attention_tuned                    | 3/3        |    553.391 |   712.971 | 1.024x
cache_tuned                        | 3/3        |    415.538 |   982.078 | 1.362x
all_individual                     | 3/3        |    616.196 |  1000.078 | 0.922x
all_conditional                    | 3/3        |    614.984 |   747.781 | 0.920x
all_joint                          | 3/3        |    604.469 |   770.724 | 0.937x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 4, prompt 128, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    561.657 |   725.166 | 1.001x
baseline                           | 3/3        |    562.164 |   725.166 | 1.000x
lora_untuned                       | 3/3        |    595.254 |   726.009 | 0.944x
attention_untuned                  | 3/3        |    548.311 |   725.166 | 1.026x
cache_untuned                      | 3/3        |    211.207 |   784.851 | 2.662x
all_untuned                        | 3/3        |    248.544 |   785.695 | 2.262x
lora_tuned                         | 3/3        |    642.383 |   743.166 | 0.874x
attention_tuned                    | 3/3        |    534.897 |   725.166 | 1.051x
cache_tuned                        | 3/3        |    207.829 |  1007.490 | 2.706x
all_individual                     | 3/3        |    308.890 |  1025.490 | 1.821x
all_conditional                    | 3/3        |    308.734 |  1025.490 | 1.822x
all_joint                          | 3/3        |    300.700 |   802.851 | 1.870x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 4, prompt 128, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   1244.551 |   732.738 | 1.000x
baseline                           | 3/3        |   1248.878 |   732.738 | 1.000x
lora_untuned                       | 3/3        |   1314.886 |   733.582 | 0.949x
attention_untuned                  | 3/3        |   1224.152 |   732.738 | 1.020x
cache_untuned                      | 3/3        |    418.702 |   793.166 | 2.983x
all_untuned                        | 3/3        |    493.050 |   794.010 | 2.533x
lora_tuned                         | 3/3        |   1418.523 |   750.738 | 0.878x
attention_tuned                    | 3/3        |   1193.747 |   732.738 | 1.046x
cache_tuned                        | 3/3        |    416.536 |  1007.491 | 2.998x
all_individual                     | 3/3        |    617.115 |  1025.491 | 2.024x
all_conditional                    | 3/3        |    614.416 |  1025.491 | 2.033x
all_joint                          | 3/3        |    599.088 |   811.166 | 2.085x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 4, prompt 512, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   2308.583 |   835.865 | 1.005x
baseline                           | 3/3        |   2308.693 |   835.865 | 1.000x
lora_untuned                       | 3/3        |   2415.782 |   834.867 | 0.960x
attention_untuned                  | 3/3        |   2275.852 |   823.378 | 1.014x
cache_untuned                      | 3/3        |    248.953 |  1046.984 | 9.257x
all_untuned                        | 3/3        |    290.843 |  1047.828 | 7.956x
lora_tuned                         | 3/3        |   2580.007 |   852.023 | 0.895x
attention_tuned                    | 3/3        |   2087.477 |   823.378 | 1.110x
cache_tuned                        | 3/3        |    246.001 |   978.407 | 9.373x
all_individual                     | 3/3        |    350.785 |   983.497 | 6.569x
all_conditional                    | 3/3        |    351.274 |   983.497 | 6.577x
all_joint                          | 3/3        |    341.923 |  1064.984 | 6.756x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 4, prompt 512, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   4756.604 |   849.013 | 0.999x
baseline                           | 3/3        |   4753.243 |   849.013 | 1.000x
lora_untuned                       | 3/3        |   4963.540 |   849.857 | 0.959x
attention_untuned                  | 3/3        |   4700.349 |   828.693 | 1.011x
cache_untuned                      | 3/3        |    456.015 |  1046.985 | 10.422x
all_untuned                        | 3/3        |    535.599 |  1047.829 | 8.872x
lora_tuned                         | 3/3        |   5301.623 |   867.013 | 0.897x
attention_tuned                    | 3/3        |   4294.608 |   828.693 | 1.108x
cache_tuned                        | 3/3        |    454.354 |  1113.142 | 10.451x
all_individual                     | 3/3        |    659.394 |  1119.142 | 7.206x
all_conditional                    | 3/3        |    661.786 |  1119.142 | 7.190x
all_joint                          | 3/3        |    637.454 |  1064.985 | 7.449x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 4, prompt 896, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   4258.644 |  1069.679 | 1.002x
baseline                           | 3/3        |   4271.151 |  1069.679 | 1.000x
lora_untuned                       | 3/3        |   4436.542 |  1070.522 | 0.964x
attention_untuned                  | 3/3        |   4355.419 |   917.996 | 0.981x
cache_untuned                      | 3/3        |    308.016 |  1394.558 | 13.867x
all_untuned                        | 3/3        |    352.478 |  1318.339 | 12.130x
lora_tuned                         | 3/3        |   4710.224 |  1087.679 | 0.908x
attention_tuned                    | 3/3        |   3709.549 |   917.996 | 1.153x
cache_tuned                        | 3/3        |    303.494 |  1317.148 | 14.088x
all_individual                     | 3/3        |    404.039 |  1186.011 | 10.571x
all_conditional                    | 3/3        |    403.785 |  1213.792 | 10.578x
all_joint                          | 3/3        |    393.686 |  1335.496 | 10.861x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 4, prompt 896, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   8660.949 |  1095.165 | 1.000x
baseline                           | 3/3        |   8670.018 |  1095.165 | 1.000x
lora_untuned                       | 3/3        |   9000.627 |  1096.009 | 0.962x
attention_untuned                  | 3/3        |   8871.883 |   927.587 | 0.977x
cache_untuned                      | 3/3        |    533.509 |  1394.559 | 16.251x
all_untuned                        | 3/3        |    616.958 |  1318.340 | 14.052x
lora_tuned                         | 3/3        |   9560.235 |  1113.165 | 0.907x
attention_tuned                    | 3/3        |   7531.831 |   927.587 | 1.151x
cache_tuned                        | 3/3        |    530.809 |  1329.821 | 16.334x
all_individual                     | 3/3        |    713.317 |  1197.797 | 12.155x
all_conditional                    | 3/3        |    740.248 |  1213.793 | 11.695x
all_joint                          | 3/3        |    714.934 |  1335.497 | 12.127x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 8, prompt 32, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    367.911 |   720.533 | 1.000x
baseline                           | 3/3        |    368.181 |   720.533 | 1.000x
lora_untuned                       | 3/3        |    399.538 |   721.376 | 0.922x
attention_untuned                  | 3/3        |    366.197 |   720.533 | 1.007x
cache_untuned                      | 3/3        |    219.532 |   763.407 | 1.681x
all_untuned                        | 3/3        |    255.346 |   764.250 | 1.442x
lora_tuned                         | 3/3        |    434.231 |   738.533 | 0.848x
attention_tuned                    | 3/3        |    364.382 |   720.533 | 1.010x
cache_tuned                        | 3/3        |    213.847 |   740.852 | 1.722x
all_individual                     | 3/3        |    316.924 |   764.196 | 1.164x
all_conditional                    | 3/3        |    316.736 |  1294.563 | 1.162x
all_joint                          | 3/3        |    310.032 |   781.407 | 1.181x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 8, prompt 32, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    956.842 |   734.152 | 0.998x
baseline                           | 3/3        |    958.382 |   734.152 | 1.000x
lora_untuned                       | 3/3        |   1022.107 |   734.996 | 0.937x
attention_untuned                  | 3/3        |    951.043 |   734.061 | 1.008x
cache_untuned                      | 3/3        |    433.754 |   796.722 | 2.206x
all_untuned                        | 3/3        |    505.987 |   797.566 | 1.894x
lora_tuned                         | 3/3        |   1109.139 |   752.152 | 0.863x
attention_tuned                    | 3/3        |    946.688 |   734.061 | 1.012x
cache_tuned                        | 3/3        |    426.072 |   754.276 | 2.243x
all_individual                     | 3/3        |    630.550 |   772.463 | 1.520x
all_conditional                    | 3/3        |    630.081 |   772.463 | 1.519x
all_joint                          | 3/3        |    614.228 |   814.722 | 1.557x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 8, prompt 128, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   1084.509 |   766.286 | 1.000x
baseline                           | 3/3        |   1082.968 |   766.286 | 1.000x
lora_untuned                       | 3/3        |   1134.580 |   767.950 | 0.955x
attention_untuned                  | 3/3        |   1055.572 |   766.286 | 1.026x
cache_untuned                      | 3/3        |    218.369 |   877.369 | 4.959x
all_untuned                        | 3/3        |    254.754 |   879.056 | 4.255x
lora_tuned                         | 3/3        |   1231.186 |   785.106 | 0.881x
attention_tuned                    | 3/3        |   1037.566 |   766.286 | 1.044x
cache_tuned                        | 3/3        |    214.797 |   842.192 | 5.049x
all_individual                     | 3/3        |    318.599 |   858.825 | 3.397x
all_conditional                    | 3/3        |    318.160 |   858.825 | 3.405x
all_joint                          | 3/3        |    310.424 |   896.212 | 3.494x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 8, prompt 128, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   2425.668 |   781.774 | 1.001x
baseline                           | 3/3        |   2428.489 |   781.774 | 1.000x
lora_untuned                       | 3/3        |   2536.989 |   782.618 | 0.957x
attention_untuned                  | 3/3        |   2375.693 |   781.868 | 1.020x
cache_untuned                      | 3/3        |    431.261 |   903.404 | 5.624x
all_untuned                        | 3/3        |    502.208 |   904.224 | 4.827x
lora_tuned                         | 3/3        |   2747.650 |   799.774 | 0.884x
attention_tuned                    | 3/3        |   2332.063 |   781.868 | 1.041x
cache_tuned                        | 3/3        |    425.478 |   856.304 | 5.707x
all_individual                     | 3/3        |    630.568 |   874.304 | 3.848x
all_conditional                    | 3/3        |    611.066 |   921.380 | 3.960x
all_joint                          | 3/3        |    611.237 |   921.380 | 3.962x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 8, prompt 512, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   4217.597 |   981.456 | 1.001x
baseline                           | 3/3        |   4219.688 |   981.456 | 1.000x
lora_untuned                       | 3/3        |   4399.386 |   982.299 | 0.959x
attention_untuned                  | 3/3        |   4075.437 |   956.073 | 1.036x
cache_untuned                      | 3/3        |    312.223 |  1409.398 | 13.515x
all_untuned                        | 3/3        |    349.758 |  1410.242 | 12.065x
lora_tuned                         | 3/3        |   4707.028 |   999.456 | 0.897x
attention_tuned                    | 3/3        |   3764.827 |   956.073 | 1.120x
cache_tuned                        | 3/3        |    305.431 |  1538.781 | 13.822x
all_individual                     | 3/3        |    412.651 |  1532.781 | 10.231x
all_conditional                    | 3/3        |    413.188 |  1532.781 | 10.208x
all_joint                          | 3/3        |    403.578 |  1427.398 | 10.460x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 8, prompt 512, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   8724.052 |  1013.994 | 1.000x
baseline                           | 3/3        |   8729.822 |  1013.994 | 1.000x
lora_untuned                       | 3/3        |   9108.624 |  1014.837 | 0.958x
attention_untuned                  | 3/3        |   8467.082 |   972.202 | 1.031x
cache_untuned                      | 3/3        |    523.386 |  1409.400 | 16.680x
all_untuned                        | 3/3        |    596.764 |  1410.244 | 14.629x
lora_tuned                         | 3/3        |   9744.760 |  1031.994 | 0.896x
attention_tuned                    | 3/3        |   7800.644 |   972.202 | 1.118x
cache_tuned                        | 3/3        |    517.538 |  1538.783 | 16.868x
all_individual                     | 3/3        |    727.119 |  1532.783 | 12.006x
all_conditional                    | 3/3        |    704.638 |  1427.400 | 12.390x
all_joint                          | 3/3        |    705.560 |  1427.400 | 12.362x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 8, prompt 896, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   8199.214 |  1450.995 | 1.000x
baseline                           | 3/3        |   8194.903 |  1450.995 | 1.000x
lora_untuned                       | 3/3        |   8516.184 |  1451.839 | 0.962x
attention_untuned                  | 3/3        |   7878.627 |  1147.229 | 1.039x
cache_untuned                      | 3/3        |    427.625 |  2097.222 | 19.155x
all_untuned                        | 3/3        |    538.078 |  1962.055 | 15.233x
lora_tuned                         | 3/3        |   9035.064 |  1468.995 | 0.907x
attention_tuned                    | 3/3        |   6974.349 |  1147.229 | 1.174x
cache_tuned                        | 3/3        |    423.541 |  1999.456 | 19.325x
all_individual                     | 3/3        |    518.171 |  1724.456 | 15.809x
all_conditional                    | 3/3        |    517.290 |  1669.714 | 15.823x
all_joint                          | 3/3        |    510.013 |  1979.211 | 16.063x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP32 | batch 8, prompt 896, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |  16700.434 |  1499.033 | 1.000x
baseline                           | 3/3        |  16706.265 |  1499.033 | 1.000x
lora_untuned                       | 3/3        |  17342.963 |  1499.877 | 0.963x
attention_untuned                  | 3/3        |  16183.296 |  1162.084 | 1.032x
cache_untuned                      | 3/3        |    641.123 |  2097.224 | 26.058x
all_untuned                        | 3/3        |    843.212 |  1962.057 | 19.823x
lora_tuned                         | 3/3        |  18387.294 |  1517.033 | 0.908x
attention_tuned                    | 3/3        |  14226.469 |  1162.084 | 1.174x
cache_tuned                        | 3/3        |    638.003 |  1999.458 | 26.182x
all_individual                     | 3/3        |    831.495 |  1724.458 | 20.125x
all_conditional                    | 3/3        |    830.799 |  1687.896 | 20.109x
all_joint                          | 3/3        |    809.909 |  1979.213 | 20.638x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp32/comparison/EXACT_SERVING_CONFIGS.csv

# FP16: individual and combined results

Coverage: {"default_training": 6, "expected_default_training": 6, "expected_measurements": 864, "expected_natural_quality": 36, "measurements": 864, "natural_quality": 36, "repetitions_ok": true, "status": "COMPLETE"}

Case                               | valid workloads | median paired speedup across workloads
baseline_untuned                   | 24/24           | 1.000x
baseline                           | 24/24           | 1.000x
lora_untuned                       | 24/24           | 0.837x
attention_untuned                  |  0/24           | --x
cache_untuned                      | 15/24           | 1.806x
all_untuned                        |  0/24           | --x
lora_tuned                         | 24/24           | 0.693x
attention_tuned                    |  0/24           | --x
cache_tuned                        | 15/24           | 1.808x
all_individual                     |  0/24           | --x
all_conditional                    |  0/24           | --x
all_joint                          |  0/24           | --x

Each workload is equally weighted in this descriptive median; partial workload coverage must not be presented as a general speedup.

Matched training costs: median across three paired model seeds
Fixed defaults: update-compute speedup 1.147x; trajectory speedup 1.131x; full/LoRA peak-memory ratio 1.581x
Selected configurations: update-compute speedup 1.048x; trajectory speedup 1.054x; full/LoRA peak-memory ratio 1.419x
Selected training comparisons change hyperparameters and update counts; fixed-default pairs hold those settings fixed. Training time excludes hyperparameter-search cost.

Does the combination need different settings?
Selected settings differ in 72/72 available seed/workload pairs.
Individual / joint latency ratio: --x across 0 passing pairs (partial coverage is descriptive).
>1 favors the joint-selected pair; <1 favors carrying standalone settings over. The raw CSV preserves reversals and exact configurations. This is confirmation of calibration-selected pairs, not selection by confirmation timings.

Natural task quality at canonical serving settings: mean +/- sample SD across model seeds
Case                               | seeds | semantic exact | slot error | validation NLL
baseline_untuned                   | 3/3   | 0.2017 +/- 0.0690 | 0.2251 +/- 0.0295 | 1.9203 +/- 0.0250
baseline                           | 3/3   | 0.5167 +/- 0.1026 | 0.0939 +/- 0.0224 | 1.5146 +/- 0.0015
lora_untuned                       | 3/3   | 0.5817 +/- 0.0967 | 0.0787 +/- 0.0195 | 1.5378 +/- 0.0222
attention_untuned                  | 3/3   | 0.5150 +/- 0.0999 | 0.0944 +/- 0.0212 | 1.5146 +/- 0.0021
cache_untuned                      | 3/3   | 0.5150 +/- 0.1015 | 0.0941 +/- 0.0212 | 1.5146 +/- 0.0015
all_untuned                        | 3/3   | 0.5800 +/- 0.0912 | 0.0795 +/- 0.0184 | 1.5377 +/- 0.0222
lora_tuned                         | 3/3   | 0.6900 +/- 0.0350 | 0.0570 +/- 0.0051 | 1.5081 +/- 0.0190
attention_tuned                    | 3/3   | 0.5167 +/- 0.1026 | 0.0946 +/- 0.0228 | 1.5148 +/- 0.0021
cache_tuned                        | 3/3   | 0.5150 +/- 0.1015 | 0.0941 +/- 0.0212 | 1.5146 +/- 0.0015
all_individual                     | 3/3   | 0.6867 +/- 0.0486 | 0.0570 +/- 0.0075 | 1.5080 +/- 0.0195
all_conditional                    | 3/3   | 0.6933 +/- 0.0465 | 0.0565 +/- 0.0075 | 1.5081 +/- 0.0196
all_joint                          | 3/3   | 0.6933 +/- 0.0465 | 0.0565 +/- 0.0075 | 1.5081 +/- 0.0196

Study training configs (off = selected full control, best = selected LoRA):
{"best": {"batch": 32, "dropout": 0.06178985888128291, "length": 256, "lr": 0.0007429436763203308, "method": "lora", "microbatch": 8, "rank": 16, "scale": 2.0, "targets": "all", "weight_decay": 0.1}, "off": {"batch": 32, "dropout": 0.06178985888128291, "length": 256, "lr": 0.0001, "method": "full", "microbatch": 8, "rank": 16, "scale": 2.0, "targets": "all", "weight_decay": 0.1}, "poor": {"batch": 8, "dropout": 0.0, "length": 256, "lr": 0.001, "method": "lora", "microbatch": 8, "rank": 16, "scale": 4.0, "targets": "all", "weight_decay": 0.0}}

# FP16 | batch 1, prompt 32, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    258.938 |   758.559 | 1.002x
baseline                           | 3/3        |    259.239 |   758.559 | 1.000x
lora_untuned                       | 3/3        |    346.869 |   759.402 | 0.748x
attention_untuned                  | 0/3        |    237.751 |   758.559 | --x
cache_untuned                      | 3/3        |    254.175 |   762.408 | 1.017x
all_untuned                        | 0/3        |    308.390 |   763.252 | --x
lora_tuned                         | 3/3        |    436.243 |   767.559 | 0.594x
attention_tuned                    | 0/3        |    236.830 |   758.559 | --x
cache_tuned                        | 3/3        |    253.631 |   801.439 | 1.021x
all_individual                     | 0/3        |    400.991 |   810.439 | --x
all_conditional                    | 0/3        |    399.771 |   769.404 | --x
all_joint                          | 0/3        |    393.115 |   771.408 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 1, prompt 32, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    513.896 |   758.841 | 0.996x
baseline                           | 3/3        |    512.026 |   758.841 | 1.000x
lora_untuned                       | 3/3        |    684.993 |   759.685 | 0.746x
attention_untuned                  | 0/3        |    472.043 |   758.841 | --x
cache_untuned                      | 3/3        |    506.813 |   764.659 | 1.010x
all_untuned                        | 0/3        |    615.006 |   765.503 | --x
lora_tuned                         | 3/3        |    871.848 |   767.841 | 0.587x
attention_tuned                    | 0/3        |    469.093 |   758.841 | --x
cache_tuned                        | 3/3        |    505.300 |   801.440 | 1.012x
all_individual                     | 0/3        |    800.915 |   810.440 | --x
all_conditional                    | 0/3        |    798.411 |   770.530 | --x
all_joint                          | 0/3        |    784.878 |   773.659 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 1, prompt 128, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    250.455 |   759.406 | 1.001x
baseline                           | 3/3        |    250.840 |   759.406 | 1.000x
lora_untuned                       | 3/3        |    336.510 |   760.250 | 0.745x
attention_untuned                  | 0/3        |    230.436 |   759.406 | --x
cache_untuned                      | 3/3        |    256.538 |   769.301 | 0.977x
all_untuned                        | 0/3        |    310.052 |   770.145 | --x
lora_tuned                         | 3/3        |    433.154 |   768.406 | 0.579x
attention_tuned                    | 0/3        |    230.443 |   759.406 | --x
cache_tuned                        | 3/3        |    255.002 |   802.285 | 0.983x
all_individual                     | 0/3        |    402.527 |   811.285 | --x
all_conditional                    | 0/3        |    406.431 |   773.625 | --x
all_joint                          | 0/3        |    395.380 |   778.301 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 1, prompt 128, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    499.555 |   759.687 | 1.000x
baseline                           | 3/3        |    499.705 |   759.687 | 1.000x
lora_untuned                       | 3/3        |    667.889 |   760.531 | 0.748x
attention_untuned                  | 0/3        |    459.983 |   759.687 | --x
cache_untuned                      | 3/3        |    507.883 |   771.411 | 0.984x
all_untuned                        | 0/3        |    615.232 |   772.254 | --x
lora_tuned                         | 3/3        |    865.437 |   768.687 | 0.578x
attention_tuned                    | 0/3        |    460.693 |   759.687 | --x
cache_tuned                        | 3/3        |    505.566 |   802.285 | 0.987x
all_individual                     | 0/3        |    801.309 |   811.285 | --x
all_conditional                    | 0/3        |    799.372 |   811.285 | --x
all_joint                          | 0/3        |    783.609 |   780.411 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 1, prompt 512, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    259.901 |   763.770 | 0.999x
baseline                           | 3/3        |    259.959 |   763.770 | 1.000x
lora_untuned                       | 3/3        |    344.978 |   764.614 | 0.754x
attention_untuned                  | 0/3        |    318.366 |   763.770 | --x
cache_untuned                      | 3/3        |    260.553 |   804.560 | 0.999x
all_untuned                        | 0/3        |    314.892 |   803.904 | --x
lora_tuned                         | 3/3        |    443.489 |   772.770 | 0.587x
attention_tuned                    | 0/3        |    249.724 |   763.770 | --x
cache_tuned                        | 3/3        |    255.568 |   805.044 | 1.016x
all_individual                     | 0/3        |    403.444 |   817.669 | --x
all_conditional                    | 0/3        |    404.280 |   817.669 | --x
all_joint                          | 0/3        |    398.566 |   812.060 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 1, prompt 512, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    515.746 |   763.770 | 0.999x
baseline                           | 3/3        |    515.873 |   763.770 | 1.000x
lora_untuned                       | 3/3        |    686.237 |   764.614 | 0.751x
attention_untuned                  | 0/3        |    655.468 |   763.770 | --x
cache_untuned                      | 3/3        |    512.270 |   804.560 | 1.006x
all_untuned                        | 0/3        |    621.036 |   803.904 | --x
lora_tuned                         | 3/3        |    878.689 |   772.770 | 0.587x
attention_tuned                    | 0/3        |    508.213 |   763.770 | --x
cache_tuned                        | 3/3        |    506.111 |   805.044 | 1.019x
all_individual                     | 0/3        |    802.288 |   817.669 | --x
all_conditional                    | 0/3        |    801.776 |   817.669 | --x
all_joint                          | 0/3        |    787.360 |   812.060 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 1, prompt 896, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    463.330 |   766.179 | 1.000x
baseline                           | 3/3        |    463.542 |   766.179 | 1.000x
lora_untuned                       | 3/3        |    498.030 |   767.023 | 0.931x
attention_untuned                  | 0/3        |    654.604 |   766.179 | --x
cache_untuned                      | 3/3        |    256.593 |   847.727 | 1.806x
all_untuned                        | 0/3        |    309.139 |   848.571 | --x
lora_tuned                         | 3/3        |    540.888 |   775.179 | 0.857x
attention_tuned                    | 0/3        |    447.363 |   766.179 | --x
cache_tuned                        | 3/3        |    256.407 |   816.438 | 1.808x
all_individual                     | 0/3        |    404.360 |   816.024 | --x
all_conditional                    | 0/3        |    404.068 |   816.024 | --x
all_joint                          | 0/3        |    392.584 |   856.727 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 1, prompt 896, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    944.605 |   766.460 | 1.000x
baseline                           | 3/3        |    944.862 |   766.460 | 1.000x
lora_untuned                       | 3/3        |   1011.002 |   767.304 | 0.934x
attention_untuned                  | 0/3        |   1340.327 |   766.460 | --x
cache_untuned                      | 3/3        |    508.048 |   847.727 | 1.860x
all_untuned                        | 0/3        |    611.456 |   848.571 | --x
lora_tuned                         | 3/3        |   1097.690 |   775.460 | 0.861x
attention_tuned                    | 0/3        |    910.281 |   766.460 | --x
cache_tuned                        | 3/3        |    507.004 |   816.485 | 1.863x
all_individual                     | 0/3        |    804.318 |   816.446 | --x
all_conditional                    | 0/3        |    802.652 |   816.446 | --x
all_joint                          | 0/3        |    779.300 |   856.727 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 4, prompt 32, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    263.423 |   760.537 | 0.999x
baseline                           | 3/3        |    262.753 |   760.537 | 1.000x
lora_untuned                       | 3/3        |    347.954 |   761.380 | 0.758x
attention_untuned                  | 0/3        |    232.704 |   760.537 | --x
cache_untuned                      | 0/3        |    271.944 |   776.480 | --x
all_untuned                        | 0/3        |    332.627 |   777.324 | --x
lora_tuned                         | 3/3        |    443.882 |   769.537 | 0.592x
attention_tuned                    | 0/3        |    233.414 |   760.537 | --x
cache_tuned                        | 0/3        |    269.825 |   904.333 | --x
all_individual                     | 0/3        |    429.124 |   913.333 | --x
all_conditional                    | 0/3        |    430.549 |   913.333 | --x
all_joint                          | 0/3        |    422.179 |   785.480 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 4, prompt 32, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    531.668 |   762.906 | 1.001x
baseline                           | 3/3        |    531.322 |   762.906 | 1.000x
lora_untuned                       | 3/3        |    697.307 |   763.750 | 0.761x
attention_untuned                  | 0/3        |    470.195 |   762.906 | --x
cache_untuned                      | 0/3        |    542.535 |   785.482 | --x
all_untuned                        | 0/3        |    664.914 |   786.326 | --x
lora_tuned                         | 3/3        |    888.113 |   771.906 | 0.598x
attention_tuned                    | 0/3        |    468.526 |   762.906 | --x
cache_tuned                        | 0/3        |    535.812 |   904.334 | --x
all_individual                     | 0/3        |    853.496 |   913.334 | --x
all_conditional                    | 0/3        |    852.671 |   781.694 | --x
all_joint                          | 0/3        |    837.927 |   794.482 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 4, prompt 128, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    272.665 |   763.351 | 1.000x
baseline                           | 3/3        |    272.690 |   763.351 | 1.000x
lora_untuned                       | 3/3        |    357.540 |   764.195 | 0.763x
attention_untuned                  | 0/3        |    241.622 |   763.351 | --x
cache_untuned                      | 3/3        |    276.024 |   804.051 | 0.988x
all_untuned                        | 0/3        |    337.854 |   804.895 | --x
lora_tuned                         | 3/3        |    455.758 |   772.351 | 0.599x
attention_tuned                    | 0/3        |    241.632 |   763.351 | --x
cache_tuned                        | 3/3        |    267.343 |   906.621 | 1.020x
all_individual                     | 0/3        |    430.282 |   915.621 | --x
all_conditional                    | 0/3        |    430.267 |   915.621 | --x
all_joint                          | 0/3        |    424.787 |   813.051 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 4, prompt 128, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    544.472 |   763.923 | 1.000x
baseline                           | 3/3        |    544.466 |   763.923 | 1.000x
lora_untuned                       | 3/3        |    716.140 |   764.767 | 0.760x
attention_untuned                  | 0/3        |    483.486 |   763.923 | --x
cache_untuned                      | 2/3        |    544.381 |   827.055 | --x
all_untuned                        | 0/3        |    663.999 |   827.899 | --x
lora_tuned                         | 3/3        |    912.394 |   772.923 | 0.597x
attention_tuned                    | 0/3        |    482.290 |   763.923 | --x
cache_tuned                        | 2/3        |    534.439 |   801.468 | --x
all_individual                     | 0/3        |    852.906 |   809.337 | --x
all_conditional                    | 0/3        |    852.891 |   809.337 | --x
all_joint                          | 0/3        |    836.562 |   836.055 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 4, prompt 512, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    808.864 |   803.812 | 1.001x
baseline                           | 3/3        |    809.486 |   803.812 | 1.000x
lora_untuned                       | 3/3        |    870.174 |   805.566 | 0.930x
attention_untuned                  | 0/3        |    658.793 |   793.735 | --x
cache_untuned                      | 3/3        |    274.275 |   940.074 | 2.943x
all_untuned                        | 0/3        |    335.810 |   940.918 | --x
lora_tuned                         | 3/3        |    952.724 |   813.722 | 0.849x
attention_tuned                    | 0/3        |    589.192 |   793.735 | --x
cache_tuned                        | 3/3        |    269.806 |   956.883 | 2.992x
all_individual                     | 0/3        |    429.215 |   938.883 | --x
all_conditional                    | 0/3        |    428.265 |   872.039 | --x
all_joint                          | 0/3        |    421.106 |   949.074 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 4, prompt 512, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   1673.444 |   814.417 | 0.999x
baseline                           | 3/3        |   1676.699 |   814.417 | 1.000x
lora_untuned                       | 3/3        |   1801.995 |   815.677 | 0.930x
attention_untuned                  | 0/3        |   1355.953 |   797.729 | --x
cache_untuned                      | 3/3        |    541.003 |   940.075 | 3.092x
all_untuned                        | 0/3        |    663.604 |   940.919 | --x
lora_tuned                         | 3/3        |   1970.476 |   823.833 | 0.849x
attention_tuned                    | 0/3        |   1211.370 |   797.729 | --x
cache_tuned                        | 3/3        |    535.160 |   956.884 | 3.130x
all_individual                     | 0/3        |    854.411 |   938.884 | --x
all_conditional                    | 0/3        |    851.597 |   938.884 | --x
all_joint                          | 0/3        |    834.986 |   949.075 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 4, prompt 896, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   1667.525 |   983.710 | 1.000x
baseline                           | 3/3        |   1668.225 |   983.710 | 1.000x
lora_untuned                       | 3/3        |   1764.214 |   984.554 | 0.945x
attention_untuned                  | 0/3        |   1284.926 |   867.625 | --x
cache_untuned                      | 3/3        |    294.801 |  1140.534 | 5.658x
all_untuned                        | 0/3        |    350.715 |  1077.453 | --x
lora_tuned                         | 3/3        |   1912.464 |   992.710 | 0.873x
attention_tuned                    | 0/3        |   1057.781 |   867.625 | --x
cache_tuned                        | 3/3        |    290.546 |  1165.962 | 5.742x
all_individual                     | 0/3        |    438.644 |  1004.917 | --x
all_conditional                    | 0/3        |    439.465 |  1004.917 | --x
all_joint                          | 0/3        |    433.094 |  1086.604 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 4, prompt 896, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   3418.270 |  1004.078 | 1.000x
baseline                           | 3/3        |   3421.424 |  1004.078 | 1.000x
lora_untuned                       | 3/3        |   3615.904 |  1004.921 | 0.946x
attention_untuned                  | 0/3        |   2631.710 |   875.862 | --x
cache_untuned                      | 3/3        |    564.997 |  1140.535 | 6.056x
all_untuned                        | 0/3        |    679.548 |  1077.454 | --x
lora_tuned                         | 3/3        |   3912.080 |  1013.078 | 0.875x
attention_tuned                    | 0/3        |   2161.414 |   875.862 | --x
cache_tuned                        | 3/3        |    557.537 |  1179.660 | 6.121x
all_individual                     | 0/3        |    864.213 |  1017.660 | --x
all_conditional                    | 0/3        |    863.720 |  1017.660 | --x
all_joint                          | 0/3        |    846.808 |  1086.604 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 8, prompt 32, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    268.957 |   763.971 | 0.999x
baseline                           | 3/3        |    269.897 |   763.971 | 1.000x
lora_untuned                       | 3/3        |    349.264 |   764.814 | 0.771x
attention_untuned                  | 0/3        |    239.460 |   763.971 | --x
cache_untuned                      | 2/3        |    275.189 |   795.242 | --x
all_untuned                        | 0/3        |    335.244 |   796.086 | --x
lora_tuned                         | 3/3        |    444.852 |   772.971 | 0.607x
attention_tuned                    | 0/3        |    238.516 |   763.971 | --x
cache_tuned                        | 2/3        |    267.790 |  1048.859 | --x
all_individual                     | 0/3        |    423.669 |  1057.859 | --x
all_conditional                    | 0/3        |    425.692 |  1057.859 | --x
all_joint                          | 0/3        |    421.545 |   804.242 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 8, prompt 32, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    533.676 |   764.772 | 1.000x
baseline                           | 3/3        |    533.275 |   764.772 | 1.000x
lora_untuned                       | 3/3        |    699.148 |   765.616 | 0.763x
attention_untuned                  | 0/3        |    474.095 |   764.772 | --x
cache_untuned                      | 1/3        |    539.849 |   827.020 | --x
all_untuned                        | 0/3        |    663.051 |   827.863 | --x
lora_tuned                         | 3/3        |    891.616 |   773.772 | 0.598x
attention_tuned                    | 0/3        |    475.045 |   764.772 | --x
cache_tuned                        | 1/3        |    531.526 |   798.857 | --x
all_individual                     | 0/3        |    841.703 |   808.201 | --x
all_conditional                    | 0/3        |    843.329 |   808.201 | --x
all_joint                          | 0/3        |    834.471 |   836.020 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 8, prompt 128, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    354.150 |   767.974 | 1.000x
baseline                           | 3/3        |    353.964 |   767.974 | 1.000x
lora_untuned                       | 3/3        |    391.734 |   768.817 | 0.904x
attention_untuned                  | 0/3        |    325.070 |   767.974 | --x
cache_untuned                      | 2/3        |    270.462 |   857.321 | --x
all_untuned                        | 0/3        |    329.384 |   858.766 | --x
lora_tuned                         | 3/3        |    454.230 |   776.974 | 0.779x
attention_tuned                    | 0/3        |    319.395 |   767.974 | --x
cache_tuned                        | 2/3        |    267.701 |   814.230 | --x
all_individual                     | 0/3        |    425.630 |   822.867 | --x
all_conditional                    | 0/3        |    425.869 |   822.867 | --x
all_joint                          | 0/3        |    415.929 |   866.922 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 8, prompt 128, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |    784.493 |   769.571 | 1.000x
baseline                           | 3/3        |    785.563 |   769.571 | 1.000x
lora_untuned                       | 3/3        |    859.770 |   770.415 | 0.914x
attention_untuned                  | 0/3        |    716.849 |   769.571 | --x
cache_untuned                      | 0/3        |    534.958 |   873.486 | --x
all_untuned                        | 0/3        |    655.765 |   873.486 | --x
lora_tuned                         | 3/3        |    984.109 |   778.571 | 0.798x
attention_tuned                    | 0/3        |    703.819 |   769.571 | --x
cache_tuned                        | 0/3        |    532.958 |  1053.654 | --x
all_individual                     | 0/3        |    846.980 |  1063.154 | --x
all_conditional                    | 0/3        |    845.656 |  1063.154 | --x
all_joint                          | 0/3        |    823.501 |   882.451 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 8, prompt 512, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   1546.843 |   920.631 | 1.000x
baseline                           | 3/3        |   1548.036 |   920.631 | 1.000x
lora_untuned                       | 3/3        |   1652.565 |   921.475 | 0.936x
attention_untuned                  | 0/3        |   1173.632 |   897.998 | --x
cache_untuned                      | 2/3        |    289.366 |  1121.061 | --x
all_untuned                        | 0/3        |    345.983 |  1122.286 | --x
lora_tuned                         | 3/3        |   1818.759 |   929.631 | 0.851x
attention_tuned                    | 0/3        |   1080.319 |   897.998 | --x
cache_tuned                        | 2/3        |    284.560 |  1092.564 | --x
all_individual                     | 0/3        |    439.131 |  1046.541 | --x
all_conditional                    | 0/3        |    438.123 |  1182.298 | --x
all_joint                          | 0/3        |    431.908 |  1130.442 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 8, prompt 512, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   3209.295 |   944.857 | 1.001x
baseline                           | 3/3        |   3213.102 |   944.857 | 1.000x
lora_untuned                       | 3/3        |   3434.284 |   945.701 | 0.935x
attention_untuned                  | 0/3        |   2429.336 |   909.560 | --x
cache_untuned                      | 3/3        |    554.629 |  1121.062 | 5.789x
all_untuned                        | 0/3        |    672.994 |  1122.288 | --x
lora_tuned                         | 3/3        |   3781.372 |   953.857 | 0.851x
attention_tuned                    | 0/3        |   2217.053 |   909.560 | --x
cache_tuned                        | 3/3        |    550.331 |  1101.636 | 5.833x
all_individual                     | 0/3        |    861.612 |  1055.281 | --x
all_conditional                    | 0/3        |    860.269 |  1182.300 | --x
all_joint                          | 0/3        |    842.827 |  1130.444 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 8, prompt 896, output 32

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   3225.929 |  1280.499 | 1.000x
baseline                           | 3/3        |   3224.438 |  1280.499 | 1.000x
lora_untuned                       | 3/3        |   3409.446 |  1281.342 | 0.946x
attention_untuned                  | 0/3        |   2240.898 |  1047.720 | --x
cache_untuned                      | 3/3        |    336.270 |  1593.723 | 9.589x
all_untuned                        | 0/3        |    378.620 |  1416.067 | --x
lora_tuned                         | 3/3        |   3690.215 |  1289.499 | 0.874x
attention_tuned                    | 0/3        |   1919.053 |  1047.720 | --x
cache_tuned                        | 3/3        |    327.237 |  1669.223 | 9.849x
all_individual                     | 0/3        |    469.832 |  1331.223 | --x
all_conditional                    | 0/3        |    469.458 |  1331.223 | --x
all_joint                          | 0/3        |    466.743 |  1304.262 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

# FP16 | batch 8, prompt 896, output 64

Case                               | pass/seeds | request ms | peak MiB | baseline speedup
baseline_untuned                   | 3/3        |   6617.896 |  1318.577 | 1.000x
baseline                           | 3/3        |   6614.363 |  1318.577 | 1.000x
lora_untuned                       | 3/3        |   6991.962 |  1318.659 | 0.946x
attention_untuned                  | 0/3        |   4587.019 |  1060.048 | --x
cache_untuned                      | 2/3        |    602.328 |  1593.725 | --x
all_untuned                        | 0/3        |    706.153 |  1416.069 | --x
lora_tuned                         | 3/3        |   7561.320 |  1326.815 | 0.875x
attention_tuned                    | 0/3        |   3913.282 |  1060.048 | --x
cache_tuned                        | 2/3        |    592.005 |  1669.225 | --x
all_individual                     | 0/3        |    890.985 |  1331.225 | --x
all_conditional                    | 0/3        |    894.499 |  1313.467 | --x
all_joint                          | 0/3        |    879.062 |  1422.725 | --x

Diagnostic timing/memory can appear for failed configurations. A missing speedup means the complete three-seed parity requirement was not met.
Exact tiles/warps/cache modes by seed and workload: /home/sashazli/MQP/Transformer-Acceleration-MQP/transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1/e2e_fp16/comparison/EXACT_SERVING_CONFIGS.csv

