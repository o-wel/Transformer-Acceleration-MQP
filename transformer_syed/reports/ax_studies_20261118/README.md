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
