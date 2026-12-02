# Ax follow-up with independently audited numerical tolerances

Meta Ax 1.3.1 tunes LoRA for basketball and SMS spam, separately in FP16 mixed precision and FP32 with TF32 disabled. Attention/cache have small discrete search spaces and remain exhaustively measured. The completed earlier matrix is preserved unchanged.

## Ax budgets and selection

Two independent Ax experiments per task/precision:

1. 90 attempted screening trials, 1,200 sampled examples each. Sixteen Sobol initialization points followed by model-based Bayesian proposals. Batch choices 4/8/16 divide the example budget exactly.
2. 25 attempted full-budget trials, 9,600 examples each. Warm-start by actually retraining the top nine screening configurations at this budget, then let Ax propose the remaining configurations. Full-budget batch choices include 32.

Search rank {2,4,8,16,32}, alpha/rank {1,2,4}, log LR [1e-4,1e-3], attention/all projection targets, dropout [0,.1], weight decay [0,.1], and effective batch. Microbatch=min(batch,8). Length=128; padded length is not task context. Objectives are validation NLL only. The two budgets are never pooled into one surrogate. Failed/OOM trials consume attempts and are not treated as valid objective measurements. Trial proposals, completed measurements, and Ax optimizer state are persisted.

Confirm the top three full-budget candidates at seeds 42/43/44. Freeze the winner by mean validation NLL before test evaluation. Freeze the worst observed seed-42 full-budget candidate as the poor endpoint. Retrain endpoint/full-control seeds as necessary. The inherited full-fine-tuning control has a smaller prior search budget. This is an adaptive finite-budget search, not proof of global optimality. Earlier selection/test splits are reused and are not fresh confirmation datasets.

Then run the original 24 serving workloads, 27 off/best/poor combinations, and four additional joint serving selections. Off LoRA means the selected full-fine-tuning control. Attention/caching are serving factors, not attention-training sweeps. Calibration: three timings and a separate prompt stream. Confirmation: seven timings, three trained seeds. Natural task evaluation covers all states. SMS is a single-label decision without decode cache reuse; its cache benefit comes from the separate serving workloads.

## Numerical policy, fixed before Ax sees results

The earlier FP16 failures exposed differing rounding paths between eager and Triton. Eager FP16 is not mathematical ground truth. This follow-up uses **FP64 attention on the identical quantized Q/K/V**, casts its result to the operand dtype, and keeps the same model projection precision. It is an attention-arithmetic reference, not an end-to-end FP64 model.

Three separate checks:

- Kernel forward: elementwise `abs(error) <= .005 + .01*abs(FP64 reference)` for FP16; FP32 retains atol=rtol=3e-4. Gradient checks retain the previous separately disclosed preflight thresholds. Audit two independent random seeds, all eight tile/warp choices, irregular prefill sizes, short/long decode offsets, and operand scales .25/1/2. Deliberately corrupted outputs must fail.
- Whole-model prefill logits: finite FP16 outputs, relative L2 `norm(error)/max(norm(reference),1) <= .005`, and scaled max error `max(abs(error))/max(max(abs(reference)),1) <= .01`. These normalized norms are deliberately not elementwise allclose. FP32 retains elementwise atol=rtol=3e-4. Also record the original eager/logit 3e-4 gate separately.
- Serving outputs: exact complete greedy tokens must still match the same checkpoint's eager/no-cache output. Numerical tolerance does not excuse changed tokens.

These are predeclared **engineering acceptance limits**, not universal error bounds, a standardized FP16 tolerance, or statistical guarantees. They are not estimated from the earlier errors and are not loosened if an audit fails. Independent audit failure blocks expensive jobs. Kernel tests and full-model reference metrics are recorded so limits can be reviewed. Reference logits cover prefill; generated-token equality covers the complete requested continuation.

## Task quality remains a separate requirement

For every serving state and trained seed, compare primary task metric and validation loss with that same checkpoint's eager/no-cache state. All three seeds must have an absolute primary metric drop <=.01 (basketball primary correctness or SMS spam F1) and validation NLL increase <=.01. These descriptive margins are not statistical noninferiority confidence intervals. Poor LoRA intentionally changes task quality relative to best LoRA and is shown as a tradeoff, not called equivalent.

`NUMERICAL_GATES.csv` retains reference errors, exact tokens and legacy acceptance. `QUALITY_GATES.csv` records paired per-state quality acceptance. `ELIGIBLE_COMPARISONS.csv` suppresses ratios when a state fails either type of gate. Detailed inherited timing tables remain descriptive. The all-off model is separately full-tuned, so a cross-checkpoint speed ratio alone does not establish equal quality.

## Reproducibility and launch

Install Ax into this directory's isolated `.venv`, reusing `/home/sashazli/env_pytorch_312` Torch packages via a `.pth` file. Core package versions are frozen and verified by jobs. The existing Torch environment is not modified. Launch snapshots all sources, datasets, frozen plans, numerical policy, and version metadata. No submitted snapshots are edited.

```bash
.venv/bin/python -m unittest discover -s . -p 'test_*.py'
.venv/bin/python submit.py --out runs/NEW_ID
```

Stages: GPU numerical/API smoke -> Ax search -> endpoint preparation -> serving calibration -> frozen selection -> confirmation -> natural-task quality -> reports. Account `isp`, academic A30 GPUs, studies serial, at most two array tasks concurrently. Jobs are recorded immediately; never blindly repeat a partial submission. Reports distinguish complete artifact coverage from numerical/task acceptance. A failed gate blocks dependent work.

Official references: https://ax.dev/docs/tutorials/quickstart/ ; https://ax.dev/docs/recipes/experiment-to-json/ ; https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html .
