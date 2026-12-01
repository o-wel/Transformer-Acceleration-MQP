# E2E restaurant descriptions: tuning and three-method integration

The active study now uses **Ax Bayesian optimization**, warm-started from the original grid. See [AX_PROTOCOL.md](AX_PROTOCOL.md) and `ACTIVE_RUN.json`. The staged-grid protocol below describes the preserved predecessor run. New Ax submissions use `submit_ax.py`; they retain the same data, scoring and strict numerical gates.

This isolated extension tests GPT-2 factual generation on pinned cleaned E2E data. All prior studies are preserved. The contribution is empirical integration of LoRA, the same custom FA1-derived attention prototype, and KV caching, including dependence on hyperparameters. Dramatic gains, a universal optimum, or a win for combining all three are not assumed.

## Data and correctness

The upstream sources and exact commits/checksums are in `vendor/PROVENANCE.json`. Official cleaned train/development/test splits are disjoint by canonical meaning representation (MR). Seed 20261116 chooses 1,200/200/200 unique MRs; a seeded reference per MR supplies answer-only token supervision and validation NLL. All available length-eligible references are retained. Encodings fit 256 tokens without truncating input facts or target text. Training-length ablations add padding, not extra real context.

Generation produces at most 96 tokens, scored through EOS. Correctness uses the established E2E slot-error engine: missing, added, incorrect and repeated attributes, slot coverage, and semantic-exact description fraction. Different wording can pass; exact reference strings are not required. This is a heuristic scorer and does not prove arbitrary factuality or fluency. The scorer recognizes 99.92%/100%/100% of the chosen training/validation/test references as semantically exact; these checks describe scorer compatibility, not model quality. Human audit CSVs are exported and explicitly remain unreviewed. No LLM judge is silently treated as ground truth.

## Search and adaptation

Run FP32 first with TF32 off. The FP16 smoke job depends on the final COMPLETE FP32 report job, after training, serving, natural held-out evaluation and report verification. FP16 means autocast with FP32 master weights, gradients, optimizer state and stable reductions; it is not native-half parameter storage.

The matched staged search retains the earlier structure: 90 rank (2/4/8/16/32), scale (1/2/4), AdamW LR (1e-4/3e-4/1e-3), attention-only/all-projection combinations screened for 1,200 examples; the top nine restart from pretrained weights for 9,600 examples; dropout (0/.05/.1) x weight decay (0/.01/.1); effective batch (4/8/16/32), microbatch (1/2/4/8) and padded length (256/384/512). Top-three unique candidates are confirmed on seeds 42/43/44. Three learning rates tune the full-fine-tuning control, with its selected rate confirmed on seeds 43/44. Full tuning receives fewer search candidates, which limits method-only comparisons.

Selection uses three-seed mean validation answer-token NLL; semantic generation metrics are reported separately. Fixed seeds and flattened example schedules, token-weighted accumulation, clipping at norm 1, pretrained embedding/attention/residual dropout 0.1 (adapter dropout swept separately), finite successful-update checks, and four validation checkpoint opportunities follow the earlier engine. Equal example budgets need not mean equal optimizer updates. Learning rate is investigated through matched triplets fixing the remaining core-grid settings; other patterns remain descriptive finite-grid findings. AdamW itself is held fixed.

## Integration and user priorities

Freeze full control / best observed LoRA / poor observed full-budget LoRA from validation, then confirm all three on three seeds. Attention and cache are serving factors; this is not a joint training-attention search. Calibrate eager + eight custom tile/warp settings against off/dynamic/request-sized-static/full-context-static cache across 24 workloads. Independent attention and cache choices and paired choices use separate calibration/confirmation prompt streams and randomized order.

Confirm 27 off/best/poor combinations plus four joint selections: 2,592 calibration and 2,232 confirmation cells per precision. Each confirmed case uses two warmups and seven measured repetitions. All 31 states receive natural E2E test evaluation on all three seeds (93 quality records). Off LoRA means task-adapted full fine-tuning, not untouched GPT-2.

Serving preserves the strict atol=rtol=3e-4 logit and complete greedy-token parity gate. Failed cells are diagnostic, not quality-preserving speed evidence; FP16 failures seen previously are not hidden or given a relaxed gate. Complete means coverage, not every backend passing. Natural descriptions establish task quality; synthetic prompts isolate workload-length effects. Tuning and inference costs remain separate; isolated speedups are not multiplied.

Reports provide Markdown/HTML/PDF, raw trials/repetitions, 27-state tables, best/worst NLL spreads, exact configs, and `JOINT_VS_INDIVIDUAL.csv`. `LR_SENSITIVITY.csv` quantifies learning-rate effects in matched triplets. `TRAINING_PARETO.csv` separates validation NLL, total update compute and peak allocated memory within each adaptation method; `PRIORITY_PROFILES.csv` shows fastest/lowest-memory candidates at 0%, 10% and 25% relative NLL allowances (not established acceptable semantic losses). Report possible gains, slowdowns and failure patterns equally. Three-seed variability is not a dataset confidence interval; within-allocation timing repeats are not independent hardware replications.

## Execution

From the repository root, activate the existing Torch environment and load the Slurm module:

```bash
source /etc/profile.d/modules.sh
module load slurm
source "$HOME/MQP/Torch/setup.sh"
python -m unittest discover -s transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants -p 'test_*.py' -v
python transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/submit.py --out transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/NEW_ID
python transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/status.py transformer_syed/minGPT/experiments/flash_attention/results/e2e_restaurants/runs/NEW_ID
```

Submission freezes source/data/plan hashes, writes each scheduler ID immediately, serializes precisions and limits GPU arrays to two concurrent jobs on the existing academic A30 partition/account. Failure cancels invalid dependents. Never edit a submitted snapshot or blindly repeat a partially successful submission; preserve diagnostic artifacts and make a new snapshot for code corrections. Reports remain PARTIAL until required measurements exist.

No poster is generated: the current deliverable is the experiment and evidence/report package, suitable for a later D-term presentation.
