# Agent notes

## Agreed scope (2026-10-16)

- Review and modify `LoRA_CWE1003.ipynb` only. The removed notebook copy is out of scope.
- Fix leakage by grouping identical descriptions during splitting. Preserve distinct CVEs with near-duplicate descriptions; do not add fuzzy matching.
- Approximately distribute multi-label CVEs across the requested splits.
- Handle empty validation/test splits and restore checkpoint preprocessing consistently.
- Implement all five agreed inefficiency fixes: cache unpadded tokens and bucket by length; accumulate metrics on the device; add supported mixed precision; reuse the existing model for evaluation; throttle progress and save structured epoch metrics.
- Defer the synthetic-generation flow and CLI redesign until discussion with the user. The agreed direction is to split real CVEs first and use only real training data for generation, support counts, and prompt examples.
- Do not address the excluded experiment-log/configuration and dependency-installation findings (bugs 4 and 5 in the report).
- Do not implement the report's separate "possible improvements" (threshold tuning, F1 checkpoint selection, ablations, etc.) without a new request.
- Ask about unclear behavior before implementing it. Do not decide product/CLI semantics silently.
- Preserve unrelated user files and existing generated datasets. Do not run full fine-tuning or rebuild the full CVE corpus as part of routine verification.

## Planned commit groups

Use the existing git-log convention: `add: ...`, `update: ...`, or `fix: ...`, with a separate commit for each logical group. Stage only intended files and update this log in each implementation commit.

1. **Planning** — record scope, questions, implementation sequence, and validation.
2. **Dataset splitting** — keep exact-description groups within one split; distribute multi-label CVEs approximately; retain seed determinism, every original CVE row, existing optional per-CWE balancing, and useful warnings when grouping prevents exact quotas. Add regression tests and document the confirmed behavior.
3. **Notebook correctness** — handle zero-sized optional splits and checkpoint selection according to the user's confirmed policy; restore tokenizer and maximum length from checkpoint settings; reuse the trained model for evaluation rather than allocating another encoder. Verify preprocessing and checkpoint restoration.
4. **Data preparation performance** — tokenize once without padding; use deterministic length-aware batches with shuffled training batches; retain correct sample/target correspondence during evaluation. Measure padding and test complete coverage, reproducibility, and empty splits.
5. **Training-loop performance** — accumulate loss and F1 sufficient statistics on the device; add hardware-appropriate mixed precision and gradient scaling; throttle notebook progress; persist epoch metrics. Verify numerical agreement, gradient updates, and precision fallbacks with a small local model.

## Confirmed behavior

- Preserve every CVE row, keep each identical-description group wholly within one split, and allow approximate split sizes.
- Approximately balance multi-label CVEs on every build; prioritize this over optional per-CWE balancing.
- Require nonempty training and validation splits with a clear early error. Skip evaluation when test is empty.

## Validation plan

- Run the existing dataset/augmentation unit tests as a baseline, then relevant regression tests for changed behavior.
- Check no exact description crosses split boundaries, all original rows remain present once, near-duplicates remain distinct, requested empty splits stay empty, and seeds are reproducible.
- Check multi-label proportions and per-CWE support on representative fixtures, including duplicate groups, rare labels, and conflicting labels attached to identical text.
- Compile notebook code cells and execute meaningful small-model/cached-tokenizer checks without downloading a model or starting a full training run.
- Check metrics against an independent reference, tokenization caching and batch alignment, checkpoint prediction equivalence, and supported precision branches.
- Review each diff and commit each completed logical group. Record checks and remaining work below.

## Progress

- Initial inspection: commit subjects use `add:` and `update:` prefixes. No applicable `AGENTS.md` was found. Untracked `.DS_Store` and `notes.md` are unrelated and must not be committed.
- Planning file created before implementation, initially with pending behavior questions; the user's answers are recorded under Confirmed behavior. Synthetic redesign remains deferred.
- Planning committed as `833aeb8` (`add: plan dataset and fine-tuning fixes`).
- Baseline: 8 of 9 existing tests pass. The pre-existing updater test expects `Updating CVE repository`, while the command reports `Updated CVE repository`; preserve this unrelated failure rather than changing updater behavior here.
- Started the independent data-preparation group before the behavior-dependent splitting/correctness groups while awaiting the user's answers. Added unpadded token caching, seeded length buckets, and a padding-only collator; notebook training now sets the sampler epoch explicitly. Four focused tests pass (cache reuse, target alignment, coverage/seed behavior, padding reduction, and empty inputs).
- Offline check with the cached SecureBERT tokenizer: padded IDs/masks match the original tokenizer on a real batch. For 2,000 seeded training descriptions, padding decreased from 69.47% to 7.75% of positions (548,352 to 181,456 padded positions); this measures input reduction, not wall-clock speedup. All notebook code cells compile.
- Data preparation committed as `38d0ff3` (`update: cache tokenized CVEs and batch by sequence length`).
- User confirmed the behavior above. Synthetic flow/CLI redesign remains deferred.
- Training-loop performance implemented: device-side sufficient statistics; CUDA/MPS autocast selection with explicit overrides and an automatic float32 smoke fallback; FP16 gradient scaling with unscale-before-clipping; scheduler advances only after a real optimizer step. Progress is throttled and epoch summaries are saved as JSONL. Test probability tensors stay on the device until one final transfer.
- Eight training-helper/notebook checks pass, including independent metric arithmetic with uneven batches and absent classes, CPU BF16 backpropagation, overflow/scheduler behavior, mocked accelerator precision selection, and a three-epoch tiny-encoder run that writes checkpoints/metrics while preserving frozen weights. CUDA and MPS execution/performance cannot be tested in this tool environment (both accelerators are unavailable).
- Training-loop performance committed as `e459ebe` (`update: streamline training metrics and enable mixed precision`).
- Dataset splitting implemented: exact equality of cleaned descriptions defines indivisible groups; every original row/label set is preserved; no fuzzy matching. All builds prioritize single-label/multi-label quotas, with optional per-CWE balancing secondary. Zero-target splits stay empty. CLI reports actual counts and warns about approximate quotas/sizes.
- Dataset verification: six grouped-splitting regression tests, five builder tests, and four unchanged augmentation tests pass. In-memory audit of all 164,721 existing filtered rows gives 131,777/16,472/16,472 rows with zero exact-text overlap and multi-label shares of 8.0014%/8.0015%/8.0015% in both modes. Optional CWE balancing emits three warnings for unsatisfied secondary quotas. Existing CSVs were not rewritten.
- Dataset splitting committed as `1147091` (`update: group identical descriptions and prioritize multi-label split balance`).
- Notebook correctness implemented: required training/validation splits fail early with clear errors; empty test evaluation is skipped. Checkpoints persist actual model configuration and tokenizer files; evaluation validates the existing encoder, restores adapter/head weights in place, restores maximum length and tokenizer, and tokenizes test descriptions only at that point. Pooling reductions stay in float32 during autocasting.
- Ten training/notebook checks now pass, including empty-split handling and a tokenizer/checkpoint prediction round trip with deliberately changed weights/preprocessing, no second encoder allocation, and rejection of a mismatched base revision. A BF16 decision-boundary regression avoids rounding negative logits into positive predictions; exported probabilities are computed in float32.
- Final verification: 26 tests run, 25 pass, and only the pre-existing updater status-message assertion fails. All notebook code cells compile. A separate tiny actual ModernBERT encoder passes CPU BF16 forward/backward checks with finite trainable gradients and no gradients on frozen base weights. No full fine-tuning, model download, synthetic request, or generated-CSV rewrite was performed.

## Next steps

- Discuss the synthetic-generation flow and CLI before changing it. Decide how the generation command receives the real training split and how generated rows are written/appended without changing validation/test files.
- After that agreement, rework the generator so prompt examples and per-CWE support counts come exclusively from real training rows. Preserve the agreed one-CWE request isolation and add tests proving validation/test descriptions never reach the generator.
- Decide how to handle existing synthetic files that lack training-split provenance, then regenerate the real splits and training-only synthetic data under the agreed flow. Current on-disk CSVs still predate these fixes.
- Benchmark accelerator mixed precision and training throughput on the actual training machine when available; this environment exposes CPU only.

## Follow-up: CWE CSV loading (2026-10-19)

- Reported notebook failure: at first inspection the CSV header was `ID  `, so selecting the literal `ID` failed. The padded export also put whitespace before quoted fields, requiring `skipinitialspace=True` for correct parsing.
- Plan: use the existing shared first-column CWE-ID loader in the notebook, update shared CSV readers to recognize quoted fields after delimiter spacing, and preserve numeric label ordering and the 130-label assertion.
- Verify ordinary and whitespace-padded/BOM exports, quoted commas in CWE definitions, and the notebook's initialization cell. Check the actual local CSV loads all 130 labels. Preserve the user's uncommitted `1003.csv` changes and commit only the loader/notebook fix, regression checks, and these notes.
- Implemented: the notebook now uses the shared first-column identifier loader; both shared CWE readers accept delimiter spacing before quoted fields. Added regression cases for standard and padded/BOM exports, quoted commas, and execution of the notebook initialization cell with all 130 labels.
- A later inspection found `1003.csv` back to its committed formatting with no git diff; the agent did not write to that file and cannot determine what changed its formatting. Actual local CSV and notebook initialization load all 130 labels successfully.
- Verification: 29 tests run, 28 pass, and only the previously documented updater status-message assertion fails. Notebook code cells compile. No model download or full fine-tuning was run.

## Follow-up: Colab training/validation gap (2026-10-19)

- User reports a Colab epoch-1 run with 8,251 batches: training loss 0.0883 and micro/macro/weighted F1 0.5183/0.2741/0.5739; validation loss 0.1704 and F1 0.2818/0.0172/0.1499. The local notebook's saved run is interrupted and its metrics log is empty; it is not evidence for the Colab model's final state.
- User confirmed Colab copied the existing CSVs. Those files predate the splitting fixes: training has 9.54% multi-label rows versus 1.78% in validation; 964 validation rows share exact descriptions with training. The new splitting code has not been applied to these files.
- The imbalance is a confirmed input problem, but it does not establish the cause of macro-F1 collapse across most labels. Training metrics are computed online over changing weights and cannot establish how the final epoch-1 model performs on training rows.
- Local checks: scheduler advances once per optimizer step; token/target pairing and F1 arithmetic have existing regression coverage. Current rates are 5e-4 for adapters and 5e-3 for the head; optimization instability remains a hypothesis, not an established bug.
- Plan: add a notebook preflight check enforcing the already-agreed exact-description separation, with a clear instruction to rebuild old CSVs. Verify overlapping inputs fail before model loading and near-duplicates remain allowed. Preserve user-saved notebook outputs and existing data files; commit only source changes, regression checks, and these notes.
- Requested from Colab: final-model evaluation on 32 training batches in eval mode, plus GPU/precision/runtime versions. Use that evidence to distinguish genuine generalization failure from optimization/precision instability before changing training settings. Synthetic-generation redesign remains deferred.
- User lost the Colab session, so the final-model probe cannot be performed. Do not attribute the observed gap conclusively to overfitting, precision, or learning rates. User requested the builder command to regenerate real CSVs next.
- Preflight implemented and verified: the existing CSVs are rejected before model loading because train/validation share 765 distinct descriptions; exact-overlap and near-duplicate regression cases pass. All 12 training/notebook helper tests pass. Existing CSVs, saved training artifacts, and user-generated notebook outputs were preserved.

## Experiment: sigmoid focal loss (2026-10-23)

- User requested a small notebook change to try focal loss and distinguish the saved model by name.
- Plan: add a self-contained, multi-label sigmoid focal loss with configurable `FOCAL_GAMMA = 2.0`, retaining the current positive-class weights. Compute the focal factor from unweighted probabilities, multiply the elementwise weighted BCE, and average. Use float32 loss arithmetic under autocast. No new dependency or other training-hyperparameter change is needed.
- Include `focal_g2` (derived from the configured gamma) in the checkpoint stem, so its best checkpoint, tokenizer directory, and metrics log all use distinct names. Record the loss configuration with checkpoints and epoch metrics.
- Verify gamma=0 matches weighted BCE, gamma=2 downweights easy examples and uses the correct factor with positive weights, extreme logits/backpropagation remain finite, and the tiny notebook run saves/restores the renamed focal checkpoint.
- Preserve the user's saved notebook outputs and the unrelated staged `notes.md`; commit only the focal experiment source, focused tests, and these notes.
- Implemented in the notebook: positive-weighted sigmoid focal loss with gamma 2, float32 loss arithmetic, a `focal_g2` filename tag, and loss metadata in checkpoints/metrics. Optimizer settings and model architecture are unchanged.
- Verification: all 16 training/notebook helper tests pass, including four focal-loss checks and the tiny training/save/reload integration. Notebook code cells compile. No full fine-tuning or comparison of trained-model performance was run.

## Follow-up: ROC plotting (2026-10-23)

- User requested a ROC plotting cell. The focal experiment has been renamed to `LoRA_CWE1003_focal.ipynb`; its existing cell sources match the committed notebook. Use that current filename and preserve saved execution outputs.
- Plan: append one cell after test evaluation, reusing continuous `all_probabilities` and aligned `all_labels` without another model pass. Plot micro ROC over all CVE/CWE pairs, a macro ROC over CWEs with both positive and negative examples, the chance baseline, and the micro operating point at 0.5. Report excluded labels and skip empty test data. Add matplotlib to notebook installation.
- Verify the cell offline with small score/label fixtures, including absent/constant labels and an empty test split, and compile the notebook sources. Commit the source change and these notes using the existing convention, preserving unrelated staged files and user execution outputs.
- Implemented the final plotting cell and matplotlib installation. Macro interpolation preserves both sides of vertical ROC steps; its plotted area agrees with mean per-CWE AUC. The prediction threshold remains 0.5.
- Verification: offline fixtures pass for known AUC/threshold coordinates, labels with no positives/no negatives, no eligible macro labels, a single-class pooled target, and empty test data. All notebook code cells compile; the rendered fixture plot was inspected. No training or model inference was run.
- Commit the notebook under its current focal filename, carrying the existing rename but staging only source changes against the previous notebook. Keep user execution outputs in the working file and leave unrelated staged `notes.md` untouched.

## Evaluation scripts (2026-10-27)

- Approved plan: add standalone validation comparison and single-experiment test CLIs, with a shared helper reproducing the saved notebook architecture. Preserve both notebooks and all existing results/data.
- Discover `results/<name>/saved_models` experiments; require one `.pth`/`.pt` checkpoint. Restore saved architecture, labels, tokenizer, and truncation settings, warning for unpinned base revisions. Use float32 inference in evaluation mode, batch size 32, and automatic CUDA/MPS/CPU selection.
- Search one shared threshold on validation predictions using 0.00–1.00 in steps of 0.01, maximizing weighted F1 and resolving ties toward the higher threshold. Apply it to train/validation metrics (precision/recall/F1, micro/weighted/macro).
- Rebuild `results/validation.json` each evaluation run, storing experiment-keyed thresholds, checkpoint hashes, split fingerprints/counts, and metrics; write atomically after each completed experiment. Print comparison tables and support report-only mode.
- `test.py <name>` must use that experiment's stored threshold, reject missing/stale checkpoint records, evaluate only test data, and leave validation results unchanged. Both CLIs accept directory, batch-size, and device options.
- Implementation sequence: shared loading/inference/metrics and CLIs; optional dependency extra and usage documentation; focused offline tests; review and one logical feature commit under the existing convention.
- Verification: grid search versus brute force, metric agreement with sklearn, ties/absent labels/empty inputs, tiny checkpoint round trip, both CLI flows and comparison persistence, stale checkpoints and invalid layouts. No full training or full-dataset inference.
- Implemented shared checkpoint-compatible loading, float32 inference, batched metric accumulation, grid selection, atomic comparison persistence, report-only mode, and test threshold reuse. Added usage documentation and a locked optional `evaluation` dependency extra.
- All 12 focused tests pass, including actual subprocess entrypoints from outside the repository, notebook-format tiny-model prediction equivalence, independent sklearn references, partial-run persistence, and invalid inputs. Both CLI help commands, source compilation, diff checks, and dependency-lock consistency pass.
- Read-only metadata checks accept all nine current experiment checkpoints (ranks 8, 12, and 16). No real encoder download, full-dataset inference, training, notebook edits, or saved-artifact changes were performed.

## Evaluation performance (2026-10-27)

- User reports slow evaluation and permits omitting training evaluation if needed. Local data has 137,549 training rows versus 17,194 validation rows; training contributes about 89% of evaluated examples. No accelerator is available for local performance measurements.
- Plan: merge restored LoRA updates into frozen linear weights in memory for inference; retain original checkpoint files. Avoid per-batch accelerator-to-CPU synchronization for train/test metrics, and transfer accumulated validation scores once. Replace 101 full threshold scans with score-bin histograms while preserving the exact 0.01 grid, inclusive comparisons, and higher-threshold tie rule.
- Add optional `--skip-train` to avoid loading/tokenizing/evaluating training data. Preserve the default train+validation workflow; store null training metrics/fingerprint and render skipped metrics explicitly. Continue supporting existing comparison JSON and test threshold reuse.
- Verify merged/unmerged predictions with nonzero adapters, histogram selection against brute-force boundary cases, device-side metric agreement, skipped training with no training CSV, report-only and test compatibility, and non-finite output rejection. Measure only focused CPU component benchmarks; do not run full-dataset inference or claim end-to-end accelerator speedups.
- User confirms evaluation runs on their Mac GPU and most time is in the training pass. Added `--skip-train` as the fast comparison command; the default retains train+validation evaluation.
- Implemented all three optimizations and backwards-compatible reporting of null training results. All 16 focused tests pass, including merged nonzero adapter predictions, threshold rounding immediately around grid boundaries, no-training-file evaluation, test threshold reuse, and delayed non-finite-logit rejection.
- CPU component benchmarks on synthetic inputs: median threshold-search time for 17,194 x 130 scores decreased from 0.5667 s to 0.1346 s (4.21x), selecting the same threshold. A representative rank-12 768-to-2304 linear layer decreased from 2.811 ms to 2.127 ms (1.32x) after merging. These are component measurements, not end-to-end Mac GPU speedups. No full-dataset inference was run.

## Validation report metadata cleanup (2026-10-27)

- User requested removing redundant `label_ids` from validation JSON. Plan: omit only that output field; inference continues to use the mapping stored in each checkpoint. Existing reports remain readable. No local `results/validation.json` exists to clean up.
- Verify with the existing JSON/report-only and saved-threshold test cases, then commit this small change. Preserve notebooks, checkpoints, and unrelated user files.
- Removed the JSON field. Both existing targeted tests pass, covering report generation/readback and test evaluation using the saved threshold. No full-dataset evaluation was run.

## Per-label validation thresholds (2026-10-27)

- User requested a separate threshold per label, selected on validation data. Plan: add `--threshold-mode per-label`, retaining global mode as the default and the existing 0.01 grid/higher-threshold tie rule. Weighted F1 separates into fixed-support-weighted per-label F1 objectives, so each column can be optimized independently with the existing histogram counts and no extra model passes.
- Store the scalar or vector in the existing `threshold` field and record the mode. Vectors follow the checkpoint's label order; do not reintroduce redundant label IDs into JSON. Labels without validation positives select 1.00 under the existing tie rule. Report vector mode concisely and let test evaluation automatically reuse either format.
- Preserve float32 threshold-boundary behavior when broadcasting vectors in NumPy and PyTorch. Validate vector shape, bounds, and finiteness. Verify per-label optima against brute force, weighted-F1 optimality against a global threshold, score boundary handling, and end-to-end JSON/report/test reuse while retaining scalar compatibility. No full-dataset inference or notebook changes.
- Implemented optional per-label mode, vector-aware metrics/reporting, automatic test reuse, and scalar compatibility. Vectors are stored in checkpoint label order without a redundant label-ID field.
- All 21 focused tests pass, including independent per-label brute-force references, an example where different cutoffs improve weighted F1, inclusive float32 boundary handling, vector shape validation, and JSON/report/test round trips. CLI help and diff checks pass. No real model evaluation or training was run.
