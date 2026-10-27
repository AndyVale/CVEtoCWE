# CVE to CWE dataset

The `build_dataset` package provides two commands for working with CVE List V5:

- `build_dataset/build_dataset.py` filters CVE records to the CWE IDs in
  `1003.csv` and creates seeded train, validation, and test CSVs.
- `build_dataset/update_cvelist.py` fetches the configured upstream and
  fast-forwards a local CVE List checkout when it is behind.

The builder does not require Git metadata unless you run the updater. Each
dataset row has three columns:

- `cve-id`
- `cve-description` — trimmed and normalized to remove invisible control/format
  characters and collapse runs of three or more line breaks
- `cwe-ids-list` — a JSON array containing only the matching CWE IDs

Filtering to the IDs in `1003.csv` always applies. A CVE with both in-view and
out-of-view CWE labels is retained with only its in-view labels. The CWE list
column is JSON text inside each CSV cell, for example:

```json
["CWE-20", "CWE-79"]
```

## Build the dataset

Install [uv](https://docs.astral.sh/uv/) and run from the repository root:

```sh
uv run python build_dataset/build_dataset.py \
  --seed 42 \
  --train-percentage 80 \
  --validation-percentage 10 \
  --test-percentage 10 \
  --keep-filtered
```

The same command can be run as a module with
`uv run python -m build_dataset.build_dataset`.

If exactly two split percentages are provided, the third is calculated as the
difference from 100. For example, `--train-percentage 80 --test-percentage 20`
sets validation to 0%. If all three are supplied, they must sum to 100.

The defaults are a local `cvelistV5/` directory, `1003.csv`, and `data/` at
the repository root. Without `--cve-repo`, the command searches the repository
root and current directory for a `cvelistV5/cves` directory (or a `cves`
directory directly). If none is found, it asks whether to clone the official
CVE List into `cvelistV5/` at the repository root. Answering no stops the
command. Use `--cve-repo`, `--cwe-csv`, or `--output-dir` to change the paths.

The builder writes `train_dataset.csv`, `val_dataset.csv`, and
`test_dataset.csv` in `data/`, matching the filenames loaded by
`LoRA_CWE1003.ipynb`. Use `--output-dir` to select a different directory.
`--keep-filtered` also writes `filtered.csv` before splitting.

Every build keeps rows with identical cleaned descriptions together in one
split. All CVE rows and their individual labels are preserved. Different
descriptions, including near-duplicates belonging to different CVEs, are
independent; no fuzzy matching or label merging is performed. Seeded assignment
approximately distributes single-label and multi-label CVEs according to the
requested percentages. Identical-description groups can prevent exact split
sizes or quotas, in which case the builder reports the targets and actual counts.
Splits with a target size of zero stay empty.

`--enforce-balance` is optional. It additionally tries to distribute each CWE
label according to the requested percentages, after prioritizing intact
description groups and single-label/multi-label quotas. It warns when a label
has fewer CVEs than the number of non-empty splits or when these constraints
prevent meeting its quota. Rebuild old CSVs to apply the new splitting behavior.

## Update CVE List V5

Run the updater separately before building if you want to fetch the upstream:

```sh
uv run python build_dataset/update_cvelist.py
```

Pass `--cve-repo PATH` to use a particular checkout. The updater requires a Git
checkout with an upstream branch configured and only performs a fast-forward
update. The builder itself reads a local CVE directory and does not update it.

The commands show `tqdm` progress bars while checking repository update phases,
reading CVE records, balancing split assignments, counting CWE support, and
writing dataset files, and generating synthetic examples one CWE at a time.
Progress bars are displayed in interactive terminals.

## Generate synthetic examples

The standalone augmentation command makes one isolated Chat Completions request
for each in-view CWE below the threshold. It supplies that CWE's name,
description, and up to five real descriptions for the same CWE. Classes without
real examples use their CWE definition only. Requests are separated by 15
seconds, and the generated examples are written to a new CSV in the `synthetic/`
folder adjacent to the selected `cvelistV5/` checkout.

The endpoint URL, model, thresholds, and output filename are explicit CLI
arguments. For the Gemini OpenAI-compatible endpoint, an example invocation is:

```sh
uv run python build_dataset/data_augmentation.py \
  --key "$GEMINI_API_KEY" \
  --model gemini-3.1-flash-lite \
  --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
  --max-cwe-examples 10 \
  --target-examples 50 \
  --output-filename gemini_synthetic.csv
```

The API key is read from `--key` and is not written to the dataset or source
files. The model must return exactly the number of descriptions needed to reach
the target; the command rejects malformed or incomplete responses. It never
reads other files in `synthetic/`, and it refuses to overwrite the requested
output filename. The OpenAI SDK uses Gemini's documented Chat Completions
compatibility endpoint ([Google documentation](https://ai.google.dev/gemini-api/docs/openai)).

Generated rows use the existing three-column CSV schema and IDs such as
`SCVE-79-000001`. To add one generated file to training only:

```sh
uv run python build_dataset/build_dataset.py \
  --seed 42 \
  --train-percentage 80 \
  --validation-percentage 10 \
  --test-percentage 10 \
  --synthetic gemini_synthetic.csv
```

The builder resolves the name only within the adjacent `synthetic/` folder,
validates the synthetic IDs and in-view CWE labels, and appends those rows to
`train_dataset.csv` after splitting real CVEs. `val_dataset.csv`,
`test_dataset.csv`, and the optional `filtered.csv` contain real CVEs only.

## Run tests

```sh
uv run python -m unittest discover -s tests -v
```

## Fine-tuning

Run `LoRA_CWE1003.ipynb` from the repository root with the prepared files in
`data/`. Fine-tuning requires nonempty training and validation splits; an empty
test split is supported and skips test evaluation. The notebook validates this
before loading the model.

Its data helpers in `training_utils.py` tokenize each split once,
cache unpadded token IDs in memory, and pad only when constructing a batch.
Training batches group similar sequence lengths and shuffle between epochs
using the configured seed. Validation and test batches use a deterministic
length order; each description stays paired with its original labels.

The training loop accumulates loss and F1 statistics on the selected device,
then transfers summaries at epoch boundaries. `PRECISION = "auto"` selects
mixed precision on supported CUDA/MPS devices and keeps CPU training in
float32. A batch smoke check falls back to float32 if automatic mixed precision
is unsupported for the model. Set `PRECISION = "float32"` to disable it, or
explicitly choose `"float16"` or `"bfloat16"`. FP16 gradients are scaled and
unscaled before clipping; skipped optimizer updates do not advance the scheduler.
CUDA/MPS precision selection has CPU-based regression coverage, but accelerator
performance must be measured on the training machine.

Progress updates are limited to once every two seconds. Each epoch also writes
loss, F1, sample counts, and precision to a `.metrics.jsonl` file alongside its
checkpoint in `saved_models/`.

Best checkpoints include the model identity/configuration, maximum token length,
and a reference to tokenizer files saved next to them. Evaluation checks that the
existing encoder matches, restores its adapter/classifier weights in place, and
loads the saved tokenizer and maximum length. Test tokenization happens only
then, using the restored preprocessing. Keep the accompanying `.tokenizer/`
directory with its checkpoint when moving it.

The training-helper tests require PyTorch and are skipped when it is absent.

## Compare saved models on validation data

Install the optional inference dependencies (no training is performed):

```sh
uv sync --extra evaluation
```

Organize experiments under the repository's `results/` directory:

```text
results/
  experiment_name/
    saved_models/
      model.best.pth
      model.tokenizer/
```

Each experiment's `saved_models` directory must contain exactly one `.pth` or
`.pt` checkpoint. Its tokenizer directory must have the name recorded in the
checkpoint. Metrics logs and other files are ignored. The scripts support the
LoRA/classifier checkpoints produced by these notebooks, using their saved
architecture, label order, tokenizer, and maximum input length. The pretrained
encoder is loaded separately from the local Hugging Face cache or downloaded
when needed. Older checkpoints without a pinned encoder revision produce a
warning because their original base revision cannot be guaranteed.

From the repository root, run:

```sh
uv run --extra evaluation python evaluation.py --skip-train
uv run --extra evaluation python evaluation.py --report-only
uv run --extra evaluation python test.py experiment_name
```

`evaluation.py` evaluates every immediate experiment directory containing
`saved_models`, in name order. For each checkpoint, it predicts the validation
split once and searches thresholds from 0.00 to 1.00 in increments of 0.01. It
selects one threshold shared by all labels, maximizing validation weighted-F1;
ties select the higher threshold. Predictions use `score >= threshold`.
Threshold selection uses validation **examples**, not validation loss.

To select a separate threshold for every CWE, use:

```sh
uv run --extra evaluation python evaluation.py --skip-train --threshold-mode per-label
```

Each label's F1 is maximized independently on the same 0.01 grid. This also
maximizes validation weighted-F1 because label supports are fixed. Higher
thresholds win ties; labels without validation positives therefore receive
1.00. Per-label thresholds can overfit rare validation labels, so improvement
on validation does not guarantee improvement on test.

In per-label mode, the JSON `threshold` value is a vector in the checkpoint's
label order; no separate label-ID list is written. Reports display `per-label`,
and `test.py` automatically validates and reuses the saved vector. Global mode
remains the default, and older scalar-threshold reports remain compatible.
As with global mode, a new evaluation rebuilds `validation.json`.

The selected threshold is applied to both train and validation data in
model evaluation mode. Precision, recall, and F1 are reported with micro,
weighted, and macro averaging, including every checkpoint label. Undefined
metrics are zero. These training metrics describe the restored checkpoint,
unlike online training metrics accumulated while weights are changing.

For faster model comparison, use `--skip-train`. It selects the threshold and
computes validation metrics without reading, tokenizing, or evaluating the
training split. Training metrics and their dataset fingerprint are saved as
`null` and displayed as `--`; the test command works with either report format.
Without this flag, training evaluation remains enabled. With an 80/10/10 split,
skipping training removes about 89% of the examples evaluated by this command;
actual elapsed-time savings depend on sequence lengths and loading overhead.

Both scripts merge LoRA updates into the base linear weights in memory before
inference, avoiding separate adapter computations on each batch. Checkpoint
files are unchanged. Train/test metric counts remain on the inference device
until each split finishes; validation scores are transferred to the CPU once.
Threshold search uses score histograms rather than scanning every prediction
101 times, retaining the same threshold grid and tie rule. Merging changes
floating-point operation order, so tiny rounding differences are possible.

Every evaluation run rebuilds `results/validation.json` from an empty mapping.
Each experiment name maps to its selected threshold, checkpoint hash/settings,
dataset hashes/counts, and train/validation metrics. Writes are atomic after
each completed experiment. If a later experiment fails, completed entries are
preserved and the command exits with an error. Three comparison tables are
printed, one per averaging method, each sorted by validation F1 descending.
`--report-only` displays existing results without loading models or modifying
that file.

`test.py` evaluates only the named experiment on test data. It requires a saved
validation result and rejects a changed checkpoint. It reuses the selected
threshold without tuning on test data, prints the same nine aggregate metrics,
and does not modify `validation.json`.

Both commands accept `--results-dir`, `--data-dir`, `--batch-size` (default 32),
and `--device` (`auto`, `cpu`, `cuda[:index]`, or `mps`). Default directories are
relative to the scripts' repository, regardless of the working directory.
Inference uses float32; automatic device selection prefers CUDA, then MPS, then
CPU. Data files are `train_dataset.csv`, `val_dataset.csv`, and
`test_dataset.csv`, with the existing dataset schema. Empty required splits and
labels absent from the checkpoint mapping are rejected. Model artifacts and
CSV files are never rewritten.
