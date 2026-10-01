# CVE to CWE dataset

This command reads CVE JSON records from a local `cvelistV5` directory and keeps
CVEs with at least one CWE listed in `1003.csv`. It does not require Git
metadata by default.

Each output row has three columns:

- `cve-id`
- `cve-description` — trimmed and normalized to remove invisible control/format
  characters and collapse runs of three or more line breaks
- `cwe-ids-list` — a JSON array containing only the matching CWE IDs

Filtering to the IDs in `1003.csv` always applies. A CVE with both in-view and
out-of-view CWE labels is retained with only its in-view labels.

The split files are CSV. The CWE list column is encoded as JSON text inside
each CSV cell. After reading the cell, a two-CWE value looks like this:

```json
["CWE-20", "CWE-79"]
```

## Run

Install [uv](https://docs.astral.sh/uv/) and run from this directory:

```sh
uv run python build_dataset.py \
  --seed 42 \
  --train-percentage 80 \
  --validation-percentage 10 \
  --test-percentage 10 \
  --keep-filtered
```

If exactly two split percentages are provided, the third is calculated as the
difference from 100. For example, `--train-percentage 80 --test-percentage 20`
sets validation to 0%. If all three are supplied, they must sum to 100.

The defaults are a local `cvelistV5/` directory, `1003.csv`, and `output/`.
Without `--cve-repo`, the command searches next to the script and in the current
directory for a `cvelistV5/cves` directory (or a `cves` directory directly).
If none is found, it asks whether to clone the official CVE List into
`cvelistV5/` next to the script. Answering no stops the command. Use
`--cve-repo`, `--cwe-csv`, or `--output-dir` to change the paths.

Pass `--update-cves` to check the source repository's configured Git upstream
and run a fast-forward-only `git pull` when it is behind. This option requires
a valid Git checkout with an upstream branch configured.

The command always writes `train.csv`, `validation.csv`, and `test.csv` in the
output directory. `--keep-filtered` also writes `filtered.csv` before splitting.

`--enforce-balance` is optional. When supplied, it tries to distribute each CWE
label according to the requested split percentages while keeping the overall
split sizes fixed. It warns when a label has fewer CVEs than the number of
non-empty splits, or when overlapping labels prevent meeting its target quota.
Without this flag, the command uses the normal seeded random split.
