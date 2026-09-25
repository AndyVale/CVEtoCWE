# CVE to CWE dataset

This command reads CVE JSON records from a local `cvelistV5` checkout, updates
that checkout from its configured Git upstream, and keeps CVEs with at least
one CWE listed in `1003.csv`.

Each output row has three columns:

- `cve-id`
- `cve-description`
- `cwe-ids-list` — a JSON array containing only the matching CWE IDs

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

The default paths are `cvelistV5/`, `1003.csv`, and `output/`. Use `--cve-repo`,
`--cwe-csv`, or `--output-dir` to change them. The repository must be a Git
checkout with an upstream branch configured. The command fetches its upstream
and runs a fast-forward-only `git pull` when it is behind.

The command always writes `train.csv`, `validation.csv`, and `test.csv` in the
output directory. `--keep-filtered` also writes `filtered.csv` before splitting.
