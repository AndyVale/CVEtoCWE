from __future__ import annotations

import json
import csv
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import pandas as pd

from build_dataset.dataset.splitting import balanced_partition_indices


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_record(path: Path, cve_id: str, cwes: list[str], description: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "cveMetadata": {"cveId": cve_id},
        "containers": {
            "cna": {
                "descriptions": [{"lang": "en", "value": description}],
                "problemTypes": [
                    {"descriptions": [{"lang": "en", "description": cwe} for cwe in cwes]}
                ],
            }
        },
    }
    path.write_text(json.dumps(record), encoding="utf-8")


class DatasetBuilderCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.repo = self.root / "cvelistV5"
        self.cwe_csv = self.root / "1003.csv"
        self.output = self.root / "output"
        self.cwe_csv.write_text(
            "ID,CWE-ID,Name\n20,Improper Input Validation,Class\n"
            "79,Cross-site Scripting,Class\n",
            encoding="utf-8",
        )
        write_record(
            self.repo / "cves" / "2026" / "CVE-2026-0001.json",
            "CVE-2026-0001",
            ["CWE-20"],
            "  Improper input validation.\n\n\nMore detail.  ",
        )
        write_record(
            self.repo / "cves" / "2026" / "CVE-2026-0002.json",
            "CVE-2026-0002",
            ["CWE-79"],
            "Cross-site scripting in a web page.",
        )
        write_record(
            self.repo / "cves" / "2026" / "CVE-2026-0003.json",
            "CVE-2026-0003",
            ["CWE-20", "CWE-999"],
            "Input is accepted without validation.",
        )
        write_record(
            self.repo / "cves" / "2026" / "CVE-2026-0004.json",
            "CVE-2026-0004",
            ["CWE-999"],
            "Out-of-view weakness.",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def run_builder(
        self, output: Path, synthetic: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        command = [
                sys.executable,
                str(PROJECT_ROOT / "build_dataset" / "build_dataset.py"),
                "--cve-repo", str(self.repo),
                "--cwe-csv", str(self.cwe_csv),
                "--output-dir", str(output),
                "--seed", "42",
                "--train-percentage", "60",
                "--validation-percentage", "20",
                "--test-percentage", "20",
                "--keep-filtered",
            ]
        if synthetic is not None:
            command.extend(["--synthetic", synthetic])
        return subprocess.run(
            command,
            cwd=self.root,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_builder_cli_filters_and_writes_seeded_splits(self) -> None:
        result = self.run_builder(self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Matched CVEs: 3", result.stdout)

        filtered = pd.read_csv(self.output / "filtered.csv")
        self.assertEqual(len(filtered), 3)
        self.assertNotIn("CVE-2026-0004", set(filtered["cve-id"]))
        dual_label = filtered.loc[filtered["cve-id"] == "CVE-2026-0003", "cwe-ids-list"].iloc[0]
        self.assertEqual(json.loads(dual_label), ["CWE-20"])
        normalized = filtered.loc[
            filtered["cve-id"] == "CVE-2026-0001", "cve-description"
        ].iloc[0]
        self.assertEqual(normalized, "Improper input validation.\n\nMore detail.")

        split_ids: list[str] = []
        for name in ("train_dataset.csv", "val_dataset.csv", "test_dataset.csv"):
            frame = pd.read_csv(self.output / name)
            self.assertEqual(
                list(frame.columns), ["cve-id", "cve-description", "cwe-ids-list"]
            )
            split_ids.extend(frame["cve-id"].tolist())
        self.assertCountEqual(split_ids, filtered["cve-id"].tolist())

        second_output = self.root / "second-output"
        repeated = self.run_builder(second_output)
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        self.assertEqual(
            (self.output / "train_dataset.csv").read_bytes(),
            (second_output / "train_dataset.csv").read_bytes(),
        )

    def test_builder_appends_synthetic_rows_to_training_only(self) -> None:
        synthetic_dir = self.repo.parent / "synthetic"
        synthetic_dir.mkdir()
        synthetic_path = synthetic_dir / "chosen.csv"
        with synthetic_path.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.writer(output_file, lineterminator="\n")
            writer.writerow(["cve-id", "cve-description", "cwe-ids-list"])
            writer.writerow(["SCVE-20-000001", "Synthetic input validation flaw.", '["CWE-20"]'])

        result = self.run_builder(self.output, synthetic="chosen.csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        train = pd.read_csv(self.output / "train_dataset.csv")
        validation = pd.read_csv(self.output / "val_dataset.csv")
        test = pd.read_csv(self.output / "test_dataset.csv")
        filtered = pd.read_csv(self.output / "filtered.csv")
        self.assertIn("SCVE-20-000001", set(train["cve-id"]))
        self.assertFalse(validation["cve-id"].str.startswith("SCVE-").any())
        self.assertFalse(test["cve-id"].str.startswith("SCVE-").any())
        self.assertFalse(filtered["cve-id"].str.startswith("SCVE-").any())

    def test_builder_rejects_synthetic_paths_outside_adjacent_folder(self) -> None:
        result = self.run_builder(self.output, synthetic="../1003.csv")
        self.assertEqual(result.returncode, 2)
        self.assertIn("must be a CSV filename, not a path", result.stderr)

    def test_cli_keeps_cleaned_identical_descriptions_in_one_split(self) -> None:
        write_record(
            self.repo / "cves" / "2026" / "CVE-2026-0005.json",
            "CVE-2026-0005", ["CWE-20", "CWE-79"],
            "Improper input validation.\n\nMore detail.",
        )
        result = self.run_builder(self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        joined = []
        for split in ("train", "val", "test"):
            frame = pd.read_csv(self.output / f"{split}_dataset.csv")
            ids = set(frame["cve-id"])
            if "CVE-2026-0001" in ids or "CVE-2026-0005" in ids:
                self.assertTrue({"CVE-2026-0001", "CVE-2026-0005"} <= ids)
            joined.extend(frame.to_dict("records"))
        self.assertEqual(len(joined), 4)
        labels = {row["cve-id"]: json.loads(row["cwe-ids-list"]) for row in joined}
        self.assertEqual(labels["CVE-2026-0001"], ["CWE-20"])
        self.assertEqual(labels["CVE-2026-0005"], ["CWE-20", "CWE-79"])

    def test_balanced_split_spreads_supported_labels(self) -> None:
        frame = pd.DataFrame({
            "cwe-ids-list": [["CWE-20"]] * 3 + [["CWE-79"]] * 3,
        })
        partitions, warnings = balanced_partition_indices(
            frame,
            (Decimal("34"), Decimal("33"), Decimal("33")),
            (2, 2, 2),
            seed=7,
        )
        self.assertEqual(warnings, [])
        for indices in partitions:
            labels = {label for index in indices for label in frame.iloc[index]["cwe-ids-list"]}
            self.assertEqual(labels, {"CWE-20", "CWE-79"})


class UpdateCveListCliTests(unittest.TestCase):
    def test_update_cli_handles_local_upstream_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            remote = root / "remote.git"
            repo = root / "cvelistV5"
            subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
            subprocess.run(["git", "clone", str(remote), str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "checkout", "-b", "main"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Dataset Test"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "dataset-test@example.invalid"], check=True)
            (repo / "cves").mkdir()
            (repo / "cves" / ".keep").write_text("", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "initial"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "push", "--set-upstream", "origin", "main"], check=True, capture_output=True)

            contributor = root / "contributor"
            subprocess.run(
                ["git", "clone", "--branch", "main", str(remote), str(contributor)],
                check=True,
                capture_output=True,
            )
            subprocess.run(["git", "-C", str(contributor), "config", "user.name", "Dataset Test"], check=True)
            subprocess.run(["git", "-C", str(contributor), "config", "user.email", "dataset-test@example.invalid"], check=True)
            (contributor / "cves" / "new-record.json").write_text("{}", encoding="utf-8")
            subprocess.run(["git", "-C", str(contributor), "add", "."], check=True)
            subprocess.run(
                ["git", "-C", str(contributor), "commit", "-m", "upstream update"],
                check=True,
                capture_output=True,
            )
            subprocess.run(["git", "-C", str(contributor), "push", "origin", "main"], check=True, capture_output=True)

            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "build_dataset" / "update_cvelist.py"),
                    "--cve-repo", str(repo),
                ],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Updating CVE repository", result.stdout)
            self.assertTrue((repo / "cves" / "new-record.json").is_file())


if __name__ == "__main__":
    unittest.main()
