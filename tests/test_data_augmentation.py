from __future__ import annotations

import contextlib
import csv
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from build_dataset.augmentation.cli import parse_args
from build_dataset.augmentation.generator import augment_dataset, create_openai_client
from build_dataset.common.errors import DatasetError


def write_record(path: Path, cve_id: str, cwe_id: str, description: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "cveMetadata": {"cveId": cve_id},
        "containers": {
            "cna": {
                "descriptions": [{"lang": "en", "value": description}],
                "problemTypes": [
                    {"descriptions": [{"lang": "en", "description": cwe_id}]}
                ],
            }
        },
    }
    path.write_text(json.dumps(record), encoding="utf-8")


class FakeOpenAICompatibleClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        messages = kwargs["messages"]
        prompt = messages[1]["content"]
        count = int(re.search(r"Generate exactly (\d+)", prompt).group(1))
        cwe_id = re.search(r"Target CWE: (CWE-\d+)", prompt).group(1)
        content = json.dumps({
            "descriptions": [
                f"Synthetic description for {cwe_id}, variant {index}."
                for index in range(1, count + 1)
            ]
        })
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class DataAugmentationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.repo = self.root / "cvelistV5"
        self.cwe_csv = self.root / "1003.csv"
        with self.cwe_csv.open("w", encoding="utf-8", newline="") as output_file:
            writer = csv.writer(output_file, lineterminator="\n")
            writer.writerow([
                "ID", "CWE-ID", "Name", "Weakness Abstraction", "Status", "Description"
            ])
            writer.writerow(["20", "Input Validation", "Class", "Stable", "Definition 20", "extended"])
            writer.writerow(["79", "Cross-site Scripting", "Class", "Stable", "Definition 79", "extended"])
            writer.writerow(["119", "Memory Bounds", "Class", "Stable", "Definition 119", "extended"])

        write_record(
            self.repo / "cves" / "CVE-2026-1001.json",
            "CVE-2026-1001",
            "CWE-20",
            "Real description unique to CWE-20.",
        )
        write_record(
            self.repo / "cves" / "CVE-2026-1002.json",
            "CVE-2026-1002",
            "CWE-79",
            "Real description unique to CWE-79 A.",
        )
        write_record(
            self.repo / "cves" / "CVE-2026-1003.json",
            "CVE-2026-1003",
            "CWE-79",
            "Real description unique to CWE-79 B.",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_cli_requires_credentials_model_endpoint_and_thresholds(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            parse_args([
                "--model", "gemini-3.1-flash-lite",
                "--base-url", "https://example.test/v1/",
                "--max-cwe-examples", "3",
                "--target-examples", "5",
                "--output-filename", "generated.csv",
            ])
        self.assertIn("--key", stderr.getvalue())

    def test_client_configuration_uses_given_endpoint_without_a_request(self) -> None:
        client = create_openai_client("unit-test-key", "https://example.test/v1/")
        try:
            self.assertEqual(str(client.base_url), "https://example.test/v1/")
            self.assertEqual(client.max_retries, 0)
        finally:
            client.close()

    def test_generation_isolated_per_cwe_throttled_and_saved_new(self) -> None:
        client = FakeOpenAICompatibleClient()
        sleeps: list[float] = []
        output_path = augment_dataset(
            repo=self.repo,
            cwe_csv=self.cwe_csv,
            api_key="unit-test-key",
            model="gemini-3.1-flash-lite",
            base_url="https://example.test/v1/",
            max_cwe_examples=3,
            target_examples=4,
            output_filename="generated.csv",
            client=client,
            sleep_fn=sleeps.append,
        )

        self.assertEqual(output_path, (self.root / "synthetic" / "generated.csv").resolve())
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(sleeps, [15, 15])
        prompts = [call["messages"][1]["content"] for call in client.calls]
        self.assertIn("Definition 20", prompts[0])
        self.assertIn("Real description unique to CWE-20", prompts[0])
        self.assertNotIn("CWE-79", prompts[0])
        self.assertNotIn("Real description unique to CWE-79", prompts[0])
        self.assertIn("Definition 79", prompts[1])
        self.assertIn("Real description unique to CWE-79 A", prompts[1])
        self.assertNotIn("Real description unique to CWE-20", prompts[1])
        self.assertIn("Definition 119", prompts[2])
        self.assertIn("No real CVE descriptions are available", prompts[2])
        self.assertNotIn("Real description unique", prompts[2])

        frame = pd.read_csv(output_path, dtype=str)
        self.assertEqual(len(frame), 9)
        self.assertEqual(
            list(frame.columns), ["cve-id", "cve-description", "cwe-ids-list"]
        )
        self.assertEqual(frame.iloc[0]["cve-id"], "SCVE-20-000001")
        self.assertNotIn("unit-test-key", output_path.read_text(encoding="utf-8"))

        dataset_output = self.root / "dataset-output"
        build_result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parents[1] / "build_dataset" / "build_dataset.py"),
                "--cve-repo", str(self.repo),
                "--cwe-csv", str(self.cwe_csv),
                "--output-dir", str(dataset_output),
                "--seed", "5",
                "--train-percentage", "60",
                "--validation-percentage", "20",
                "--test-percentage", "20",
                "--synthetic", output_path.name,
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(build_result.returncode, 0, build_result.stderr)
        training = pd.read_csv(dataset_output / "train_dataset.csv", dtype=str)
        validation = pd.read_csv(dataset_output / "val_dataset.csv", dtype=str)
        test = pd.read_csv(dataset_output / "test_dataset.csv", dtype=str)
        self.assertEqual(training["cve-id"].str.startswith("SCVE-").sum(), 9)
        self.assertFalse(validation["cve-id"].str.startswith("SCVE-").any())
        self.assertFalse(test["cve-id"].str.startswith("SCVE-").any())

    def test_threshold_is_strictly_less_than_and_existing_file_is_not_read(self) -> None:
        client = FakeOpenAICompatibleClient()
        generated = augment_dataset(
            repo=self.repo,
            cwe_csv=self.cwe_csv,
            api_key="unit-test-key",
            model="test-model",
            base_url="https://example.test/v1/",
            max_cwe_examples=2,
            target_examples=4,
            output_filename="strict-threshold.csv",
            client=client,
            sleep_fn=lambda _: None,
        )
        self.assertTrue(generated.is_file())
        strict_prompts = [call["messages"][1]["content"] for call in client.calls]
        self.assertEqual(len(strict_prompts), 2)
        self.assertFalse(any("Target CWE: CWE-79" in prompt for prompt in strict_prompts))

        client = FakeOpenAICompatibleClient()
        output_dir = self.root / "synthetic"
        output_dir.mkdir(exist_ok=True)
        (output_dir / "existing.csv").write_text("unreadable historical content", encoding="utf-8")
        with self.assertRaises(DatasetError):
            augment_dataset(
                repo=self.repo,
                cwe_csv=self.cwe_csv,
                api_key="unit-test-key",
                model="test-model",
                base_url="https://example.test/v1/",
                max_cwe_examples=3,
                target_examples=4,
                output_filename="existing.csv",
                client=client,
                sleep_fn=lambda _: self.fail("must fail before any API interaction"),
            )
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
