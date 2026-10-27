"""Offline regression checks for checkpoint loading and evaluation commands."""
import contextlib
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch

HAS_STACK = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "numpy", "sklearn"))
if HAS_STACK:
    import numpy as np
    import torch
    from sklearn.metrics import precision_recall_fscore_support
    import evaluation
    import evaluation_utils as utils
    import test as test_command


@unittest.skipUnless(HAS_STACK, "Install the evaluation extra to run inference checks")
class MetricTests(unittest.TestCase):
    def test_metrics_match_sklearn_with_absent_labels_and_no_predictions(self):
        labels = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]], dtype=np.int8)
        for predictions in (np.zeros_like(labels), np.ones_like(labels), np.array([[1, 0, 1], [1, 1, 0], [1, 0, 0], [0, 1, 0]])):
            result = utils.metrics_from_counts(utils.confusion_counts(labels, predictions))
            # Also check addition across uneven batches, as used for train/test.
            accumulated = sum(utils.confusion_counts(labels[s], predictions[s]) for s in (slice(0, 1), slice(1, 4)))
            self.assertEqual(result, utils.metrics_from_counts(accumulated))
            for average in utils.AVERAGES:
                reference = precision_recall_fscore_support(labels, predictions, average=average, zero_division=0)
                np.testing.assert_allclose(list(result[average].values()), reference[:3], rtol=1e-14)

    def test_grid_matches_brute_force_including_ties_and_exact_boundaries(self):
        rng = np.random.default_rng(42)
        for dtype in (np.float16, np.float32, np.float64):
            labels = rng.integers(0, 2, size=(15, 4), dtype=np.int8)
            scores = (rng.integers(0, 101, size=labels.shape) / 100).astype(dtype)
            # Explicit scores of zero and one exercise grid endpoints.
            scores[0, :2] = (0, 1)
            reference = []
            for step in range(101):
                threshold = step / 100
                f1 = precision_recall_fscore_support(labels, scores >= threshold, average="weighted", zero_division=0)[2]
                reference.append((f1, threshold))
            self.assertEqual(utils.best_threshold(labels, scores), max(reference)[1])
        labels = np.array([[1], [0]], dtype=np.int8)
        scores = np.array([[.8], [.2]], dtype=np.float64)
        self.assertEqual(utils.best_threshold(labels, scores), .8)  # Every threshold (.2, .8] ties.
        self.assertEqual(utils.best_threshold(np.zeros((2, 1)), np.zeros((2, 1))), 1)
        self.assertEqual(utils.best_threshold(np.ones((2, 1)), np.zeros((2, 1))), 0)

    def test_grid_rounding_matches_brute_force_next_to_every_boundary(self):
        rng = np.random.default_rng(7)
        for dtype in (np.float16, np.float32, np.float64):
            grid = (np.arange(1, 100) / 100).astype(dtype)
            scores = np.column_stack((
                grid, np.nextafter(grid, dtype(0)), np.nextafter(grid, dtype(1)),
            ))
            labels = rng.integers(0, 2, size=scores.shape, dtype=np.int8)
            reference = [
                (utils.metrics_from_counts(utils.confusion_counts(labels, scores >= step / 100))["weighted"]["f1"], step / 100)
                for step in range(101)
            ]
            self.assertEqual(utils.best_threshold(labels, scores), max(reference)[1])

    def test_merging_nonzero_adapters_preserves_predictions_and_is_idempotent(self):
        torch.manual_seed(17)
        layer = utils.LoRa(torch.nn.Linear(8, 12), rank=3, alpha=6)
        with torch.no_grad():
            layer.lora.B.weight.normal_(std=.1)
        model = torch.nn.Sequential(layer).eval()
        inputs = torch.randn(2, 5, 8)
        with torch.inference_mode():
            expected = model(inputs)
            utils.merge_lora_layers(model)
            self.assertIsInstance(model[0], torch.nn.Linear)
            torch.testing.assert_close(model(inputs), expected)
            merged_weight = model[0].weight.clone()
            utils.merge_lora_layers(model)
            torch.testing.assert_close(model[0].weight, merged_weight, rtol=0, atol=0)

    def test_invalid_search_inputs_fail(self):
        for labels, scores in ((np.empty((0, 2)), np.empty((0, 2))),
                               (np.ones((2, 1)), np.ones((2, 2))),
                               (np.ones((2, 1)), np.full((2, 1), np.nan)),
                               (np.ones((2, 1)), np.full((2, 1), 1.1))):
            with self.assertRaises(ValueError):
                utils.best_threshold(labels, scores)

    def test_per_label_thresholds_match_brute_force_and_improve_weighted_f1(self):
        labels = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=np.int8)
        for dtype in (np.float32, np.float64):
            scores = np.array([[.2, .8, .3], [.3, .9, .4], [.1, .7, .5], [0, .6, .6]], dtype=dtype)
            threshold = utils.best_threshold(labels, scores, mode="per-label")
            np.testing.assert_array_equal(threshold, [.2, .8, 1])
            per_label_f1 = np.array([
                precision_recall_fscore_support(labels, scores >= step / 100, average=None, zero_division=0)[2]
                for step in range(101)
            ])
            reference = [np.flatnonzero(per_label_f1[:, index] == per_label_f1[:, index].max())[-1] / 100 for index in range(3)]
            np.testing.assert_array_equal(threshold, reference)
            selected = utils.evaluate_scores(labels, scores, threshold)
            global_scores = utils.evaluate_scores(labels, scores, utils.best_threshold(labels, scores))
            self.assertEqual(selected["weighted"]["f1"], 1)
            self.assertGreater(selected["weighted"]["f1"], global_scores["weighted"]["f1"])

    def test_vector_thresholds_keep_float32_boundary_comparisons(self):
        scores = np.array([[.29, .57, .73], [.28, .56, .72]], dtype=np.float32)
        labels = np.array([[1, 1, 1], [0, 0, 0]], dtype=np.int8)
        for threshold in ([.29, .57, .73], np.array([.29, .57, .73], dtype=np.float64)):
            metrics = utils.evaluate_scores(labels, scores, threshold)
            for average in utils.AVERAGES:
                self.assertEqual(metrics[average]["f1"], 1)

    def test_threshold_validation_rejects_invalid_vectors(self):
        for threshold in ([], [[.2, .3, .4]], [.2, .3], [.2, .3, np.nan], [.2, .3, np.inf], [.2, -.1, .3], [.2, .3, 1.1]):
            with self.assertRaises(ValueError):
                utils.validate_threshold(threshold, 3)
        self.assertEqual(utils.validate_threshold(.5, 3), .5)
        np.testing.assert_array_equal(utils.validate_threshold([.2, .5, .8], 3), [.2, .5, .8])


@unittest.skipUnless(HAS_STACK, "Install the evaluation extra to run inference checks")
class EvaluationCLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.base = cls.root / "tiny-encoder"
        torch.manual_seed(42)
        config = ModernBertConfig(
            vocab_size=16, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
            num_attention_heads=2, max_position_embeddings=32, global_attn_every_n_layers=1,
            pad_token_id=1, cls_token_id=2, sep_token_id=3, bos_token_id=2, eos_token_id=3,
        )
        ModernBertModel(config).save_pretrained(cls.base)
        backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[PAD]": 1, "short": 4, "long": 5, "text": 6, "example": 7}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
        # Create the checkpoint with the notebook definition, independently of the helper.
        notebook = json.loads((Path(__file__).resolve().parents[1] / "LoRA_CWE1003_focal.ipynb").read_text())
        namespace = {"MODEL_NAME": str(cls.base), "N": 3, "torch": torch}
        exec("".join(notebook["cells"][8]["source"]), namespace)
        cls.reference_model = namespace["CVEtoCWE_LoRa"](
            model_name=str(cls.base), num_cwe_classes=3, rank=3, alpha=6, hidden_dimension=5, dropout=.1,
        )
        with torch.no_grad():
            for name, parameter in cls.reference_model.named_parameters():
                if name.endswith("lora.B.weight"):
                    parameter.normal_(std=.03)
        cls.reference_model.eval()
        cls.checkpoint = {
            **cls.reference_model.model_config, "max_length": 16,
            "label_ids": ["CWE-79", "CWE-20", "CWE-22"],  # Deliberately not numerical order.
            "trainable_state_dict": {name: parameter.detach().clone() for name, parameter in cls.reference_model.named_parameters() if parameter.requires_grad},
            "tokenizer_directory": "model.tokenizer", "epoch": 1,
        }

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.case = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(self.case.cleanup)
        self.case_root = Path(self.case.name)
        self.results = self.case_root / "results"
        self.data = self.case_root / "data"
        self.results.mkdir()
        self.data.mkdir()
        self.paths = {}
        for name in ("beta", "alpha"):
            directory = self.results / name / "saved_models"
            directory.mkdir(parents=True)
            self.paths[name] = directory / "model.best.pth"
            torch.save(self.checkpoint, self.paths[name])
            self.tokenizer.save_pretrained(directory / "model.tokenizer")
        self.rows = [
            ("long text example", ["CWE-20"]), ("short", ["CWE-79", "CWE-22"]),
            ("short text", ["CWE-22"]), ("long", ["CWE-79"]),
        ]
        for split in ("train", "val", "test"):
            self.write_split(split, self.rows)
        self.args = ["--results-dir", str(self.results), "--data-dir", str(self.data), "--device", "cpu", "--batch-size", "3"]
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        self.addCleanup(patch.stopall)
        patch("sys.stdout", self.stdout).start()
        patch("sys.stderr", self.stderr).start()
        # All model/tokenizer paths are local; accidentally reaching the Hub is an error.
        patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("Tests must stay offline")).start()

    def write_split(self, split, rows):
        with (self.data / f"{split}_dataset.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["cve-id", "cve-description", "cwe-ids-list"])
            for index, (description, labels) in enumerate(rows):
                writer.writerow([f"CVE-{split}-{index}", description, json.dumps(labels)])

    @contextlib.contextmanager
    def unpinned_warning(self):
        # unittest.assertWarns scans all imported modules, triggering unrelated
        # optional vision imports in recent Transformers lazy modules.
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", UserWarning)
            yield
        self.assertTrue(any("no pinned" in str(item.message) for item in captured))

    def evaluate(self):
        with self.unpinned_warning():
            self.assertEqual(evaluation.main(self.args), 0, self.stderr.getvalue())
        return json.loads((self.results / "validation.json").read_text())

    def test_checkpoint_round_trip_predictions_and_bucket_alignment(self):
        with self.unpinned_warning():
            loaded = utils.load_experiment(self.paths["alpha"], torch.device("cpu"))
        self.assertFalse(loaded.model.training)
        self.assertTrue(all(p.dtype == torch.float32 for p in loaded.model.parameters()))
        self.assertFalse(any(isinstance(module, utils.LoRa) for module in loaded.model.modules()))
        self.assertFalse(any(parameter.requires_grad for parameter in loaded.model.parameters()))
        inputs = self.tokenizer(["short", "long text example"], padding=True, return_tensors="pt")
        with torch.inference_mode():
            torch.testing.assert_close(loaded.model(inputs["input_ids"], inputs["attention_mask"]), self.reference_model(inputs["input_ids"], inputs["attention_mask"]))
        data = utils.load_split(self.data / "val_dataset.csv", self.checkpoint["label_ids"])
        np.testing.assert_array_equal(data.targets[0], [0, 1, 0])
        scores, labels = utils.predict_split(loaded, data, 3, "fixture")
        order = sorted(range(len(data.descriptions)), key=lambda i: len(self.tokenizer(data.descriptions[i])["input_ids"]))
        np.testing.assert_array_equal(labels, data.targets[order])
        for threshold in (.4, [.35, .6, .7], scores[0].astype(np.float64)):
            streamed = utils.evaluate_split(loaded, data, 3, threshold, "fixture")
            self.assertEqual(streamed, utils.evaluate_scores(labels, scores, threshold))

    def test_evaluation_rebuilds_json_and_report_only_is_read_only(self):
        (self.results / "validation.json").write_text('{"obsolete": {}}')
        with patch.object(evaluation, "predict_split", wraps=utils.predict_split) as predict:
            results = self.evaluate()
        self.assertEqual(list(results), ["alpha", "beta"])
        self.assertEqual(predict.call_count, 2)  # One validation inference per model, not per threshold.
        for name, result in results.items():
            self.assertEqual(result["checkpoint"]["sha256"], utils.sha256_file(self.paths[name]))
            self.assertEqual(result["data"]["validation"]["sha256"], utils.sha256_file(self.data / "val_dataset.csv"))
            self.assertEqual(result["train"]["samples"], 4)
            self.assertEqual(result["threshold_search"]["step"], .01)
            self.assertGreaterEqual(result["threshold"], 0)
            self.assertLessEqual(result["threshold"], 1)
        before = (self.results / "validation.json").read_bytes()
        with patch.object(evaluation, "load_experiment", side_effect=AssertionError("Report mode must not load a model")):
            self.assertEqual(evaluation.main(self.args + ["--report-only"]), 0)
        self.assertEqual((self.results / "validation.json").read_bytes(), before)
        self.assertIn("Macro metrics", self.stdout.getvalue())
        self.assertIn("Train P", self.stdout.getvalue())

    def test_skip_train_never_loads_training_data_and_still_supports_test(self):
        (self.data / "train_dataset.csv").unlink()
        with patch.object(evaluation, "evaluate_split", side_effect=AssertionError("Training inference must be skipped")):
            with self.unpinned_warning():
                self.assertEqual(evaluation.main(self.args + ["--skip-train"]), 0, self.stderr.getvalue())
        output = self.results / "validation.json"
        results = json.loads(output.read_text())
        self.assertEqual(list(results), ["alpha", "beta"])
        for result in results.values():
            self.assertIsNone(result["train"])
            self.assertIsNone(result["data"]["train"])
            self.assertEqual(result["validation"]["samples"], 4)
        before = output.read_bytes()
        self.assertEqual(evaluation.main(self.args + ["--report-only"]), 0)
        with self.unpinned_warning():
            self.assertEqual(test_command.main(["alpha", *self.args]), 0, self.stderr.getvalue())
        self.assertEqual(output.read_bytes(), before)
        self.assertIn("training evaluation was skipped", self.stdout.getvalue())
        self.assertIn("--", self.stdout.getvalue())

    def test_nonfinite_logits_are_rejected_even_when_sigmoid_is_finite(self):
        class BadModel(torch.nn.Module):
            def __init__(self, value):
                super().__init__()
                self.value = value

            def forward(self, input_ids, attention_mask):
                return torch.full((len(input_ids), 3), self.value)

        data = utils.load_split(self.data / "val_dataset.csv", self.checkpoint["label_ids"])
        for value in (float("nan"), float("inf"), -float("inf")):
            loaded = utils.LoadedExperiment(BadModel(value), self.tokenizer, self.checkpoint, torch.device("cpu"))
            with self.assertRaisesRegex(ValueError, "non-finite logits"):
                utils.predict_split(loaded, data, 3, "invalid fixture")
            with self.assertRaisesRegex(ValueError, "non-finite logits"):
                utils.evaluate_split(loaded, data, 3, .5, "invalid fixture")

    def test_test_command_uses_saved_threshold_and_only_test_csv(self):
        results = self.evaluate()
        results["alpha"]["threshold"] = .91
        utils.atomic_write_json(self.results / "validation.json", results)
        before = (self.results / "validation.json").read_bytes()
        (self.data / "train_dataset.csv").unlink()
        (self.data / "val_dataset.csv").unlink()
        with patch.object(test_command, "evaluate_split", wraps=utils.evaluate_split) as evaluate:
            with self.unpinned_warning():
                self.assertEqual(test_command.main(["alpha", *self.args]), 0, self.stderr.getvalue())
        self.assertEqual(evaluate.call_args.args[3], .91)
        self.assertEqual((self.results / "validation.json").read_bytes(), before)
        self.assertIn("threshold: 0.91", self.stdout.getvalue())
        self.assertIn("Precision", self.stdout.getvalue())

    def test_per_label_cli_persists_vector_and_test_reuses_checkpoint_order(self):
        with self.unpinned_warning():
            self.assertEqual(evaluation.main(self.args + ["--threshold-mode", "per-label"]), 0, self.stderr.getvalue())
        output = self.results / "validation.json"
        results = json.loads(output.read_text())
        for result in results.values():
            self.assertIsInstance(result["threshold"], list)
            self.assertEqual(len(result["threshold"]), 3)
            self.assertEqual(result["threshold_search"]["mode"], "per-label")
            self.assertEqual(result["train"]["samples"], 4)
        before = output.read_bytes()
        self.assertEqual(evaluation.main(self.args + ["--report-only"]), 0)
        (self.data / "train_dataset.csv").unlink()
        (self.data / "val_dataset.csv").unlink()
        with patch.object(test_command, "evaluate_split", wraps=utils.evaluate_split) as evaluate:
            with self.unpinned_warning():
                self.assertEqual(test_command.main(["alpha", *self.args]), 0, self.stderr.getvalue())
        np.testing.assert_array_equal(evaluate.call_args.args[3], results["alpha"]["threshold"])
        self.assertEqual(output.read_bytes(), before)
        self.assertIn("threshold: per-label", self.stdout.getvalue())

    def test_test_command_rejects_saved_vector_with_wrong_label_count(self):
        results = self.evaluate()
        results["alpha"]["threshold"] = [.2, .3]
        utils.atomic_write_json(self.results / "validation.json", results)
        with self.unpinned_warning():
            self.assertEqual(test_command.main(["alpha", *self.args]), 1)
        self.assertIn("expected 3 in checkpoint label order", self.stderr.getvalue())

    def test_missing_validation_entry_and_changed_checkpoint_fail_before_loading(self):
        with patch.object(test_command, "load_experiment", side_effect=AssertionError("Must not load")):
            self.assertEqual(test_command.main(["alpha", *self.args]), 1)
            utils.atomic_write_json(self.results / "validation.json", {})
            self.assertEqual(test_command.main(["alpha", *self.args]), 1)
            utils.atomic_write_json(self.results / "validation.json", {"alpha": {"threshold": .5, "checkpoint": {"sha256": "old"}}})
            self.assertEqual(test_command.main(["alpha", *self.args]), 1)
        self.assertIn("run evaluation.py first", self.stderr.getvalue())
        self.assertIn("Checkpoint changed", self.stderr.getvalue())

    def test_empty_and_unknown_label_inputs_fail(self):
        self.write_split("val", [])
        with self.assertRaisesRegex(ValueError, "split is empty"):
            utils.load_split(self.data / "val_dataset.csv", self.checkpoint["label_ids"])
        self.write_split("val", [("unknown label", ["CWE-9999"])])
        with self.assertRaisesRegex(ValueError, "unknown labels"):
            utils.load_split(self.data / "val_dataset.csv", self.checkpoint["label_ids"])
        with self.unpinned_warning():
            self.assertEqual(evaluation.main(self.args), 1)
        self.assertEqual(json.loads((self.results / "validation.json").read_text()), {})

    def test_layout_errors_preserve_existing_comparison(self):
        output = self.results / "validation.json"
        output.write_text('{"previous": {}}')
        torch.save({}, self.paths["alpha"].with_name("second.pt"))
        self.assertEqual(evaluation.main(self.args), 1)
        self.assertIn("expected exactly one", self.stderr.getvalue())
        self.assertEqual(output.read_text(), '{"previous": {}}')
        self.paths["beta"].unlink()
        with self.assertRaisesRegex(ValueError, "found 0"):
            utils.find_checkpoint(self.results / "beta")

    def test_incompatible_checkpoint_preserves_completed_experiments(self):
        torch.save({}, self.paths["beta"])
        with self.unpinned_warning():
            self.assertEqual(evaluation.main(self.args), 1)
        self.assertEqual(list(json.loads((self.results / "validation.json").read_text())), ["alpha"])
        self.assertIn("beta", self.stderr.getvalue())
        self.assertIn("incompatible checkpoint", self.stderr.getvalue())
        checkpoint = dict(self.checkpoint)
        checkpoint["trainable_state_dict"] = {}
        torch.save(checkpoint, self.paths["alpha"])
        with self.unpinned_warning(), self.assertRaisesRegex(ValueError, "parameter names"):
            utils.load_experiment(self.paths["alpha"], torch.device("cpu"))

    def test_atomic_write_does_not_replace_valid_results_on_serialization_failure(self):
        output = self.results / "validation.json"
        output.write_text('{}\n')
        with self.assertRaises(ValueError):
            utils.atomic_write_json(output, {"invalid": float("nan")})
        self.assertEqual(output.read_text(), '{}\n')
        self.assertFalse(list(self.results.glob('.validation.json.*')))

    def test_script_entrypoints_work_outside_the_repository(self):
        repository = Path(__file__).resolve().parents[1]
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        for script, arguments in (("evaluation.py", []), ("evaluation.py", ["--report-only"]), ("test.py", ["alpha"])):
            result = subprocess.run(
                [sys.executable, str(repository / script), *arguments, *self.args],
                cwd=self.case_root, env=env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("F1", result.stdout)


if __name__ == "__main__":
    unittest.main()
