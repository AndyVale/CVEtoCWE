from __future__ import annotations

import importlib.util
import ast
import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch.utils.data import DataLoader

    from training_utils import (
        CVECollator, LengthBucketBatchSampler, MultilabelMetrics,
        TokenizedCVEDataset, select_amp_dtype,
    )


class FakeTokenizer:
    def __init__(self):
        self.calls = 0

    def __call__(self, descriptions, **kwargs):
        self.calls += 1
        return {"input_ids": [
            [int(text)] * min(int(text), kwargs["max_length"])
            for text in descriptions
        ]}

    def pad(self, features, **kwargs):
        rows = [torch.tensor(row["input_ids"]) for row in features]
        ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)
        return {"input_ids": ids, "attention_mask": (ids != 0).long()}


@unittest.skipUnless(HAS_TORCH, "Training checks require PyTorch")
class CachedBatchingTests(unittest.TestCase):
    def test_tokens_are_cached_and_bucketing_preserves_targets(self):
        tokenizer = FakeTokenizer()
        dataset = TokenizedCVEDataset(
            ["9", "2", "7", "1", "5"], [[9], [2], [7], [1], [5]],
            tokenizer, max_length=8, chunk_size=2,
        )
        self.assertEqual(tokenizer.calls, 3)
        self.assertEqual(dataset.lengths, [8, 2, 7, 1, 5])
        sampler = LengthBucketBatchSampler(dataset.lengths, batch_size=2, shuffle=True)
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=CVECollator(tokenizer))
        for epoch in range(2):
            sampler.set_epoch(epoch)
            seen = []
            for ids, mask, labels in loader:
                self.assertEqual(ids[:, 0].tolist(), labels[:, 0].tolist())
                self.assertTrue(torch.equal(mask, (ids != 0).long()))
                seen.extend(labels[:, 0].tolist())
            self.assertCountEqual(seen, [9, 2, 7, 1, 5])
        self.assertEqual(tokenizer.calls, 3)

    def test_sampler_is_reproducible_and_changes_training_order_by_epoch(self):
        sampler = LengthBucketBatchSampler([i % 17 + 1 for i in range(101)], 8, True, seed=9)
        first = list(sampler)
        self.assertEqual(first, list(sampler))
        self.assertEqual(len(first), len(sampler))
        self.assertCountEqual([i for batch in first for i in batch], range(101))
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))
        evaluation = LengthBucketBatchSampler(sampler.lengths, 8)
        self.assertEqual(list(evaluation), list(evaluation))

    def test_length_buckets_reduce_padded_positions(self):
        lengths = [i % 100 + 1 for i in range(1000)]
        shuffled = list(range(len(lengths)))
        random.Random(42).shuffle(shuffled)
        random_batches = [shuffled[i:i + 16] for i in range(0, len(lengths), 16)]
        bucketed = list(LengthBucketBatchSampler(lengths, 16, shuffle=True))
        def padded_positions(batches):
            return sum(max(lengths[i] for i in batch) * len(batch) for batch in batches)
        self.assertLess(padded_positions(bucketed), padded_positions(random_batches) * 0.65)

    def test_empty_dataset_produces_no_batches(self):
        tokenizer = FakeTokenizer()
        dataset = TokenizedCVEDataset([], torch.empty(0, 3), tokenizer, 16)
        sampler = LengthBucketBatchSampler(dataset.lengths, 8)
        self.assertEqual(len(sampler), 0)
        self.assertEqual(list(sampler), [])
        self.assertEqual(tokenizer.calls, 0)


@unittest.skipUnless(HAS_TORCH, "Training checks require PyTorch")
class TrainingMetricsTests(unittest.TestCase):
    def test_bfloat16_decisions_do_not_round_negative_logits_up_to_half(self):
        metrics = MultilabelMetrics(1, "cpu")
        metrics.update(torch.tensor([[-0.001]], dtype=torch.bfloat16), torch.ones(1, 1), torch.tensor(0.5))
        self.assertEqual(metrics.compute()["micro"], 0.0)

    def test_streaming_metrics_match_independent_reference_with_unequal_batches(self):
        truth = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
        pred = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]])
        logits = pred.float() * 4 - 2
        metrics = MultilabelMetrics(4, "cpu")
        for start, end in ((0, 2), (2, 5)):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[start:end], truth[start:end].float())
            metrics.update(logits[start:end], truth[start:end], loss)
        result = metrics.compute()
        def f1(a, b):
            tp = sum(x and y for x, y in zip(a, b))
            denominator = sum(a) + sum(b)
            return 2 * tp / denominator if denominator else 0.0
        columns = list(zip(*truth.tolist())), list(zip(*pred.tolist()))
        per_label = [f1(a, b) for a, b in zip(*columns)]
        support = [sum(a) for a in columns[0]]
        self.assertAlmostEqual(result["micro"], f1(truth.flatten().tolist(), pred.flatten().tolist()))
        self.assertAlmostEqual(result["macro"], sum(per_label) / 4)
        self.assertAlmostEqual(result["weighted"], sum(f * n for f, n in zip(per_label, support)) / sum(support))
        self.assertAlmostEqual(result["samples"], sum(f1(a, b) for a, b in zip(truth.tolist(), pred.tolist())) / 5)
        self.assertAlmostEqual(result["loss"], torch.nn.functional.binary_cross_entropy_with_logits(logits, truth.float()).item(), places=6)
        self.assertEqual(result["examples"], 5)
        self.assertFalse(metrics.loss_sum.requires_grad)
        self.assertIsNone(MultilabelMetrics(4, "cpu").compute()["loss"])

    def test_precision_selection_handles_cpu_cuda_and_mps(self):
        self.assertIsNone(select_amp_dtype("cpu"))
        self.assertIsNone(select_amp_dtype("cpu", "float32"))
        self.assertEqual(select_amp_dtype("cpu", "bfloat16"), torch.bfloat16)
        with patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            self.assertEqual(select_amp_dtype("cuda"), torch.bfloat16)
        with patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            self.assertEqual(select_amp_dtype("cuda"), torch.float16)
            with self.assertRaises(ValueError):
                select_amp_dtype("cuda", "bfloat16")
        with patch.object(torch.backends.mps, "is_macos_or_newer", return_value=True):
            self.assertEqual(select_amp_dtype("mps"), torch.bfloat16)
        with patch.object(torch.backends.mps, "is_macos_or_newer", return_value=False):
            self.assertEqual(select_amp_dtype("mps"), torch.float16)
        with patch("torch.amp.autocast_mode.is_autocast_available", return_value=False):
            self.assertIsNone(select_amp_dtype("mps"))
        with self.assertRaises(ValueError):
            select_amp_dtype("cpu", "invalid")

    def test_autocast_training_and_scheduler_skip_overflowed_updates(self):
        torch.manual_seed(3)
        model = torch.nn.Linear(4, 3)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        handle = optimizer.register_step_post_hook(lambda *_: scheduler.step())
        scaler = torch.amp.GradScaler("cpu", init_scale=32)
        x, y = torch.randn(2, 4), torch.ones(2, 3)
        before = model.weight.detach().clone()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        self.assertFalse(torch.equal(before, model.weight))
        self.assertEqual(scheduler.last_epoch, 1)
        optimizer.zero_grad()
        scaler.scale(model(x).sum() * float("inf")).backward()
        scaler.step(optimizer)
        scaler.update()
        self.assertEqual(scheduler.last_epoch, 1)
        handle.remove()


@unittest.skipUnless(HAS_TORCH, "Focal-loss checks require PyTorch")
class FocalLossTests(unittest.TestCase):
    def setUp(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] / "LoRA_CWE1003.ipynb").read_text())
        source = ast.parse("".join(notebook["cells"][14]["source"]))
        definition = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "SigmoidFocalLoss")
        namespace = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), "focal_loss", "exec"), namespace)
        self.loss_class = namespace["SigmoidFocalLoss"]

    def test_zero_gamma_matches_weighted_bce_and_its_gradients(self):
        logits = torch.tensor([[-2.0, 1.0], [0.5, -0.7]], requires_grad=True)
        targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        weights = torch.tensor([3.0, 7.0])
        focal = self.loss_class(gamma=0, pos_weight=weights)(logits, targets)
        reference = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=weights)
        torch.testing.assert_close(focal, reference)
        torch.testing.assert_close(torch.autograd.grad(focal, logits)[0], torch.autograd.grad(reference, logits)[0])

    def test_focal_factor_uses_probabilities_without_positive_weights(self):
        logits = torch.zeros(2, 2)
        targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        weights = torch.tensor([3.0, 10.0])
        reference = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=weights)
        # At zero logits p_t is 0.5 for every label, independently of its weight.
        torch.testing.assert_close(self.loss_class(2, weights)(logits, targets), reference * 0.25)

    def test_easy_examples_are_downweighted_more_than_hard_examples(self):
        targets = torch.tensor([[1.0, 0.0]])
        easy, hard = torch.tensor([[4.0, -4.0]]), torch.zeros(1, 2)
        criterion = self.loss_class(2)
        easy_ratio = criterion(easy, targets) / torch.nn.functional.binary_cross_entropy_with_logits(easy, targets)
        hard_ratio = criterion(hard, targets) / torch.nn.functional.binary_cross_entropy_with_logits(hard, targets)
        self.assertLess(easy_ratio.item(), hard_ratio.item())

    def test_extreme_bfloat16_logits_have_finite_loss_and_gradients(self):
        logits = torch.tensor([[-1000.0, 1000.0, 1000.0, -1000.0]], dtype=torch.bfloat16, requires_grad=True)
        targets = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        criterion = self.loss_class(2, torch.tensor([5.0, 2.0, 7.0, 3.0]))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = criterion(logits, targets)
        loss.backward()
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())


@unittest.skipUnless(HAS_TORCH and importlib.util.find_spec("transformers"), "Notebook checks require the training stack")
class NotebookTrainingTests(unittest.TestCase):
    def test_initialization_loads_labels_from_a_padded_csv_header(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] / "LoRA_CWE1003.ipynb").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            table = Path(temporary) / "1003.csv"
            table.write_text(
                '\ufeffID  , CWE-ID , Name , Weakness Abstraction , Status , Description \n'
                + ''.join(
                    f' {i:4} , "Name, {i}" , Class , Stable , "Definition, {i}" , extended\n'
                    for i in range(130, 0, -1)
                ),
                encoding="utf-8",
            )
            namespace = {}
            with patch.object(Path, "cwd", return_value=Path(temporary)), contextlib.redirect_stdout(io.StringIO()):
                exec("".join(notebook["cells"][2]["source"]), namespace)
            self.assertEqual(namespace["N"], 130)
            self.assertEqual(namespace["CWE_LABELS"], [f"CWE-{i}" for i in range(1, 131)])
            self.assertEqual(namespace["CWE2int"]["CWE-20"], 19)

    def test_small_training_run_writes_metrics_and_updates_only_trainable_weights(self):
        import numpy as np
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import AutoModel, PreTrainedTokenizerFast

        backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[PAD]": 1, **{str(i): i + 1 for i in range(1, 10)}}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")

        class TinyEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embeddings = torch.nn.Embedding(32, 8)
                self.block = torch.nn.ModuleDict({"Wqkv": torch.nn.Linear(8, 8)})
                self.config = SimpleNamespace(hidden_size=8, _commit_hash="fixture-revision")

            def forward(self, input_ids, attention_mask):
                hidden = self.block["Wqkv"](self.embeddings(input_ids))
                return SimpleNamespace(last_hidden_state=hidden)

        notebook = json.loads((Path(__file__).resolve().parents[1] / "LoRA_CWE1003.ipynb").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            targets = np.zeros((5, 130), dtype=np.float32)
            targets[:, 0] = 1
            namespace = {
                "torch": torch, "np": np, "json": json, "Path": Path,
                "MODEL_NAME": "test-encoder", "MAX_LENGTH": 8, "N": 130,
                "SEED": 42, "CWE_LABELS": [f"CWE-{i}" for i in range(130)],
                "PROJECT_DIR": Path(temporary), "device": torch.device("cpu"),
                "xtr": ["1", "2", "3", "4", "5"], "ytr": targets,
                "xval": ["6", "7"], "yval": targets[:2],
                "xts": ["8 8 8 8", "9 9"], "yts": targets[:2],
                "rank": 8, "alpha": 16, "tokenizer": tokenizer,
            }
            def execute(index):
                exec(compile("".join(notebook["cells"][index]["source"]), f"cell_{index}", "exec"), namespace)
            with patch.object(AutoModel, "from_pretrained", return_value=TinyEncoder()):
                execute(8)
                model = namespace["CVEtoCWE_LoRa"]()
            namespace["model"] = model
            frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
            trainable = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                for index in (12, 14, 15, 16):
                    execute(index)
            records = [json.loads(line) for line in namespace["metrics_path"].read_text().splitlines()]
            self.assertEqual(len(records), 3)
            self.assertEqual(records[-1]["train"]["examples"], 5)
            self.assertEqual(records[-1]["loss_config"], namespace["loss_config"])
            self.assertTrue(namespace["best_checkpoint_path"].is_file())
            self.assertIn("_focal_g2_", namespace["best_checkpoint_path"].name)
            for name, weight in frozen.items():
                self.assertTrue(torch.equal(weight, model.get_parameter(name)))
            self.assertTrue(any(not torch.equal(weight, model.get_parameter(name)) for name, weight in trainable.items()))

            # Restore a known reference, then corrupt the current weights/settings.
            checkpoint = torch.load(namespace["best_checkpoint_path"], weights_only=True)
            self.assertEqual(checkpoint["loss_config"], {"name": "sigmoid_focal", "gamma": 2.0, "pos_weight_cap": 10.0})
            model.load_state_dict(checkpoint["trainable_state_dict"], strict=False)
            model.eval()
            self.assertNotIn("test", namespace["datasets"])
            reference_test = TokenizedCVEDataset(namespace["xts"], namespace["yts"], tokenizer, 8)
            expected_ids, expected_mask, _ = CVECollator(tokenizer)([reference_test[i] for i in range(2)])
            with torch.no_grad():
                expected_logits = model(expected_ids, expected_mask)
                for parameter in model.parameters():
                    if parameter.requires_grad:
                        parameter.zero_()
            namespace["MAX_LENGTH"] = 1
            namespace["tokenizer"] = FakeTokenizer()
            with patch.object(AutoModel, "from_pretrained", side_effect=AssertionError("A second encoder must not be loaded")):
                with contextlib.redirect_stdout(io.StringIO()):
                    execute(18)
            self.assertIs(namespace["loaded_model"], model)
            self.assertEqual(namespace["MAX_LENGTH"], 8)
            self.assertEqual(namespace["datasets"]["test"].lengths, [4, 2])
            ids, mask, _ = CVECollator(namespace["tokenizer"])([namespace["datasets"]["test"][i] for i in range(2)])
            self.assertTrue(torch.equal(ids, expected_ids))
            with torch.no_grad():
                torch.testing.assert_close(model(ids, mask), expected_logits)
            checkpoint["model_revision"] = "different-base"
            torch.save(checkpoint, namespace["best_checkpoint_path"])
            with self.assertRaisesRegex(ValueError, "model_revision"):
                execute(18)

    def test_empty_required_splits_fail_early_and_empty_test_is_skipped(self):
        import csv
        import numpy as np
        import pandas as pd

        notebook = json.loads((Path(__file__).resolve().parents[1] / "LoRA_CWE1003.ipynb").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            for train_size, val_size, expected_error in ((0, 1, "Training split"), (1, 0, "Validation split"), (1, 1, None)):
                for name, size in (("train", train_size), ("val", val_size), ("test", 0)):
                    with (Path(temporary) / f"{name}_dataset.csv").open("w", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["cve-id", "cve-description", "cwe-ids-list"])
                        for i in range(size):
                            writer.writerow([f"CVE-{i}", f"Example {name} {i}", '["CWE-20"]'])
                namespace = {
                    "pd": pd, "np": np, "Path": Path, "DATA_DIR": Path(temporary),
                    "N": 1, "CWE2int": {"CWE-20": 0}, "CWE_LABELS": ["CWE-20"],
                }
                exec("".join(notebook["cells"][3]["source"]), namespace)
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    if expected_error:
                        with self.assertRaisesRegex(ValueError, expected_error):
                            exec("".join(notebook["cells"][4]["source"]), namespace)
                    else:
                        exec("".join(notebook["cells"][4]["source"]), namespace)
                        exec("".join(notebook["cells"][19]["source"]), namespace)
                        self.assertIn("Test split is empty; skipping evaluation", output.getvalue())

    def test_overlapping_splits_fail_before_training_but_near_duplicates_are_allowed(self):
        import csv
        import numpy as np
        import pandas as pd

        notebook = json.loads((Path(__file__).resolve().parents[1] / "LoRA_CWE1003.ipynb").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            namespace = {
                "pd": pd, "np": np, "Path": Path, "DATA_DIR": Path(temporary),
                "N": 1, "CWE2int": {"CWE-20": 0}, "CWE_LABELS": ["CWE-20"],
            }
            for validation_description in ("Shared description.", "Shared description!"):
                for split, text in (("train", "Shared description."), ("val", validation_description), ("test", None)):
                    with (Path(temporary) / f"{split}_dataset.csv").open("w", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["cve-id", "cve-description", "cwe-ids-list"])
                        if text is not None:
                            writer.writerow([f"CVE-{split}", text, '["CWE-20"]'])
                exec("".join(notebook["cells"][3]["source"]), namespace)
                with contextlib.redirect_stdout(io.StringIO()):
                    if validation_description.endswith("."):
                        with self.assertRaisesRegex(ValueError, "identical descriptions.*updated dataset builder"):
                            exec("".join(notebook["cells"][4]["source"]), namespace)
                    else:
                        exec("".join(notebook["cells"][4]["source"]), namespace)


if __name__ == "__main__":
    unittest.main()
