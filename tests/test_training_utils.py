from __future__ import annotations

import importlib.util
import random
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch.utils.data import DataLoader

    from training_utils import CVECollator, LengthBucketBatchSampler, TokenizedCVEDataset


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


if __name__ == "__main__":
    unittest.main()
