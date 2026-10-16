from __future__ import annotations

import unittest
from decimal import Decimal

import pandas as pd

from build_dataset.dataset.splitting import partition_indices, split_counts


class GroupedSplittingTests(unittest.TestCase):
    percentages = (Decimal(60), Decimal(20), Decimal(20))

    def split(self, descriptions, labels, balance_labels=False, percentages=None):
        frame = pd.DataFrame({
            'cve-id': [f'CVE-{i}' for i in range(len(labels))],
            'cve-description': descriptions,
            'cwe-ids-list': labels,
        })
        percentages = percentages or self.percentages
        partitions, warnings = partition_indices(
            frame, percentages, split_counts(len(frame), percentages), 42,
            balance_labels=balance_labels,
        )
        self.assertCountEqual([i for part in partitions for i in part], range(len(frame)))
        return frame, partitions, warnings

    def test_exact_text_is_indivisible_and_conflicting_labels_are_preserved(self):
        descriptions = ['identical'] * 4 + [f'other {i}' for i in range(16)]
        labels = [['CWE-20'], ['CWE-79'], ['CWE-20', 'CWE-79'], ['CWE-20']] + [['CWE-20']] * 16
        frame, partitions, _ = self.split(descriptions, labels)
        self.assertEqual(sum(any(i in part for i in range(4)) for part in partitions), 1)
        self.assertEqual(frame['cwe-ids-list'].tolist(), labels)
        for a in range(3):
            for b in range(a):
                self.assertFalse(set(frame.iloc[partitions[a]]['cve-description']) & set(frame.iloc[partitions[b]]['cve-description']))

    def test_near_duplicates_for_different_cves_remain_independent(self):
        _, partitions, warnings = self.split(
            ['Input validation flaw.', 'Input validation flaw!'],
            [['CWE-20'], ['CWE-20']],
            percentages=(Decimal(50), Decimal(50), Decimal(0)),
        )
        self.assertEqual([len(part) for part in partitions], [1, 1, 0])
        self.assertEqual(warnings, [])

    def test_multi_label_quotas_take_priority_with_or_without_cwe_balancing(self):
        labels = ([['CWE-20', 'CWE-79']] * 13 + [['CWE-20', 'CWE-89']] * 17
                  + [['CWE-79']] * 30 + [['CWE-89']] * 40)
        for balance in (False, True):
            with self.subTest(balance=balance):
                frame, partitions, _ = self.split([f'text {i}' for i in range(100)], labels, balance)
                self.assertEqual([len(part) for part in partitions], [60, 20, 20])
                self.assertEqual([
                    sum(len(frame.iloc[i]['cwe-ids-list']) > 1 for i in part)
                    for part in partitions
                ], [18, 6, 6])

    def test_large_group_allows_deviation_and_never_enters_a_zero_split(self):
        _, partitions, warnings = self.split(
            ['same'] * 3, [['CWE-20']] * 3,
            percentages=(Decimal(67), Decimal(33), Decimal(0)),
        )
        self.assertEqual([len(part) for part in partitions], [3, 0, 0])
        self.assertTrue(any('approximate split sizes' in warning for warning in warnings))

    def test_grouped_assignment_is_seeded_and_preserves_all_rows(self):
        frame = pd.DataFrame({
            'cve-description': [f'text {i // 2}' for i in range(200)],
            'cwe-ids-list': [['CWE-20', 'CWE-79'] if i % 5 == 0 else ['CWE-20'] for i in range(200)],
        })
        counts = split_counts(len(frame), self.percentages)
        a, warnings = partition_indices(frame, self.percentages, counts, 9, balance_labels=True)
        b, repeated = partition_indices(frame, self.percentages, counts, 9, balance_labels=True)
        self.assertEqual((a, warnings), (b, repeated))
        self.assertNotEqual(a, partition_indices(frame, self.percentages, counts, 10, balance_labels=True)[0])
        self.assertCountEqual([i for part in a for i in part], range(200))
        self.assertTrue(all(abs(len(part) - target) <= 2 for part, target in zip(a, counts)))

    def test_empty_input_and_missing_description_compatibility(self):
        frame, partitions, warnings = self.split([], [])
        self.assertEqual((partitions, warnings), ([[], [], []], []))
        frame = pd.DataFrame({'cwe-ids-list': [['CWE-20']] * 3 + [['CWE-79']] * 3})
        partitions, warnings = partition_indices(
            frame, (Decimal(34), Decimal(33), Decimal(33)), (2, 2, 2), 7, balance_labels=True,
        )
        self.assertEqual(warnings, [])
        for part in partitions:
            self.assertEqual({label for i in part for label in frame.iloc[i]['cwe-ids-list']}, {'CWE-20', 'CWE-79'})


if __name__ == '__main__':
    unittest.main()
