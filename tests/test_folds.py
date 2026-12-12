import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from dataset import GeneHistopDataset, fold_loaders, patient_folds


class FoldTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        rows, reports = [], []
        for i in range(23):
            for slide in range(1 + i % 3):
                name = f'TCGA-XX-{i:04d}-01A-01-TS{slide}'
                rows.append([len(rows), name, 20, i % 2, 1, 'A', i, 'end'])
                if i != 2:
                    torch.save(torch.tensor([i, slide]), root / f'{name}.pt')
                if i != 3:
                    reports.extend([[f'{name}_{j}', name, f'text {j}'] for j in range(5)])
        pd.DataFrame(rows).to_csv(root / 'omics.csv', index=False)
        pd.DataFrame(reports, columns=['sampleID', 'sampleName', 'processedText']).to_csv(
            root / 'reports.csv', index=False)
        self.ds = GeneHistopDataset(root / 'omics.csv', None, root, root / 'reports.csv', None)

    def test_eligible_slides_and_patient_isolation(self):
        df = patient_folds(self.ds)
        self.assertEqual(df.patient_id.nunique(), 21)
        self.assertEqual(len(df), 41)
        self.assertTrue(df.groupby('patient_id').test_fold.nunique().eq(1).all())
        seen = []
        for fold in range(5):
            train, test = fold_loaders(self.ds, df, fold, 4, num_workers=0)
            a, b = train.dataset.indices, test.dataset.indices
            self.assertFalse(set(df.iloc[a].patient_id) & set(df.iloc[b].patient_id))
            self.assertEqual(sorted(a + b), list(range(len(self.ds))))
            seen.extend(b)
            for gene, _, image, text, _, censor, _ in test:
                self.assertTrue(torch.equal(gene[:, 0], image[:, 0]))
                self.assertTrue(torch.equal(censor, 1 - image[:, 0] % 2))
                self.assertTrue(all(t.startswith('text ') for t in text))
        self.assertEqual(sorted(seen), list(range(len(self.ds))))
        unique = df.drop_duplicates('patient_id')
        for event in (0, 1):
            counts = unique[unique.patient_id.str[-1].astype(int) % 2 == event].test_fold.value_counts()
            self.assertEqual(len(counts), 5)
            self.assertLessEqual(counts.max() - counts.min(), 1)

    def test_stable_patient_assignment_and_conflicting_events(self):
        before = patient_folds(self.ds).set_index('sampleName').sort_index()
        self.ds.valid_indices.reverse()
        after = patient_folds(self.ds).set_index('sampleName').sort_index()
        pd.testing.assert_frame_equal(before, after)
        self.ds.gene_data.iat[1, 3] = 0
        with self.assertRaisesRegex(ValueError, 'Conflicting event'):
            patient_folds(self.ds)
