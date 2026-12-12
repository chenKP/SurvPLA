import os
import random
import re
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset, Subset


class GeneHistopDataset(Dataset):
    def __init__(self, gene_expression_file, select_data ,image_dir, diagnostic_reports, token, transform=None):
        self.gene_data = pd.read_csv(gene_expression_file)
        self.image_dir = image_dir
        self.diagnostic_reports_data = pd.read_csv(diagnostic_reports)
        self.transform = transform
        self.text_len = self.diagnostic_reports_data.iloc[:, 2].astype(str).str.len().max()
        self.gene = None
        self.img = None
        self.label = None
        self.event_time=None
        self.survival_status = None
        self.sample_id = None
        self.diagnostic = None
        #筛选需要的基因
        # self.gene_data = self.gene_data[select_data]
        # 记录有效样本的索引
        self.valid_indices = []
        report_names = set(self.diagnostic_reports_data['sampleName'])
        reports = self.diagnostic_reports_data
        report_keys = set(zip(reports.iloc[:, 0], reports['sampleName']))
        for idx in range(len(self.gene_data)):
            sample_name = self.gene_data.iloc[idx, 1]
            image_path = os.path.join(self.image_dir, f"{sample_name}.pt")
            if os.path.exists(image_path):
                if sample_name in report_names:
                    if any((f'{sample_name}_{i}', sample_name) not in report_keys for i in range(5)):
                        raise ValueError(f'Expected five report variants for {sample_name}')
                    self.valid_indices.append(idx)

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        # 使用 valid_indices 获取有效样本的真实索引
        real_idx = self.valid_indices[idx]
        # 获取样本名和基因表达数据
        sample_id = self.gene_data.iloc[real_idx, 0]
        self.sample_id = sample_id
        sample_name = self.gene_data.iloc[real_idx, 1]
        gene_expression = self.gene_data.iloc[real_idx, 6:-1].values.astype(float)
        time = self.gene_data.iloc[real_idx, 2] 
        self.event_time = torch.tensor(time ,dtype=torch.float32)
        self.survival_status = torch.tensor(self.gene_data.iloc[real_idx, 3])
        #反转生存状态标签0-死，1活
        self.survival_status = 1-self.survival_status
        label = self.gene_data.iloc[real_idx, 4]

        # 读取对应的病理图像特征
        image_feat_path = os.path.join(self.image_dir, f"{sample_name}.pt")
        image_feat  = torch.load(image_feat_path,weights_only=True)
        dig_sample_name = f"{sample_name}_{random.randint(0, 4)}"#随机选择相同样本对应的5份诊断报告中的一份 #random.randint(0, 4)
        matching_rows = self.diagnostic_reports_data[
                            self.diagnostic_reports_data.iloc[:, 0] == dig_sample_name
                        ]

        text = matching_rows.iloc[0, 2]
        if len(text) < self.text_len:
            text = text.ljust(self.text_len)  # 右侧补空格
        else:
            text = text[:self.text_len]  # 截取前n个字符
        # self.diagnostic = self.token.token(text)
        self.diagnostic = text
        self.gene = torch.tensor(gene_expression, dtype=torch.float32)
        self.label = torch.tensor(label)
        self.img =  image_feat
        return self.gene, self.label, self.img, self.diagnostic,self.event_time, self.survival_status,self.sample_id
    def get_size(self):
        real_idx = self.valid_indices[0]
        sample_name = self.gene_data.iloc[real_idx, 1]
        gene_expression = self.gene_data.iloc[real_idx, 6:-1].values.astype(float)
        image_path = os.path.join(self.image_dir, f"{sample_name}.pt")
        image  = torch.load(image_path, weights_only=True)
        return gene_expression.shape, image.shape


def patient_folds(dataset, seed=48):
    """Assign each patient to one test fold, using only eligible slide rows."""
    events = {}
    patients = []
    for raw in dataset.valid_indices:
        slide = str(dataset.gene_data.iat[raw, 1])
        match = re.match(r'^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-|$)', slide.upper())
        if not match:
            raise ValueError(f'Invalid TCGA slide barcode at row {raw}: {slide}')
        patient = match.group(1)
        event = dataset.gene_data.iat[raw, 3]
        if pd.isna(event) or event not in (0, 1):
            raise ValueError(f'Expected a binary event for {patient}')
        if patient in events and events[patient] != event:
            raise ValueError(f'Conflicting event status for {patient}')
        events[patient] = int(event)
        patients.append(patient)

    ids = sorted(events)
    labels = [events[pid] for pid in ids]
    if min(labels.count(0), labels.count(1)) < 5:
        raise ValueError('Five folds require at least five patients per event class.')
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    assignment = {}
    for fold, (_, test) in enumerate(splitter.split(ids, labels)):
        for i in test:
            assignment[ids[i]] = fold
    return pd.DataFrame({
        'patient_id': patients,
        'sampleName': dataset.gene_data.iloc[dataset.valid_indices, 1].tolist(),
        'test_fold': [assignment[pid] for pid in patients],
    })


def fold_loaders(dataset, assignments, fold, batch_size, num_workers=1):
    """Subset indices refer to dataset positions, not raw CSV row numbers."""
    if fold not in range(5):
        raise ValueError('fold must be in 0..4')
    expected = dataset.gene_data.iloc[dataset.valid_indices, 1].tolist()
    if assignments['sampleName'].tolist() != expected:
        raise ValueError('Fold membership does not match the eligible slides.')
    held_out = assignments['test_fold'].to_numpy() == fold
    train = Subset(dataset, (~held_out).nonzero()[0].tolist())
    test = Subset(dataset, held_out.nonzero()[0].tolist())
    return (DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers),
            DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers))


def geneHistopDataloader(geneFile, selectData, imgDir, diagnostic_reports, token,
                         batchSize=8, *, fold, split_seed=48, split_path=None):
    dataset = GeneHistopDataset(geneFile, selectData, imgDir, diagnostic_reports, token)
    assignments = patient_folds(dataset, split_seed)
    train, test = fold_loaders(dataset, assignments, fold, batchSize)
    if split_path is not None:
        Path(split_path).parent.mkdir(parents=True, exist_ok=True)
        assignments.to_csv(split_path, index=False)
    gene_size, img_feat_size = dataset.get_size()
    return train, test, gene_size, img_feat_size


if __name__ == '__main__':
    from args import parse_args

    args, _ = parse_args()
    dataset = GeneHistopDataset(args.gene_dir, None, args.img_dir, args.diagnostic_reports, None)
    assignments = patient_folds(dataset, args.split_seed)
    output = Path(args.best_model_path) / 'folds.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(output, index=False)
    print(assignments.groupby('test_fold').agg(patients=('patient_id', 'nunique'),
                                                slides=('sampleName', 'size')))
    print(f'Saved {output}')
