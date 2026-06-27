import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pandas as pd
from torch.utils.data import Dataset
from app.services.feature_extractor import FeatureExtractor


class RedditSchizophreniaDataset(Dataset):
    def __init__(self, csv_path, extractor, max_samples=2000):
        df = pd.read_csv(csv_path)
        df = df[df['selftext'].str.strip().astype(bool)].copy()
        df = df.dropna(subset=['selftext', 'is_schizophrenic'])
        df['is_schizophrenic'] = df['is_schizophrenic'].astype(int)

        schizo = df[df['is_schizophrenic'] == 1].head(max_samples // 2)
        non_schizo = df[df['is_schizophrenic'] == 0].head(max_samples // 2)
        self.df = pd.concat([schizo, non_schizo]).sample(frac=1, random_state=42).reset_index(drop=True)
        self.extractor = extractor

        print(f"Dataset: {len(self.df)} samples")
        print(f"  Schizophrenic: {self.df['is_schizophrenic'].sum()}")
        print(f"  Non-schizophrenic: {(self.df['is_schizophrenic'] == 0).sum()}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row['selftext'])[:512]

        ssl_features = self.extractor.get_ssl_features(text)
        ling_features = self.extractor.get_linguistic_features(text)
        label = torch.tensor(int(row['is_schizophrenic']), dtype=torch.long)

        return ssl_features, ling_features, label