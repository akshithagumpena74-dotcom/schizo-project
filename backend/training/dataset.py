import os
import torch
import pandas as pd
from torch.utils.data import Dataset
from app.services.feature_extractor import FeatureExtractor

class SchizophreniaSeverityDataset(Dataset):
    def __init__(self, labels_csv, transcripts_dir, extractor):
        self.df = pd.read_csv(labels_csv)
        self.transcripts_dir = transcripts_dir
        self.extractor = extractor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        transcript_path = os.path.join(self.transcripts_dir, row['file_name'])
        
        with open(transcript_path, 'r') as f:
            text = f.read()

        # Extract both feature types
        ssl_features = self.extractor.get_ssl_features(text)       # transformer embedding
        ling_features = self.extractor.get_linguistic_features(text) # handcrafted NLP

        label = torch.tensor(row['bprs_score'], dtype=torch.float32)
        return ssl_features, ling_features, label