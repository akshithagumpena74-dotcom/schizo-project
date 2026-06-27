import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from app.models.fusion_model import FusionModel
from app.services.feature_extractor import FeatureExtractor
from training.dataset import SchizophreniaSeverityDataset
import yaml, os

# Load config
with open("training/config.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Setup
extractor = FeatureExtractor()
full_dataset = SchizophreniaSeverityDataset(
    labels_csv="data/raw/labels.csv",
    transcripts_dir="data/raw/transcripts/",
    extractor=extractor
)

# Subject-independent splits: 70 / 15 / 15
n = len(full_dataset)
n_train = int(0.7 * n)
n_val = int(0.15 * n)
n_test = n - n_train - n_val
train_set, val_set, test_set = random_split(full_dataset, [n_train, n_val, n_test])

train_loader = DataLoader(train_set, batch_size=cfg['batch_size'], shuffle=True)
val_loader = DataLoader(val_set, batch_size=cfg['batch_size'])

# Model
model = FusionModel(
    ssl_dim=768,
    ling_dim=13,
    hidden_dim=cfg['hidden_dim'],
    num_heads=cfg['num_heads']
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, patience=cfg['patience'], factor=0.5
)
loss_fn = nn.MSELoss()

best_val_loss = float('inf')

for epoch in range(cfg['epochs']):
    # --- Train ---
    model.train()
    train_loss = 0
    for ssl_feat, ling_feat, labels in train_loader:
        ssl_feat, ling_feat, labels = ssl_feat.to(DEVICE), ling_feat.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        preds = model(ssl_feat, ling_feat)
        loss = loss_fn(preds, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # --- Validate ---
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for ssl_feat, ling_feat, labels in val_loader:
            ssl_feat, ling_feat, labels = ssl_feat.to(DEVICE), ling_feat.to(DEVICE), labels.to(DEVICE)
            preds = model(ssl_feat, ling_feat)
            val_loss += loss_fn(preds, labels).item()

    scheduler.step(val_loss)
    print(f"Epoch {epoch+1} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(model.state_dict(), "checkpoints/best_model.pt")
        print("  → Saved best model")