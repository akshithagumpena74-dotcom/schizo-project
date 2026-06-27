import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from app.models.fusion_model import FusionModel
from app.services.feature_extractor import FeatureExtractor
from training.reddit_dataset import RedditSchizophreniaDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

CSV_PATH = "data/raw/Reddit-Based_Schizophrenia_Detection_Dataset.csv"
EPOCHS = 20
BATCH_SIZE = 8
LR = 5e-4
MAX_SAMPLES = 1000

print("Loading dataset...")
extractor = FeatureExtractor()
full_dataset = RedditSchizophreniaDataset(CSV_PATH, extractor, max_samples=MAX_SAMPLES)

n = len(full_dataset)
n_train = int(0.7 * n)
n_val = int(0.15 * n)
n_test = n - n_train - n_val
train_set, val_set, test_set = random_split(full_dataset, [n_train, n_val, n_test])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)

print(f"Train: {n_train} | Val: {n_val} | Test: {n_test}")

model = FusionModel(ssl_dim=768, ling_dim=13, hidden_dim=256, num_heads=4, num_classes=2).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
loss_fn = nn.CrossEntropyLoss()

best_val_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    train_correct = 0
    for ssl_feat, ling_feat, labels in train_loader:
        ssl_feat, ling_feat, labels = ssl_feat.to(DEVICE), ling_feat.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(ssl_feat, ling_feat)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        train_correct += (logits.argmax(1) == labels).sum().item()

    model.eval()
    val_loss = 0
    val_correct = 0
    with torch.no_grad():
        for ssl_feat, ling_feat, labels in val_loader:
            ssl_feat, ling_feat, labels = ssl_feat.to(DEVICE), ling_feat.to(DEVICE), labels.to(DEVICE)
            logits = model(ssl_feat, ling_feat)
            val_loss += loss_fn(logits, labels).item()
            val_correct += (logits.argmax(1) == labels).sum().item()

    train_acc = train_correct / n_train * 100
    val_acc = val_correct / n_val * 100
    scheduler.step(val_loss)

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.1f}% | Val Acc: {val_acc:.1f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(model.state_dict(), "checkpoints/best_model.pt")
        print(f"  → Saved best model (Val Acc: {val_acc:.1f}%)")

print("\n--- Test Results ---")
model.load_state_dict(torch.load("checkpoints/best_model.pt", map_location=DEVICE))
model.eval()
test_correct = 0
with torch.no_grad():
    for ssl_feat, ling_feat, labels in test_loader:
        ssl_feat, ling_feat, labels = ssl_feat.to(DEVICE), ling_feat.to(DEVICE), labels.to(DEVICE)
        logits = model(ssl_feat, ling_feat)
        test_correct += (logits.argmax(1) == labels).sum().item()

print(f"Test Accuracy: {test_correct/n_test*100:.1f}%")
print("Training complete! ✅")