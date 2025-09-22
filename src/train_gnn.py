# src/train_gnn.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import argparse
from src.gnn_model import GCNClassifier
from src.data_prep import prepare_data

parser = argparse.ArgumentParser()
parser.add_argument("--data-path", type=str, required=True)
parser.add_argument("--synthetic-path", type=str, default="data/generated/synthetic_fraud.csv")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--device", type=str, default="cpu")
parser.add_argument("--save-dir", type=str, default="models")
args = parser.parse_args()

device = torch.device(args.device if torch.cuda.is_available() else "cpu")
os.makedirs(args.save_dir, exist_ok=True)

# Load data
data, train_idx, val_idx, test_idx = prepare_data(args.data_path, args.synthetic_path)
data = data.to(device)
train_idx = torch.tensor(train_idx, device=device)
val_idx = torch.tensor(val_idx, device=device)

# Model
in_channels = data.x.shape[1]
model = GCNClassifier(in_channels=in_channels).to(device)
optimizer = optim.Adam(model.parameters(), lr=args.lr)

# Reduced pos_weight for better balance
pos_weight = 2.0
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

# Early stopping
best_val_loss = float('inf')
patience = 10
counter = 0

# Training
log_file = os.path.join(args.save_dir, "metrics.csv")
with open(log_file, "w") as f:
    f.write("epoch,train_loss,val_loss\n")

for epoch in range(1, args.epochs + 1):
    model.train()
    optimizer.zero_grad()
    out = model(data)
    out = torch.nan_to_num(out, nan=0.0)
    loss = criterion(out[train_idx], data.edge_label[train_idx])
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_out = model(data)
        val_out = torch.nan_to_num(val_out, nan=0.0)
        val_loss = criterion(val_out[val_idx], data.edge_label[val_idx])

    print(f"Epoch {epoch}: train_loss={loss.item():.4f}, val_loss={val_loss.item():.4f}")
    with open(log_file, "a") as f:
        f.write(f"{epoch},{loss.item():.4f},{val_loss.item():.4f}\n")

    # Early stopping
    if val_loss.item() < best_val_loss:
        best_val_loss = val_loss.item()
        counter = 0
        torch.save(model.state_dict(), os.path.join(args.save_dir, "best_gnn_model.pt"))
    else:
        counter += 1
        if counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

# Save final model
model_path = os.path.join(args.save_dir, "gnn_model.pt")
torch.save(model.state_dict(), model_path)
print(f"Model saved to {model_path}")