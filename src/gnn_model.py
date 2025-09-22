# src/gnn_model.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv
from torch.nn import Dropout

class GCNClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, out_channels=1, dropout_rate=0.5):
        super().__init__()
        self.dropout = Dropout(dropout_rate)
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.edge_mlp = nn.Sequential(
            nn.Linear(4, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_channels, hidden_channels)
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 3, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_channels, out_channels)
        )

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        x = self.dropout(F.relu(self.conv1(x, edge_index)))
        x = self.dropout(F.relu(self.conv2(x, edge_index)))
        src, dst = edge_index
        src_emb = x[src]
        dst_emb = x[dst]
        edge_emb = self.edge_mlp(edge_attr)
        cat = torch.cat([src_emb, dst_emb, edge_emb], dim=1)
        out = self.classifier(cat).squeeze(1)
        return out

def loss_fn(pred_logits, labels):
    return F.binary_cross_entropy_with_logits(pred_logits, labels)