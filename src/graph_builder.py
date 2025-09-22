# src/graph_builder.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pandas as pd
import numpy as np
from torch_geometric.data import Data

def build_transaction_graph(df):
    all_nodes = pd.concat([df['nameOrig'], df['nameDest']]).unique()
    node_map = {node: i for i, node in enumerate(all_nodes)}
    num_nodes = len(all_nodes)

    src = df['nameOrig'].map(node_map).values
    dst = df['nameDest'].map(node_map).values
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    edge_attr_cols = ['amount_log', 'type_enc', 'amount_per_step', 'dest_is_merchant']
    edge_attr = torch.tensor(df[edge_attr_cols].values, dtype=torch.float)
    edge_attr = torch.nan_to_num(edge_attr, nan=0.0)

    edge_label = torch.tensor(df['isFraud'].values, dtype=torch.float)
    edge_label = torch.nan_to_num(edge_label, nan=0.0)

    is_merchant = np.array([1 if node.startswith('M') else 0 for node in all_nodes])
    orig_bal = df.groupby('nameOrig')['oldbalanceOrg'].mean().fillna(0)
    dest_bal = df.groupby('nameDest')['oldbalanceDest'].mean().fillna(0)
    avg_bal = pd.Series(0.0, index=all_nodes)
    avg_bal.update(orig_bal)
    avg_bal.update(dest_bal)
    avg_bal = (avg_bal + dest_bal + orig_bal) / 3
    avg_bal = avg_bal.fillna(0)
    x = torch.tensor(np.column_stack([is_merchant, avg_bal.values]), dtype=torch.float)
    x = torch.nan_to_num(x, nan=0.0)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, edge_label=edge_label, num_nodes=num_nodes)
    return data, node_map