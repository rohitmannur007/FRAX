# src/eval.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score, confusion_matrix, accuracy_score, precision_recall_curve
from src.data_prep import load_data, basic_cleaning, feature_engineering
from src.graph_builder import build_transaction_graph
from src.gnn_model import GCNClassifier

def evaluate(model, data, device='cpu'):
    model.eval()
    device = torch.device(device)
    data = data.to(device)
    with torch.no_grad():
        logits = model(data)
        logits = torch.nan_to_num(logits, nan=0.0)
        probs = torch.sigmoid(logits).cpu().numpy()
        probs = np.nan_to_num(probs, nan=0.0)
    labels = data.edge_label.cpu().numpy()
    labels = np.nan_to_num(labels, nan=0.0)
    preds = (probs >= 0.5).astype(int)

    # Dynamic threshold for best F1
    precisions, recalls, thresholds = precision_recall_curve(labels, probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if len(thresholds) > 0 else 0.5
    best_preds = (probs >= best_threshold).astype(int)

    acc = accuracy_score(labels, best_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, best_preds, average='binary', zero_division=0)
    roc_auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float('nan')
    pr_auc = average_precision_score(labels, probs) if len(set(labels)) > 1 else float('nan')

    cm = confusion_matrix(labels, best_preds)
    print(f"Best Threshold for F1: {best_threshold:.4f}")
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'confusion_matrix': cm,
        'probs': probs,
        'preds': best_preds,
        'labels': labels,
        'best_threshold': best_threshold
    }

def load_model(model_path, in_channels, device='cpu'):
    device = torch.device(device)
    model = GCNClassifier(in_channels=in_channels).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--model-path', default='models/gnn_model.pt')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out-preds', default='predictions.csv')
    args = parser.parse_args()

    df = load_data(args.data_path)
    df = basic_cleaning(df)
    df, le = feature_engineering(df)
    data, node_map = build_transaction_graph(df)

    model = load_model(args.model_path, in_channels=data.x.shape[1], device=args.device)
    results = evaluate(model, data, device=args.device)

    print("=== Evaluation ===")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1: {results['f1']:.4f}")
    print(f"ROC AUC: {results['roc_auc']:.4f}")
    print(f"PR AUC: {results['pr_auc']:.4f}")
    print("Confusion matrix:\n", results['confusion_matrix'])

    preds_df = df.copy()
    preds_df['pred_prob'] = results['probs']
    preds_df['pred_label'] = results['preds']
    preds_df.to_csv(args.out_preds, index=False)
    print(f"Saved predictions to {args.out_preds}")