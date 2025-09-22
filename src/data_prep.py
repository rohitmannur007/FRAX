import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

def load_data(path):
    try:
        df = pd.read_csv(path)
        if df.empty:
            raise ValueError("CSV file is empty")
        return df
    except pd.errors.EmptyDataError:
        raise ValueError(f"No columns to parse from {path}. Check if the file is valid and not empty.")
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found at {path}. Ensure the dataset is in the data/ folder.")
    except Exception as e:
        raise ValueError(f"Error loading {path}: {str(e)}")

def basic_cleaning(df):
    expect_cols = ['step', 'type', 'amount', 'nameOrig', 'oldbalanceOrg', 'newbalanceOrig', 'nameDest', 'oldbalanceDest', 'newbalanceDest', 'isFraud']
    missing = [c for c in expect_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    df = df[expect_cols].copy()
    numeric_cols = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'isFraud']
    df[numeric_cols] = df[numeric_cols].fillna(0)
    df['type'] = df['type'].fillna('UNKNOWN')
    df['nameOrig'] = df['nameOrig'].fillna('UNKNOWN')
    df['nameDest'] = df['nameDest'].fillna('UNKNOWN')
    return df

def feature_engineering(df):
    df['delta_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig']
    df['delta_dest'] = df['oldbalanceDest'] - df['newbalanceDest']
    df['amount_log'] = np.log1p(df['amount'].clip(lower=0))
    df['amount_per_step'] = df['amount'] / (df['step'].replace(0, 1))
    df['dest_is_merchant'] = df['nameDest'].str.startswith('M').astype(int)
    le = LabelEncoder()
    df['type_enc'] = le.fit_transform(df['type'])
    df[['delta_orig', 'delta_dest', 'amount_log', 'amount_per_step', 'dest_is_merchant', 'type_enc']] = df[
        ['delta_orig', 'delta_dest', 'amount_log', 'amount_per_step', 'dest_is_merchant', 'type_enc']
    ].fillna(0)
    df['amount'] = df['amount'].clip(upper=df['amount'].quantile(0.99))
    return df, le

def get_tabular_features(df):
    features = ['amount', 'amount_log', 'amount_per_step', 'delta_orig', 'delta_dest', 'type_enc', 'dest_is_merchant']
    X = df[features].copy()
    y = df['isFraud'].astype(int).copy()
    return X, y

def prepare_data(path, synthetic_path=None):
    df = load_data(path)
    df = basic_cleaning(df)
    df, le = feature_engineering(df)
    
    if synthetic_path:
        synthetic = load_data(synthetic_path)
        synthetic = basic_cleaning(synthetic)
        synthetic, _ = feature_engineering(synthetic)
        df = pd.concat([df, synthetic], ignore_index=True)
    
    from src.graph_builder import build_transaction_graph
    data, node_map = build_transaction_graph(df)
    
    indices = np.arange(len(df))
    labels = df['isFraud'].values
    train_idx, test_idx = train_test_split(indices, test_size=0.2, stratify=labels, random_state=42)
    train_idx, val_idx = train_test_split(train_idx, test_size=0.125, stratify=labels[train_idx], random_state=42)
    
    return data, train_idx, val_idx, test_idx