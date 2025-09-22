# src/utils.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

def sample_fraud_cases(df, n=10):
    frauds = df[df['isFraud'] == 1]
    if frauds.shape[0] == 0:
        return frauds
    return frauds.sample(min(n, len(frauds)))

def prepare_row_for_explain(df_row):
    keys = ['type', 'amount', 'step', 'delta_orig', 'delta_dest', 'dest_is_merchant']
    d = {k: float(df_row[k]) if k in df_row and pd.notnull(df_row[k]) else 0 for k in keys}
    d['type'] = str(df_row['type']) if 'type' in df_row and pd.notnull(df_row['type']) else 'UNKNOWN'
    return d