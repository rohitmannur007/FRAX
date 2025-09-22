# src/ctgan_generator.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from src.data_prep import load_data, basic_cleaning, feature_engineering

def generate_synthetic(df, num_samples=5000):
    catalog = ['amount', 'step', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'type_enc']
    X = df[catalog].copy()
    y = df['isFraud'].copy()
    X = X.fillna(0)
    if len(y[y == 1]) < 10:
        print("Warning: Fewer than 10 fraud cases; returning original fraud cases")
        samples = df[df['isFraud'] == 1][catalog + ['nameOrig', 'nameDest', 'isFraud', 'type']].copy()
        return samples
    smote = SMOTE(sampling_strategy={1: num_samples}, random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    samples = pd.DataFrame(X_resampled[y_resampled == 1], columns=catalog)
    samples['isFraud'] = 1
    samples['nameOrig'] = ['C_fake_' + str(i) for i in range(len(samples))]
    samples['nameDest'] = ['C_fake_dest_' + str(i) for i in range(len(samples))]
    samples['type'] = le.inverse_transform(samples['type_enc'].astype(int))
    samples.drop('type_enc', axis=1, inplace=True)
    return samples

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--n', type=int, default=5000)
    args = parser.parse_args()

    df = load_data(args.data_path)
    df = basic_cleaning(df)
    df, le = feature_engineering(df)
    fake = generate_synthetic(df, num_samples=args.n)
    os.makedirs('data/generated', exist_ok=True)
    fake.to_csv('data/generated/synthetic_fraud.csv', index=False)
    print("Saved synthetic fraud examples to data/generated/synthetic_fraud.csv")