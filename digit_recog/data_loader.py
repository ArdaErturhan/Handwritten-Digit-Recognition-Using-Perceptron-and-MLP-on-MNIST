"""
data_loader.py
--------------
Loads the MNIST dataset from CSV format (Kaggle format).
Expected columns: 'label', followed by 784 pixel columns named pixel0..pixel783.

No ML libraries used – only Pandas for CSV I/O and NumPy for normalization.
"""

import numpy as np
import pandas as pd


def load_mnist_csv(train_path, test_path=None, max_train=None, max_test=None):
    """
    Load MNIST dataset from CSV files.

    Args:
        train_path  : Path to training CSV (must contain a 'label' column).
        test_path   : Optional path to test CSV. May or may not contain 'label'.
        max_train   : Limit training samples (None = use all).
        max_test    : Limit test samples (None = use all).

    Returns:
        X_train (n, 784) float32 in [0, 1]
        y_train (n,)     int32
        X_test  (m, 784) float32 in [0, 1]  or None
        y_test  (m,)     int32               or None
    """
    # ── Training data ──────────────────────────────────
    df_train = pd.read_csv(train_path)

    if 'label' not in df_train.columns:
        raise ValueError("Training CSV must contain a 'label' column.")

    y_train = df_train['label'].values.astype(np.int32)
    X_train = (df_train.drop(columns=['label']).values.astype(np.float32) / 255.0)

    if max_train is not None and max_train > 0:
        X_train = X_train[:max_train]
        y_train = y_train[:max_train]

    # ── Test data (optional) ────────────────────────────
    X_test, y_test = None, None

    if test_path:
        df_test = pd.read_csv(test_path)

        if 'label' in df_test.columns:
            y_test = df_test['label'].values.astype(np.int32)
            X_test = (df_test.drop(columns=['label']).values.astype(np.float32) / 255.0)
        else:
            # Kaggle-style test file without labels
            X_test = df_test.values.astype(np.float32) / 255.0
            y_test = None

        if max_test is not None and max_test > 0:
            X_test = X_test[:max_test]
            if y_test is not None:
                y_test = y_test[:max_test]

    return X_train, y_train, X_test, y_test


def split_train_val(X, y, val_ratio=0.1, seed=42):
    """Split arrays into train / validation sets (stratified by default order)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    val_n = max(1, int(n * val_ratio))
    return (X[idx[val_n:]], y[idx[val_n:]],
            X[idx[:val_n]], y[idx[:val_n]])
