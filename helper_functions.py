import numpy as np


def train_test_split(X, y, test_size=0.2, random_state=42, stratify=True):
    """
    Split dataset into training and testing sets (optionally stratified by labels).

    Parameters:
        X (ndarray): Feature matrix.
        y (ndarray): Label vector.
        test_size (float): Fraction of data used for testing (default=0.2).
        random_state (int): Seed for reproducibility (default=42).
        stratify (bool): Whether to preserve class proportions (default=True).

    Returns:
        X_train, X_test, y_train, y_test (ndarrays): Split datasets.
    """
    rng = np.random.default_rng(random_state)
    num_data = len(y)

    if stratify:
        # Stratified split: similar class distribution
        train_idx, test_idx = [], []

        for label in np.unique(y):
            label_idx = np.where(y == label)[0] # np.where returns tuple
            rng.shuffle(label_idx)
            split = int(round(len(label_idx) * (1 - test_size)))
            train_idx.extend(label_idx[:split])
            test_idx.extend(label_idx[split:])
        train_idx, test_idx = np.array(train_idx), np.array(test_idx)
        rng.shuffle(train_idx)
        rng.shuffle(test_idx)

    else:
        # Random split
        idx = np.arange(num_data)
        rng.shuffle(idx)
        split = int(round(num_data * (1 - test_size)))
        train_idx, test_idx = idx[:split], idx[split:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def accuracy_score(y_true, y_pred):
    """
    Compute classification accuracy.

    Parameters:
        y_true (ndarray): True labels.
        y_pred (ndarray): Predicted labels.

    Returns:
        float: Fraction of correctly predicted samples.
    """
    return np.mean(y_true == y_pred)


def confusion_matrix(y_true, y_pred):
    """
    Compute confusion matrix.

    Parameters:
        y_true (ndarray): True labels.
        y_pred (ndarray): Predicted labels.

    Returns:
        tuple:
            - cm (ndarray): Confusion matrix (rows: true, cols: predicted).
            - labels (ndarray): Unique class labels.
    """
    labels = np.unique(np.concatenate([y_true, y_pred]))
    label_to_i = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)

    for t, p in zip(y_true, y_pred):
        cm[label_to_i[t], label_to_i[p]] += 1

    return cm, labels
