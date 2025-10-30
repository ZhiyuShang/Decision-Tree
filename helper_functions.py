import numpy as np
import matplotlib.pyplot as plt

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
        train_indices, test_indices = np.array([], dtype=int), np.array([], dtype=int)

        for label in np.unique(y):
            label_idx = np.where(y == label)[0] # np.where returns tuple
            rng.shuffle(label_idx)
            split = int(round(len(label_idx) * (1 - test_size)))
            train_indices = np.concatenate((train_indices, label_idx[:split]))
            test_indices = np.concatenate((test_indices, label_idx[split:]))
        rng.shuffle(train_indices)
        rng.shuffle(test_indices)

    else:
        # Random split
        idx = np.arange(num_data)
        rng.shuffle(idx)
        split = int(round(num_data * (1 - test_size)))
        train_indices, test_indices = idx[:split], idx[split:]

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def k_fold_split(n_samples, n_splits=10, random_state=42, stratify=False, y=None):
    """
    Generate indices for K-fold cross-validation (optionally stratified by labels).

    Parameters
    ----------
    n_samples : int
        Number of total samples.
    n_splits : int
        Number of folds (default: 10).
    random_state : int
        RNG seed.
    stratify : bool
        If True, perform stratified K-fold using class labels y.
        If False, perform regular random K-fold.
    y : array-like or None
        Class labels used only when stratify=True.

    Returns
    -------
    folds : list of (train_idx, test_idx)
        List of (train, test) index tuples for each fold.
    """
    rng = np.random.default_rng(random_state)

    if stratify:
        if y is None:
            raise ValueError("Stratified split requires labels y.")
        y = np.asarray(y)
        classes, y_indices = np.unique(y, return_inverse=True)
        class_counts = np.bincount(y_indices)

        # all classes must appear >= n_splits times
        if np.any(class_counts < n_splits):
            raise ValueError(
                f"Some classes have fewer samples than n_splits. "
                f"Class counts: {dict(zip(classes, class_counts))}"
            )

        # prepare per-fold test indices
        per_class_folds = [[] for _ in range(n_splits)]
        for cls_id, cls in enumerate(classes):
            cls_idx = np.where(y_indices == cls_id)[0]
            rng.shuffle(cls_idx)
            cls_chunks = np.array_split(cls_idx, n_splits)
            for k in range(n_splits):
                per_class_folds[k].append(cls_chunks[k])

        folds = []
        all_indices = np.arange(n_samples)
        for k in range(n_splits):
            test_idx = np.concatenate(per_class_folds[k])
            mask = np.ones(n_samples, dtype=bool)
            mask[test_idx] = False
            train_idx = all_indices[mask]
            folds.append((train_idx, test_idx))
        return folds

    else:
        # Non-stratified (generic random K-fold)
        indices = np.arange(n_samples)
        rng.shuffle(indices)
        fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
        fold_sizes[:n_samples % n_splits] += 1

        current = 0
        folds = []
        for fold_size in fold_sizes:
            start, stop = current, current + fold_size
            test_idx = indices[start:stop]
            train_idx = np.concatenate([indices[:start], indices[stop:]])
            folds.append((train_idx, test_idx))
            current = stop
        return folds


def confusion_matrix(y_true, y_pred, labels=None):
    """
    Compute the confusion matrix for classification.

    Rows represent true classes and columns represent predicted classes.

    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    labels : array-like, optional
        Class label list to define matrix order. If None, inferred from data.

    Returns
    -------
    cm : ndarray
        Confusion matrix of shape (n_classes, n_classes).
    labels : ndarray
        Label values corresponding to matrix rows/columns.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Infer label set from both true and predicted arrays
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    label_to_index = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)

    for t, p in zip(y_true, y_pred):
        i = label_to_index[t]
        j = label_to_index[p]
        cm[i, j] += 1

    return cm, labels


def classification_metrics(cm):
    """
    Compute classification metrics from true and predicted labels.
    
    Returns accuracy, per-class recall, precision, and F1 scores.
    Optionally returns averaged metrics (macro-average).
    
    Parameters
    ----------
    cm: np.array
        confusion matrix
    average : bool, optional (default=True)
        If True, also compute and return macro-averaged recall, precision, and F1.
    
    Returns
    -------
    metrics : dict
        {
            'accuracy': float,
            'recall_per_class': np.ndarray,
            'precision_per_class': np.ndarray,
            'f1_per_class': np.ndarray,
            'recall_macro': float,
            'precision_macro': float,
            'f1_macro': float
        }
    """

    total = cm.sum()
    accuracy = (np.trace(cm) / total) if total > 0 else 0.0
    tp = np.diag(cm)
    fp = np.sum(cm, axis=0) - tp
    fn = np.sum(cm, axis=1) - tp

    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
    denom = recall + precision
    f1 = np.divide(2 * recall * precision, denom, out=np.zeros_like(denom, dtype=float), where=denom != 0)

    metrics = {
        'confusion_matrix': cm,
        'accuracy': accuracy,
        'recall_per_class': recall,
        'precision_per_class': precision,
        'f1_per_class': f1,
    }

    return metrics

