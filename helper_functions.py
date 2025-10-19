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


def confusion_matrix(y_true, y_pred, labels=[1, 2, 3, 4]): # Added fixed labels
    """
    Compute confusion matrix using a fixed set of labels (1, 2, 3, 4).

    Parameters:
        y_true (ndarray): True labels.
        y_pred (ndarray): Predicted labels.
        labels (list/ndarray): Fixed unique class labels to ensure matrix size.

    Returns:
        tuple:
            - cm (ndarray): Confusion matrix (rows: true, cols: predicted).
            - labels (ndarray): Unique class labels used (now fixed).
    """
    
    label_to_i = {lab: i for i, lab in enumerate(labels)}
    n_labels = len(labels)
    cm = np.zeros((n_labels, n_labels), dtype=int)

    for t, p in zip(y_true, y_pred):
        # Only count if the label is one of the expected ones (1, 2, 3, 4)
        if t in label_to_i and p in label_to_i:
            cm[label_to_i[t], label_to_i[p]] += 1
        # Ignore samples with unexpected labels for this coursework (shouldn't happen with the provided data)

    return cm, np.array(labels)
    

def k_fold_split(n_samples, n_splits=10, random_state=42):
    """
    Generate indices for K-fold cross-validation.
    
    Parameters:
        n_samples (int): Total number of samples in the dataset.
        n_splits (int): Number of folds (default 10).
        random_state (int): Seed for reproducibility.
        
    Returns:
        list of tuples: Each tuple contains (train_indices, test_indices).
    """
    rng = np.random.default_rng(random_state)
    
    # Create an array of all indices and shuffle them
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    
    # Calculate the size of each fold
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[:n_samples % n_splits] += 1
    
    current = 0
    folds = []
    for fold_size in fold_sizes:
        start, stop = current, current + fold_size
        test_indices = indices[start:stop]
        
        # Train indices are all indices NOT in the current test set
        train_indices = np.concatenate([indices[:start], indices[stop:]])
        
        folds.append((train_indices, test_indices))
        current = stop
        
    return folds


def recall_precision_f1_scores(cm):
    """
    Compute recall, precision, and F1-measure per class from a confusion matrix.

    Parameters:
        cm (ndarray): Confusion matrix (rows: true, cols: predicted).

    Returns:
        tuple: (recall_rates, precision_rates, f1_measures)
    """
    # True Positives (TP) are the diagonal elements
    tp = np.diag(cm)
    
    # False Positives (FP) are the sum of the column (predicted) minus TP
    fp = np.sum(cm, axis=0) - tp
    
    # False Negatives (FN) are the sum of the row (true) minus TP
    fn = np.sum(cm, axis=1) - tp
    
    # Recall (Sensitivity/True Positive Rate): TP / (TP + FN)
    # The true label is in the row (axis=1 sum of CM)
    recall_rates = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
    
    # Precision (Positive Predictive Value): TP / (TP + FP)
    # The predicted label is in the column (axis=0 sum of CM)
    precision_rates = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
    
    # F1-measure: 2 * (Precision * Recall) / (Precision + Recall)
    denominator = precision_rates + recall_rates
    f1_measures = np.divide(2 * precision_rates * recall_rates, 
                            denominator, 
                            out=np.zeros_like(tp, dtype=float), 
                            where=denominator != 0)
    
    return recall_rates, precision_rates, f1_measures
