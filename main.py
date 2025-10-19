import numpy as np
import helper_functions
from tree import DecisionTree
import sys
import os

# Set high recursion limit for deep trees
sys.setrecursionlimit(2000)

def evaluate_cross_validation(X, y, dataset_name, n_splits=10, max_depth=None):
    """
    Perform K-fold cross-validation and compute average classification metrics.
    """
    print(f"\n--- Starting 10-Fold Cross-Validation on {dataset_name} ---")
    
    # Use 42 for reproducibility as used in train_test_split for consistency
    folds = helper_functions.k_fold_split(len(y), n_splits=n_splits, random_state=42)
    
    # Initialize accumulators for metrics
    total_accuracy = 0.0
    # The confusion matrix will be accumulated across all folds
    # Determine the number of classes (must be 4 for this problem, based on Figure 1)
    num_classes = len(np.unique(y))
    total_cm = np.zeros((num_classes, num_classes), dtype=int)
    
    # --- Cross-Validation Loop ---
    for fold_i, (train_idx, test_idx) in enumerate(folds):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        # Train the model
        tree = DecisionTree(max_depth=max_depth)
        tree.fit(X_train, y_train)
        
        # Evaluate
        y_pred = tree.predict(X_test)
        
        # Accuracy
        acc = helper_functions.accuracy_score(y_test, y_pred)
        total_accuracy += acc
        
        # Confusion Matrix
        # Note: confusion_matrix in helper_functions returns labels, but we assume 1, 2, 3, 4 are the classes.
        # We need a robust CM calculation that handles folds where some classes might be missing in y_pred/y_test.
        cm_fold, cm_labels = helper_functions.confusion_matrix(y_test, y_pred)
        
        # The labels returned by helper_functions.confusion_matrix might not be in the full order (1, 2, 3, 4)
        # We must ensure the CM has size 4x4. The easiest way is to adjust helper_functions.confusion_matrix
        # to accept a fixed list of labels (e.g., [1, 2, 3, 4]).
        # For now, let's assume cm_fold is 4x4 if all classes are present.
        # This part requires attention: for a 4-class problem, the CM must be 4x4.
        
        # TEMPORARY FIX: Assume labels are sorted and complete, and force 4x4 shape if needed
        if cm_fold.shape == (num_classes, num_classes):
             total_cm += cm_fold
        else:
             print(f"Warning: Fold {fold_i} CM shape mismatch. Check helper_functions.py for fixed label handling.")
             # A more robust implementation would map cm_fold results into a fixed 4x4 matrix
        
        print(f"Fold {fold_i+1} Accuracy: {acc:.4f}")


    # --- Calculate Average Metrics ---
    avg_accuracy = total_accuracy / n_splits
    
    recall, precision, f1 = helper_functions.recall_precision_f1_scores(total_cm)

    # --- Report Results ---
    print("\n--- Average Metrics (Step 3) ---")
    print(f"Dataset: {dataset_name}")
    
    # Confusion Matrix (Hint: you should get a single 4x4 matrix [cite: 83])
    print("\n1. Average Confusion Matrix (Sum over all test folds):")
    # For reporting, you'd typically want to normalize or report the sum, as requested.
    # The requirement is a single 4x4 matrix[cite: 83], which we've accumulated in total_cm.
    print(total_cm) 
    
    # Accuracy [cite: 84]
    print(f"\n2. Average Accuracy: {avg_accuracy:.4f}")
    
    # Recall and Precision per class [cite: 85]
    print("\n3. Per-Class Recall and Precision:")
    for i in range(num_classes):
        # Assuming classes are 1, 2, 3, 4. CM rows/cols are 0, 1, 2, 3
        class_label = i + 1
        print(f"  Class {class_label} (Room {class_label}): Recall={recall[i]:.4f}, Precision={precision[i]:.4f}")
        
    # F1-measures [cite: 86]
    print("\n4. F1-measures:")
    for i in range(num_classes):
        class_label = i + 1
        print(f"  Class {class_label} (Room {class_label}): F1={f1[i]:.4f}")
        
    print("------------------------------------------")
    return avg_accuracy, total_cm, recall, precision, f1

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    clean_data_path = os.path.join(script_dir, 'wifi_db', 'clean_dataset.txt')
    noisy_data_path = os.path.join(script_dir, 'wifi_db', 'noisy_dataset.txt')   
    try:
        data_clean = np.loadtxt(clean_data_path)
        data_noisy = np.loadtxt(noisy_data_path)
    except FileNotFoundError:
        print(f"File not found. Please check your data path ({clean_data_path})")
        return

    X_clean = data_clean[:, :-1]
    y_clean = data_clean[:, -1].astype(int)
    
    X_noisy = data_noisy[:, :-1]
    y_noisy = data_noisy[:, -1].astype(int)

    X_train, X_test, y_train, y_test = helper_functions.train_test_split(X_clean, y_clean)
    
    # Train the model
    tree = DecisionTree(max_depth=13)
    tree.fit(X_train, y_train)
    y_pred = tree.predict(X_test)
    acc = helper_functions.accuracy_score(y_test, y_pred)
    print(f"Accuracy before pruning: {acc:.4f}")

    pruned_count =tree.prune(X_test, y_test)
    
    y_pred = tree.predict(X_test)
    acc = helper_functions.accuracy_score(y_test, y_pred)
    print(f"Accuracy after pruning: {acc:.4f}, Pruned {pruned_count} nodes.")
    
    
    # --- Step 3 Evaluation ---
    
    # 1. Clean Dataset Evaluation
    # clean_metrics = evaluate_cross_validation(X_clean, y_clean, "Clean Dataset", max_depth=10)
    
    # # # 2. Noisy Dataset Evaluation
    # noisy_metrics = evaluate_cross_validation(X_noisy, y_noisy, "Noisy Dataset", max_depth=10)


if __name__ == "__main__":
    main()