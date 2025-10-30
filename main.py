import numpy as np
import helper_functions
from tree import DecisionTree
import sys
import os

# Set high recursion limit for deep trees
sys.setrecursionlimit(2000)
# Use a fixed random state for reproducibility across all experiments
RANDOM_STATE = 42

def evaluate_cross_validation(X, y, dataset_name, n_splits=10, max_depth=None, plot=True):
    """
    K-fold CV for an unpruned tree; returns accuracy, summed CM, per-class recall/precision/F1, and avg depth.
    Metrics are computed from the accumulated confusion matrix; labels are inferred from y.
    """
    print(f"\n{'-'*10} Starting {n_splits}-Fold Cross-Validation on {dataset_name} (UN-PRUNED) {'-'*10}")

    # Folds (keep your helper; non-stratified unless your helper supports it)
    folds = helper_functions.k_fold_split(len(y), n_splits=n_splits, random_state=RANDOM_STATE, y=y)

    # Infer label set once and keep it fixed across folds
    labels = np.unique(y)
    n_classes = len(labels)
    total_cm = np.zeros((n_classes, n_classes), dtype=int)
    total_depth = 0

    for fold_i, (train_idx, test_idx) in enumerate(folds):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test,  y_test  = X[test_idx],  y[test_idx]

        tree = DecisionTree(max_depth=max_depth)
        tree.fit(X_train, y_train)

        total_depth += tree.get_depth()

        # Plots for the first cross_val fold before pruning
        if plot and fold_i == 0:
            print("\n[Plotting tree from first fold]")
            tree.plot_tree(name=f'{dataset_name}_unpruned')

        y_pred = tree.predict(X_test)

        # Use the shared label order for fold CM
        cm_fold, _ = helper_functions.confusion_matrix(y_test, y_pred, labels=labels)
        total_cm += cm_fold

    # --- Compute final metrics from total confusion matrix ---
    metrics = helper_functions.classification_metrics(total_cm)
    avg_depth = total_depth / n_splits if n_splits > 0 else 0.0

    # --- Report ---
    print(f"\n--- RESULTS: {dataset_name} (UN-PRUNED / Step 3) ---")
    print(f"Average Tree Depth: {avg_depth:.2f}")
    print("\n1. Confusion Matrix (summed across all folds):")
    print(metrics['confusion_matrix'])
    print(f"\n2. Accuracy (from summed CM): {metrics['accuracy']:.4f}")
    print("\n3. Per-Class Recall, Precision, and F1:")
    for label, r, p, f in zip(labels,
                              metrics['recall_per_class'],
                              metrics['precision_per_class'],
                              metrics['f1_per_class']):
        print(f"  Class {label}: Recall={r:.4f}, Precision={p:.4f}, F1={f:.4f}")
    print(f"{'-'*100}")

    return (
        metrics['accuracy'],
        metrics['confusion_matrix'],
        metrics['recall_per_class'],
        metrics['precision_per_class'],
        metrics['f1_per_class'],
        avg_depth,
    )

def evaluate_nested_cross_validation(X, y, dataset_name, n_splits=10, max_depth=None, plot=True):
    """
    Nested K-fold CV (outer: test; inner: val for pruning) for a PRUNED tree.
    Computes accuracy, per-class metrics from the summed confusion matrix.
    """
    print(f"\n{'-'*10} Starting NESTED {n_splits}-Fold CV on {dataset_name} (PRUNED / Step 4) {'-'*10}")

    # Outer folds
    outer_folds = helper_functions.k_fold_split(len(y), n_splits=n_splits, random_state=RANDOM_STATE, y=y)

    # Fix label order once
    labels = np.unique(y)
    total_cm = np.zeros((len(labels), len(labels)), dtype=int)

    total_pruned_nodes = 0
    total_depth_before = 0
    total_depth_after  = 0

    for fold_i, (outer_train_idx, test_idx) in enumerate(outer_folds):
        # Outer split
        X_test, y_test = X[test_idx], y[test_idx]
        X_train_val, y_train_val = X[outer_train_idx], y[outer_train_idx]

        # Inner split (validation for pruning)
        # IMPORTANT: keep stratify consistent
        X_train, X_val, y_train, y_val = helper_functions.train_test_split(
            X_train_val, y_train_val, test_size=0.1, random_state=RANDOM_STATE, stratify=False
        )

        # Train full tree
        tree = DecisionTree(max_depth=max_depth)
        tree.fit(X_train, y_train)
        total_depth_before += tree.get_depth()

        # Prune on validation
        pruned_count = tree.prune(X_val, y_val)
        total_pruned_nodes += pruned_count
        total_depth_after += tree.get_depth()

        # Plot after pruning (only for first fold)
        if plot and fold_i == 0:
            print("\n[Plotting tree after pruning]")
            tree.plot_tree(name=f'{dataset_name}_pruned')

        # Evaluate on outer test
        y_pred = tree.predict(X_test)
        cm_fold, _ = helper_functions.confusion_matrix(y_test, y_pred, labels=labels)
        total_cm += cm_fold

    # Metrics from summed CM
    metrics = helper_functions.classification_metrics(total_cm)
    avg_accuracy    = metrics['accuracy']
    recall          = metrics['recall_per_class']
    precision       = metrics['precision_per_class']
    f1              = metrics['f1_per_class']
    avg_pruned_nodes = total_pruned_nodes / n_splits if n_splits > 0 else 0.0
    avg_depth_before = total_depth_before / n_splits if n_splits > 0 else 0.0
    avg_depth_after  = total_depth_after  / n_splits if n_splits > 0 else 0.0

    # Report
    print(f"\n--- RESULTS: {dataset_name} (PRUNED / Step 4) ---")
    print(f"Average Nodes Pruned: {avg_pruned_nodes:.2f}")
    print(f"Average Tree Depth (Before): {avg_depth_before:.2f}")
    print(f"Average Tree Depth (After):  {avg_depth_after:.2f}")
    print("\n1. Confusion Matrix (summed over outer test folds):")
    print(metrics['confusion_matrix'])
    print(f"\n2. Accuracy (from summed CM): {avg_accuracy:.4f}")
    print("\n3. Per-Class Recall, Precision, F1:")
    for lbl, r, p, f in zip(labels, recall, precision, f1):
        print(f"  Class {lbl}: Recall={r:.4f}, Precision={p:.4f}, F1={f:.4f}")
    print(f"{'-'*100}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Assuming 'wifi_db' is in the current working directory or relative to the script
    clean_data_path = os.path.join(script_dir, 'wifi_db', 'clean_dataset.txt')
    noisy_data_path = os.path.join(script_dir, 'wifi_db', 'noisy_dataset.txt')   
    
    # Fallback paths for file finding based on typical project structure
    if not os.path.exists(clean_data_path):
        clean_data_path = os.path.join(os.path.dirname(script_dir), 'wifi_db', 'clean_dataset.txt')
        noisy_data_path = os.path.join(os.path.dirname(script_dir), 'wifi_db', 'noisy_dataset.txt')

    try:
        # Load the data
        data_clean = np.loadtxt(clean_data_path)
        data_noisy = np.loadtxt(noisy_data_path)
    except FileNotFoundError:
        print(f"Error: Data files not found. Please ensure 'wifi_db' folder is accessible to {os.path.abspath(script_dir)}")
        return

    X_clean = data_clean[:, :-1]
    y_clean = data_clean[:, -1].astype(int)
    
    X_noisy = data_noisy[:, :-1]
    y_noisy = data_noisy[:, -1].astype(int)
    
    print("="*66)
    print("        COMP70050 Decision Tree Coursework Evaluation Script")
    print("="*66)

    print(f"\n{'='*20} STEP 1: TREE VISUALIZATION {'='*20}=")
    print("\n[Plotting tree on the whole clean set]")
    tree = DecisionTree()
    tree.fit(X_clean,y_clean)
    tree.plot_tree(name=f'tree_clean_full')

    # --- STEP 3: Evaluation of UN-PRUNED Trees (10-fold CV) ---
    print(f"\n{'='*20} STEP 3: UN-PRUNED TREE EVALUATION {'='*20}")
    evaluate_cross_validation(X_clean, y_clean, "Clean Dataset")
    evaluate_cross_validation(X_noisy, y_noisy, "Noisy Dataset")


    # --- STEP 4: Evaluation of PRUNED Trees (Nested 10-fold CV) ---
    print(f"\n{'='*20} STEP 4: PRUNED TREE EVALUATION (Nested CV) {'='*20}=")
    evaluate_nested_cross_validation(X_clean, y_clean, "Clean Dataset")
    evaluate_nested_cross_validation(X_noisy, y_noisy, "Noisy Dataset")



if __name__ == "__main__":
    main()