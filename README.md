# CW1
# Decision Tree Classifier for WiFi Indoor Localization

This project is a Python implementation of a multi-class Decision Tree classifier from scratch, using NumPy. It is designed to work with continuous features and includes functionality for training, prediction, reduced-error pruning, and performance evaluation using cross-validation.

The model is evaluated on a WiFi-based indoor localization dataset, which aims to predict a room location (1-4) based on the signal strength of seven WiFi antennas.

## Features

*   **Decision Tree from Scratch**: A `DecisionTree` class built using only NumPy.
*   **Information Gain**: Uses entropy and information gain to find the optimal splits for continuous features.
*   **Hyperparameter Tuning**: Supports `max_depth`, `min_samples_split`, and `min_samples_leaf`.
*   **Reduced-Error Pruning**: Implements a pruning algorithm to reduce overfitting using a validation set.
*   **Cross-Validation**:
    *   10-fold cross-validation to evaluate the unpruned tree.
    *   Nested 10-fold cross-validation to evaluate the pruned tree.
*   **Performance Metrics**: Reports accuracy, confusion matrix, per-class recall, precision, and F1-score.
*   **Tree Visualization**: Generates and saves plots of the trained decision trees using Matplotlib.

## Project Structure

```
├── main.py                 # Main script to run the evaluation pipeline
├── tree.py                 # Contains the DecisionTree class implementation
├── helper_functions.py     # Utility functions for metrics and data splitting
├── wifi_db/
│   ├── clean_dataset.txt   # The clean version of the dataset
│   └── noisy_dataset.txt   # The noisy version of the dataset
├── plots/                    # Directory where tree visualizations are saved
└── README.md               # This file
```

### File Descriptions

*   **`main.py`**: This is the entry point of the project. It loads the clean and noisy datasets, then runs the evaluation pipeline which includes:
    1.  Visualizing a tree trained on the full clean dataset.
    2.  Evaluating an unpruned tree on both datasets using 10-fold cross-validation.
    3.  Evaluating a pruned tree on both datasets using nested 10-fold cross-validation.

*   **`tree.py`**: Defines the `DecisionTree` class. Its key methods are:
    *   `fit(X, y)`: Builds the tree from training data.
    *   `predict(X)`: Predicts class labels for new data.
    *   `prune(X_val, y_val)`: Prunes the tree based on performance on a validation set.
    *   `plot_tree(...)`: Visualizes the tree structure.

*   **`helper_functions.py`**: A module containing helper functions for:
    *   `k_fold_split()`: Splitting data for cross-validation.
    *   `train_test_split()`: A simple train-test splitter.
    *   `confusion_matrix()`: Computing the confusion matrix.
    *   `classification_metrics()`: Calculating accuracy, recall, precision, and F1-score from a confusion matrix.

## Dataset

The project uses the "Wireless Indoor Localization" dataset. Each row represents a measurement with 7 features (WiFi signal strengths) and 1 target label (room number, from 1 to 4).

*   `wifi_db/clean_dataset.txt`: The original dataset.
*   `wifi_db/noisy_dataset.txt`: A version of the dataset with added noise to test model robustness.

## Requirements

*   Python 3.x
*   NumPy
*   Matplotlib

## How to Run

To run the complete evaluation script, navigate to the project's root directory and execute `main.py`:

```bash
python main.py
```

The script will perform the following steps and print the results to the console:
1.  **Tree Visualization**: A plot of a tree trained on the entire clean dataset will be saved to the `plots/` directory as `tree_clean_full.png`.
2.  **Unpruned Tree Evaluation**: 10-fold cross-validation results for both the clean and noisy datasets will be displayed. A tree from the first fold will be saved as `Clean Dataset_unpruned.png` and `Noisy Dataset_unpruned.png`.
3.  **Pruned Tree Evaluation**: Nested 10-fold cross-validation results for both datasets will be displayed. A pruned tree from the first fold will be saved as `Clean Dataset_pruned.png` and `Noisy Dataset_pruned.png`.

### Expected Output

The console output will show detailed reports for each evaluation step, including:
*   Average tree depth.
*   A summed confusion matrix from all cross-validation folds.
*   Overall accuracy.
*   Per-class recall, precision, and F1-scores.

Tree plot images will be saved in the `plots/` directory.

