import numpy as np
import helper_functions
from tree import DecisionTree

def main():
    # 1. load data
    data = np.loadtxt("cw1\wifi_db\clean_dataset.txt")
    X = data[:, :-1]
    y = data[:, -1].astype(int)

    # 2. split
    X_train, X_test, y_train, y_test = helper_functions.train_test_split(X, y, test_size=0.1)

    # 3. train
    tree = DecisionTree(max_depth=10)
    tree.fit(X_train, y_train)

    # 4. evaluate
    y_pred = tree.predict(X_test)
    acc = helper_functions.accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")

if __name__ == "__main__":
    main()
