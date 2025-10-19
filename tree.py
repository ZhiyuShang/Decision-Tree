import numpy as np

class DecisionTree:
    """
    A binary decision tree using information gain (entropy)
    for continuous features and multi-class labels. Nodes are dicts.
    """

    def __init__(self,
                 max_depth=10,
                 min_samples_split=2,
                 min_samples_leaf=1,
                 min_entropy_decrease=0.0,
                 random_state=42):
        """
        Initialize hyperparameters.

        Args:
            max_depth (int): Max tree depth.
            min_samples_split (int): Min samples to attempt a split.
            min_samples_leaf (int): Min samples in any leaf.
            min_entropy_decrease (float): Min info gain to accept a split.
            random_state (int): RNG seed (not used internally yet).
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_entropy_decrease = min_entropy_decrease
        self.random_state = random_state

        self.root = None                 # dict node
        self.n_features_ = None
        self.classes_ = None
        self.feature_importances_ = None # normalized split counts

    @staticmethod
    def _entropy(y):
        """
        Shannon entropy H(y) in bits.

        Args:
            y (array-like): Class labels.

        Returns:
            float: Entropy of y.
        """
        n_samples = len(y)
        if n_samples == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / n_samples
        p = p[p > 0]
        return -np.sum(p * np.log2(p)) if p.size > 0 else 0.0

    @staticmethod
    def _make_leaf_dict(y):
        """
        Build a leaf node dict.

        Args:
            y (array-like): Labels at this node.

        Returns:
            dict: Leaf node with prediction and stats.
        """
        vals, counts = np.unique(y, return_counts=True)
        pred = vals[np.argmax(counts)]
        entropy = DecisionTree._entropy(y)
        return {
            "attribute": None,
            "value": None,
            "left": None,
            "right": None,
            "leaf": True,
            "prediction": int(pred),
            "n_samples": int(len(y)),
            "class_counts": {int(v): int(c) for v, c in zip(vals, counts)},
            "entropy": float(entropy),
        }

    @staticmethod
    def _make_split_dict(feature, threshold, left_node, right_node, y_here):
        """
        Build an internal split node dict.

        Args:
            feature (int): Feature index.
            threshold (float): Split threshold.
            left_node (dict): Left child node.
            right_node (dict): Right child node.
            y_here (array-like): Labels at this node.

        Returns:
            dict: Split node with metadata.
        """
        return {
            "attribute": int(feature),
            "value": float(threshold),
            "left": left_node,
            "right": right_node,
            "leaf": False,
            "prediction": None,
            "n_samples": int(len(y_here)),
            "class_counts": None,
            "entropy": float(DecisionTree._entropy(y_here)),
        }

    def _best_split_for_feature(self, X_col, y):
        """
        Best threshold on one feature by information gain.

        Args:
            X_col (ndarray): Shape (n_samples,), one feature.
            y (ndarray): Shape (n_samples,), labels.

        Returns:
            (float, float|None): (best_gain, best_threshold).
        """
        n_data = len(y)
        if n_data < 2:
            return -np.inf, None

        order_idx = np.argsort(X_col, kind="mergesort")
        x_sorted = X_col[order_idx]
        y_sorted = y[order_idx]

        classes, y_indices = np.unique(y_sorted, return_inverse=True)
        n_classes = len(classes)

        left_counts = np.zeros(n_classes, dtype=int)
        right_counts = np.bincount(y_indices, minlength=n_classes)

        best_gain = -np.inf
        best_threshold = None
        total_entropy = self._entropy(y_sorted)

        for i in range(n_data - 1):
            c = y_indices[i]
            left_counts[c] += 1
            right_counts[c] -= 1

            if x_sorted[i] == x_sorted[i + 1]:
                continue

            n_left = i + 1
            right_n = n_data - n_left
            if n_left < self.min_samples_leaf or right_n < self.min_samples_leaf:
                continue

            h_left = self._entropy_from_counts(left_counts, n_left)
            h_right = self._entropy_from_counts(right_counts, right_n)

            weighted = (n_left / n_data) * h_left + (right_n / n_data) * h_right
            gain = total_entropy - weighted

            if gain > best_gain:
                best_gain = gain
                best_threshold = 0.5 * (x_sorted[i] + x_sorted[i + 1])

        return best_gain, best_threshold

    @staticmethod
    def _entropy_from_counts(counts, n_samples):
        """
        Calculate entropy from pre-computed class counts.

        Args:
            counts (ndarray): Array of class counts.
            n_samples (int): Total number of samples.

        Returns:
            float: Entropy in bits.
        """
        if n_samples == 0:
            return 0.0
        p = counts[counts > 0] / n_samples
        return -np.sum(p * np.log2(p))

    def _best_split(self, X, y):
        """
        Best (feature, threshold) by information gain across all features.

        Args:
            X (ndarray): Shape (n_samples, n_features).
            y (ndarray): Labels.

        Returns:
            (int|None, float|None, float): (feature, threshold, gain).
        """
        n_features = X.shape[1]
        best_gain = -np.inf
        best_feature = None
        best_threshold = None

        for j in range(n_features):
            gain, threshold = self._best_split_for_feature(X[:, j], y)
            if gain > best_gain:
                best_gain = gain
                best_feature = j
                best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def _build_dict(self, X, y, depth, split_counts):
        """
        Recursively build the tree.

        Args:
            X (ndarray): Data at this node.
            y (ndarray): Labels at this node.
            depth (int): Current depth.
            split_counts (ndarray): Per-feature split counter.

        Returns:
            dict: Root of the subtree.
        """
        unique_vals = np.unique(y)
        if (depth >= self.max_depth) or (len(unique_vals) == 1) or (len(y) < self.min_samples_split):
            return self._make_leaf_dict(y)

        feat, threshold, gain = self._best_split(X, y)
        if (feat is None) or (threshold is None) or (gain < self.min_entropy_decrease):
            return self._make_leaf_dict(y)

        left_mask = X[:, feat] <= threshold
        right_mask = ~left_mask
        if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
            return self._make_leaf_dict(y)

        split_counts[feat] += 1

        left_node = self._build_dict(X[left_mask], y[left_mask], depth + 1, split_counts)
        right_node = self._build_dict(X[right_mask], y[right_mask], depth + 1, split_counts)
        return self._make_split_dict(feat, threshold, left_node, right_node, y)

    def fit(self, X, y):
        """
        Train the decision tree.

        Args:
            X (ndarray): Shape (n_samples, n_features).
            y (ndarray): Shape (n_samples,), labels.

        Returns:
            DecisionTree: self.
        """
        X = np.asarray(X)
        y = np.asarray(y)
        assert X.ndim == 2 and y.ndim == 1 and X.shape[0] == y.shape[0], "Shape mismatch!"

        self.n_features_ = X.shape[1]
        self.classes_ = np.unique(y)

        split_counts = np.zeros(self.n_features_, dtype=float)
        self.root = self._build_dict(X, y, depth=0, split_counts=split_counts)

        total = split_counts.sum()
        self.feature_importances_ = (split_counts / total) if total > 0 else np.zeros_like(split_counts)
        return self

    @staticmethod
    def _predict_one_dict(node, x):
        """
        Traverse the tree for one sample.

        Args:
            node (dict): Root node.
            x (ndarray): Feature vector.

        Returns:
            int: Predicted class label.
        """
        while not node["leaf"]:
            f = node["attribute"]
            threshold = node["value"]
            node = node["left"] if x[f] <= threshold else node["right"]
        return node["prediction"]

    def predict(self, X):
        """
        Predict labels for samples.

        Args:
            X (ndarray): Shape (n_samples, n_features).

        Returns:
            ndarray: Predicted labels, shape (n_samples,).
        """
        X = np.asarray(X)
        return np.array([self._predict_one_dict(self.root, row) for row in X])

    def prune(self, X_val, y_val):
        """
        Perform reduced-error post-pruning on the tree using a validation set.

        The tree is pruned by replacing an internal node with a leaf node if the
        replacement results in an equal or lower error rate on the validation set.
        This process is repeated until no further improvements can be made.

        Args:
            X_val (ndarray): Validation feature data.
            y_val (ndarray): Validation labels.
        """
        X_val = np.asarray(X_val)
        y_val = np.asarray(y_val)

        all_pruned_cnt = 0

        while True:
            # Repeatedly pass over the tree until no more nodes are pruned
            pruned_count = self._find_prune_candidates(self.root, X_val, y_val)
            all_pruned_cnt += pruned_count
            if pruned_count == 0:
                break
        return all_pruned_cnt

    def _find_prune_candidates(self, node, X_val, y_val):
        """
        Recursively find and prune nodes, returning the count of pruned nodes.

        A node is a candidate for pruning if it is an internal node and both
        of its children are leaves.
        """
        if node['leaf']:
            return 0

        # Recursively prune children first (post-order traversal)
        pruned_count = self._find_prune_candidates(node['left'], X_val, y_val)
        pruned_count += self._find_prune_candidates(node['right'], X_val, y_val)

        # Check if this node is now a candidate for pruning
        if node['left']['leaf'] and node['right']['leaf']:
            # Get validation samples that fall into this node's subtree
            val_mask = (X_val[:, node['attribute']] <= node['value'])
            left_val_indices = np.where(val_mask)[0]
            right_val_indices = np.where(~val_mask)[0]

            # 1. Calculate error BEFORE pruning
            y_pred_left = np.full_like(y_val[left_val_indices], node['left']['prediction'])
            y_pred_right = np.full_like(y_val[right_val_indices], node['right']['prediction'])
            error_before = np.sum(y_val[left_val_indices] != y_pred_left) + \
                           np.sum(y_val[right_val_indices] != y_pred_right)

            # 2. Calculate error AFTER pruning
            # Determine the new leaf's prediction based on combined training counts
            merged_counts = {}
            for k, v in node['left']['class_counts'].items():
                merged_counts[k] = merged_counts.get(k, 0) + v
            for k, v in node['right']['class_counts'].items():
                merged_counts[k] = merged_counts.get(k, 0) + v
            
            if not merged_counts: # No training samples ended up here
                # This case is unlikely but possible. We can't prune.
                return pruned_count

            new_prediction = max(merged_counts, key=merged_counts.get)
            
            # All validation samples at this node get the new single prediction
            error_after = np.sum(y_val[left_val_indices] != new_prediction) + \
                          np.sum(y_val[right_val_indices] != new_prediction)

            # 3. Prune if error is not increased
            if error_after <= error_before:
                node['leaf'] = True
                node['prediction'] = new_prediction
                node['class_counts'] = merged_counts
                node['left'] = None
                node['right'] = None
                # No need to change attribute/value, they are now ignored
                pruned_count += 1

        return pruned_count
