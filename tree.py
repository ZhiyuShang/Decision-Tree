import numpy as np
import os
import matplotlib.pyplot as plt

class DecisionTree:
    """
    A binary decision tree using information gain (entropy)
    for continuous features and multi-class labels. Nodes are dicts.
    """

    def __init__(self,
                 max_depth=None,    # Changed default to None for un-pruned trees in Step 3
                 min_samples_split=2,   # minimal number of samples to split, at least 2
                 min_samples_leaf=1,    # minimal number of leaf per node, at least 1
                 min_entropy_decrease=0.0,  # threshold for the decrease in entropy by splitting
                 random_state=42
                 ):
        """
        Initialize hyperparameters.
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_entropy_decrease = min_entropy_decrease
        self.random_state = random_state
        
        self.root = None    # dict node
        self.n_features_ = None
        self.classes_ = None


    @staticmethod
    def _entropy(y):
        """
        Shannon entropy H(y) in bits.
        """
        n_samples = len(y)
        if n_samples == 0:
            return 0.0
        
        # Count occurrences of each class
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / n_samples
        
        # Calculate entropy: -sum(p * log2(p))
        entropy = -np.sum(probabilities * np.log2(probabilities))
        return entropy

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
        Find the attribute and value that result in the highest information gain.
        """
        best_gain = -1.0
        best_split = None
        current_entropy = self._entropy(y)
        n_samples, n_features = X.shape

        for feature_i in range(n_features):
            # Get unique values and iterate through potential split points
            feature_values = X[:, feature_i]
            unique_sorted = np.sort(np.unique(feature_values))
            
            # Efficiently search for split points between adjacent unique values
            for i in range(len(unique_sorted) - 1):
                split_value = (unique_sorted[i] + unique_sorted[i+1]) / 2
                
                # Split the dataset
                left_indices = feature_values < split_value
                right_indices = ~left_indices
                
                y_left, y_right = y[left_indices], y[right_indices]
                n_left, n_right = len(y_left), len(y_right)
                
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                
                # Calculate Remainder (Weighted average of children's entropy)
                remainder = (n_left / n_samples) * self._entropy(y_left) + \
                            (n_right / n_samples) * self._entropy(y_right)
                
                # Information Gain
                gain = current_entropy - remainder
                
                if gain > best_gain:
                    best_gain = gain
                    best_split = {
                        'feature': feature_i,
                        'value': split_value,
                        'left_indices': left_indices,
                        'right_indices': right_indices
                    }

        return best_gain, best_split

    # Node factories
    def _make_leaf(self, prediction, depth, class_counts, n_samples, entropy):
        return {
            'leaf': True,
            'prediction': prediction,
            'depth': depth,
            'class_counts': class_counts,
            'n_samples': n_samples,
            'entropy': float(entropy),
        }

    def _make_internal(self, feature, value, left, right, depth, class_counts, entropy):
        return {
            'leaf': False,
            'feature': feature,
            'value': value,
            'left': left,
            'right': right,
            'depth': depth,
            'class_counts': class_counts,
            'entropy': float(entropy),
        }

    def _build_dict(self, X, y, depth):
        """
        Recursively builds the decision tree node (DECISION_TREE_LEARNING).
        """
        n_samples = len(y)
        entropy = float(self._entropy(y))
        # Class counts for the current node
        unique_labels, counts = np.unique(y, return_counts=True)
        class_counts = dict(zip(unique_labels, counts))
        prediction = unique_labels[np.argmax(counts)]

        # --- Stopping Conditions ---
        # 1. All samples have the same label
        if len(unique_labels) == 1:
            return self._make_leaf(prediction, depth, class_counts, n_samples, entropy)
        
        # 2. Max depth reached
        if self.max_depth is not None and depth >= self.max_depth:
            return self._make_leaf(prediction, depth, class_counts, n_samples, entropy)
        
        # 3. Min samples for split not met
        if n_samples < self.min_samples_split:
            return self._make_leaf(prediction, depth, class_counts, n_samples, entropy)

        # --- Splitting ---
        gain, split = self._best_split(X, y)

        if split is None or gain < self.min_entropy_decrease:
            return self._make_leaf(prediction, depth, class_counts, n_samples, entropy)

        # Recursive calls
        left_node = self._build_dict(X[split['left_indices']], y[split['left_indices']], depth + 1)
        right_node = self._build_dict(X[split['right_indices']], y[split['right_indices']], depth + 1)
        
        # Return internal node
        return self._make_internal(split['feature'], split['value'],
                               left_node, right_node,
                               depth, class_counts, entropy)

    def fit(self, X, y):
        """
        Train the decision tree.
        """
        self.n_features_ = X.shape[1]
        self.classes_ = np.unique(y)
        self.root = self._build_dict(X, y, depth=1)

    def _traverse_tree(self, x, node):
        """
        Traverse the tree for a single sample x.
        """
        if node['leaf']:
            return node['prediction']
        
        if x[node['feature']] < node['value']:
            return self._traverse_tree(x, node['left'])
        else:
            return self._traverse_tree(x, node['right'])

    def predict(self, X):
        """
        Predict labels for a matrix of samples X.
        """
        if self.root is None:
            return np.array([])
        
        predictions = [self._traverse_tree(x, self.root) for x in X]
        return np.array(predictions)
    
    # --- Depth Tracking Methods (NEW) ---
    def _get_node_depth(self, node):
        """Recursively compute the maximum depth of a node's subtree."""
        if node['leaf']:
            return node['depth']
        
        # The true depth is tracked in the dictionary during construction, 
        # but we re-calculate max depth for robust post-pruning analysis.
        return 1 + max(self._get_node_depth(node['left']), 
                       self._get_node_depth(node['right']))

    def get_depth(self):
        """Returns the maximum depth of the entire tree."""
        if self.root is None:
            return 0
        return self._get_node_depth(self.root) 
    
    def _predict_batch(self, X, subtree):
        # vectorized-ish wrapper using your existing _traverse_tree(x, node)
        if len(X) == 0:
            return np.array([], dtype=int)
        return np.array([self._traverse_tree(x, subtree) for x in X])

    def _path_to_node(self, node, target, path=None):
        """
        Return the list of constraints from 'node' (root) to 'target'.
        Each constraint is a tuple: (feature, value, direction) where
        direction in {'left','right'} corresponds to x[feature] < value or >= value.
        """
        if path is None:
            path = []
        if node is target:
            return path
        if node is None or node.get('leaf', False):
            return None

        # Try left
        p = self._path_to_node(node['left'], target,
                            path + [(node['feature'], node['value'], 'left')])
        if p is not None:
            return p

        # Try right
        p = self._path_to_node(node['right'], target,
                            path + [(node['feature'], node['value'], 'right')])
        return p

    def _mask_for_path(self, X, path):
        """
        Build a boolean mask for samples in X that satisfy all constraints in 'path'.
        """
        if len(X) == 0:
            return np.zeros(0, dtype=bool)
        mask = np.ones(len(X), dtype=bool)
        for feat, val, direction in path:
            if direction == 'left':
                mask &= (X[:, feat] < val)
            else:  # 'right'
                mask &= (X[:, feat] >= val)
        return mask

    def _get_samples_for_node(self, current_root, target_node, X):
        """
        Return a boolean mask for rows of X that reach target_node by applying
        the root->target split constraints.
        """
        path = self._path_to_node(current_root, target_node)
        if path is None:
            # target not reachable from current_root; no samples
            return np.zeros(len(X), dtype=bool)
        return self._mask_for_path(X, path)

    def prune(self, X_val, y_val):
        """
        Reduced Error Pruning using a separate validation set.
        Iteratively prunes internal nodes whose children are both leaves
        if the validation error at that node does not increase.
        Returns the total number of nodes pruned.
        """
        pruned_count = 0
        while True:
            nodes_to_prune = []
            self._find_prunable_nodes(self.root, nodes_to_prune)

            if not nodes_to_prune:
                break

            nodes_pruned_in_iteration = 0

            for node in nodes_to_prune:
                # Select only the validation samples that actually reach this node
                node_mask = self._get_samples_for_node(self.root, node, X_val)
                if not np.any(node_mask):
                    continue

                X_node_val = X_val[node_mask]
                y_node_val = y_val[node_mask]

                # BEFORE pruning: route those samples to the current node's children
                feat, thr = node['feature'], node['value']
                left_mask = (X_node_val[:, feat] < thr)
                right_mask = ~left_mask

                # Predict per-sample from each child subtree
                err_left = 0
                err_right = 0
                if np.any(left_mask):
                    y_pred_left = self._predict_batch(X_node_val[left_mask], node['left'])
                    err_left = np.sum(y_node_val[left_mask] != y_pred_left)
                if np.any(right_mask):
                    y_pred_right = self._predict_batch(X_node_val[right_mask], node['right'])
                    err_right = np.sum(y_node_val[right_mask] != y_pred_right)

                error_before = err_left + err_right

                # AFTER pruning: merge children counts → new leaf prediction (majority)
                merged_counts = {}
                for k, v in node['left'].get('class_counts', {}).items():
                    merged_counts[k] = merged_counts.get(k, 0) + v
                for k, v in node['right'].get('class_counts', {}).items():
                    merged_counts[k] = merged_counts.get(k, 0) + v

                if not merged_counts:
                    # Fallback: infer from validation labels at this node
                    # (useful if class_counts weren’t tracked in training)
                    unique, counts = np.unique(y_node_val, return_counts=True)
                    new_prediction = unique[np.argmax(counts)]
                else:
                    new_prediction = max(merged_counts, key=merged_counts.get)

                error_after = np.sum(y_node_val != new_prediction)

                # Prune if validation error does not increase
                if error_after <= error_before:
                    node['leaf'] = True
                    node['prediction'] = new_prediction
                    node['class_counts'] = merged_counts if merged_counts else {
                        int(lbl): int(cnt) for lbl, cnt in zip(*np.unique(y_node_val, return_counts=True))
                    }
                    node['left'] = None
                    node['right'] = None
                    nodes_pruned_in_iteration += 1
                    pruned_count += 1

            if nodes_pruned_in_iteration == 0:
                break

        return pruned_count

    def _find_prunable_nodes(self, node, nodes_list):
        """
        Recursively finds internal nodes whose children are both leaves.
        """
        if node is None or node['leaf']:
            return
        
        left, right = node['left'], node['right']
        
        # Pruning condition: internal node whose children are both leaves
        if left is not None and left['leaf'] and right is not None and right['leaf']:
            nodes_list.append(node)
            # Do NOT continue recursion down this branch, as it is a candidate for pruning
            return 
        
        # Continue searching
        self._find_prunable_nodes(left, nodes_list)
        self._find_prunable_nodes(right, nodes_list)



    def _assign_positions(self, root, plot_depth, x_pos, y_pos, idx, d=0):
        """Assign x/y coordinates to tree nodes for plotting.

        Performs an in-order traversal (left → node → right) so that 
        leaf nodes get unique horizontal positions, and internal nodes 
        are centered between their left and right children. Nodes deeper 
        than `plot_depth` are treated as synthetic leaves to prevent 
        overlap in the visualization.

        Args:
            root (dict): Current node in the tree.
            plot_depth (int): Maximum depth to plot; deeper nodes are
                treated as leaves.
            x_pos (dict): Mapping from id(node) to x-coordinate.
            y_pos (dict): Mapping from id(node) to y-coordinate.
            idx (list[int]): Mutable counter used to assign increasing
                x positions to leaves.
            d (int, optional): Current recursion depth. Defaults to 0.

        Returns:
            tuple[dict, dict]: The updated (x_pos, y_pos) mappings.
        """
        if root is None:
            return
        
        if d >= plot_depth:
            # prune below plot depth: treat as synthetic leaf to avoid overlaps
            x_pos[id(root)] = idx[0]; idx[0] += 1
            y_pos[id(root)] = d
            return

        if root["leaf"]:
            x_pos[id(root)] = idx[0]; idx[0] += 1
            y_pos[id(root)] = d
            return
        
        # left
        self._assign_positions(root["left"], plot_depth, x_pos, y_pos, idx, d + 1)
        xl = x_pos[id(root["left"])]

        # right
        self._assign_positions(root["right"], plot_depth, x_pos, y_pos, idx, d + 1)
        xr = x_pos[id(root["right"])]

        x_pos[id(root)] = (xl + xr) / 2.0
        y_pos[id(root)] = d

        return x_pos, y_pos
    
    def _draw_subtree(self, ax, node, x_pos, y_pos, plot_depth,
                    node_fontsize=9, leaf_fontsize=9,
                    hscale=0.3, vscale=0.5):
        """
        Recursively draw a subtree starting from `node`.
        - Leaves printed as 'leaf:<prediction>'
        - Thresholds shown with one decimal
        - White boxes with blue edges; orange connections
        """
        if node is None:
            return

        nid = id(node)
        x = x_pos[nid] * hscale
        y = y_pos[nid] * vscale

        # draw branches first
        if (not node["leaf"]) and (y_pos[nid] < plot_depth - 0.5):
            left, right = node["left"], node["right"]
            ax.plot([x, x_pos[id(left)] * hscale],  [y, y_pos[id(left)]  * vscale], color="tab:orange", lw=1.5)
            ax.plot([x, x_pos[id(right)] * hscale], [y, y_pos[id(right)] * vscale], color="tab:orange", lw=1.5)

            # recurse
            self._draw_subtree(ax, left,  x_pos, y_pos, plot_depth,
                            node_fontsize=node_fontsize, leaf_fontsize=leaf_fontsize,
                            hscale=hscale, vscale=vscale)
            self._draw_subtree(ax, right, x_pos, y_pos, plot_depth,
                            node_fontsize=node_fontsize, leaf_fontsize=leaf_fontsize,
                            hscale=hscale, vscale=vscale)

        # draw node box
        bbox_style = dict(boxstyle="round,pad=0.35", fc="white", ec="black", lw=1.2)
        if node["leaf"] or y_pos[nid] >= plot_depth - 1e-9:
            txt = f"leaf:{node['prediction']}"
            ax.text(x, y, txt, ha="center", va="center",
                    fontsize=leaf_fontsize, bbox=bbox_style)
        else:
            # support either 'attribute' or 'feature' key; show threshold with 1 decimal
            feat = node.get('attribute', node.get('feature', '?'))
            thr  = node.get('value', 0.0)
            txt = f"X[{feat}] ≤ {thr:.1f}"
            ax.text(x, y, txt, ha="center", va="center",
                    fontsize=node_fontsize, bbox=bbox_style)

    def plot_tree(self, node_fontsize=9, leaf_fontsize=9,
                hspace=0.5, vspace=0.8, figsize_scale=0.9,
                save_path='plots', title="Decision Tree", fmt="png", name=None):
        """
        Draw the tree with non-overlapping leaves using in-order leaf indexing.
        - White boxes with blue edges; orange connections
        - Leaf text: 'leaf:<prediction>'
        - Thresholds shown with one decimal
        - Robust saving: if `save_path` is a dir or has no extension, a filename is added.
        """
        root = self.root
        if root is None:
            raise ValueError("Tree not fitted.")

        # depth
        plot_depth = self.get_depth()

        # coordinates (compact integer grid)
        x_pos, y_pos, idx = {}, {}, [0]
        self._assign_positions(root, plot_depth, x_pos, y_pos, idx)

        # figure size (scaled by spacing)
        effective_leaves = int(max(x_pos.values())) + 1 if x_pos else 1
        width  = max(8, figsize_scale * effective_leaves * hspace)
        height = max(4, figsize_scale * plot_depth * vspace)

        fig, ax = plt.subplots(figsize=(width, height))
        ax.axis("off")

        # scaled limits
        ax.set_xlim(-0.5 * hspace, (effective_leaves - 0.5) * hspace)
        ax.set_ylim((plot_depth - 14) * vspace, -0.5 * vspace)
        ax.set_title(title, fontsize=12, pad=10)

        # draw recursively (apply scaling inside)
        self._draw_subtree(ax, root, x_pos, y_pos, plot_depth,
                        node_fontsize=node_fontsize, leaf_fontsize=leaf_fontsize,
                        hscale=hspace, vscale=vspace)

        plt.tight_layout()

        if save_path or name:

            if save_path is None:
                filename = f"{name}.{fmt}" if name else f"tree_plot.{fmt}"
                save_path = os.path.abspath(filename)

            filename = f"{name}.{fmt}" if name else f"tree_plot.{fmt}"
            full_path = os.path.join(save_path,filename)
            plt.savefig(full_path, bbox_inches="tight", format=fmt)
            print(f"**Tree plot saved to: {full_path}**")
            plt.close(fig)
        else:
            plt.show()


