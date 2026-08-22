import numpy as np

EUL_MAC = 0.5772156649

def c_factor(n):
    '''
    This function is used to normalize score
    '''
    if n <= 1:
        return 0
    return 2 * (np.log(n-1) + EUL_MAC) - 2 * (n-1) / n

class IsolationTree:
    def __init__(self, height_limit):
        self.height_limit = height_limit
        self.root = None

    def fit(self, X, depth=0):
        if depth >= self.height_limit or len(X) <= 1:
            node = {'type': 'external', 'size': len(X)}
        else:
            n_features = X.shape[1]
            feature = np.random.randint(0, n_features)
            min_val, max_val = X[:, feature].min(), X[:, feature].max()
            if min_val == max_val:
                node = {'type': 'external', 'size': len(X)}
            else:
                split_value = np.random.uniform(min_val, max_val)
                left_mask = X[:, feature] < split_value
                right_mask = ~left_mask

                left_node = self.fit(X[left_mask], depth + 1)
                right_node = self.fit(X[right_mask], depth + 1)

                node = {                          
                    'type': 'internal',
                    'feature': feature,
                    'split_value': split_value,
                    'left': left_node,
                    'right': right_node
                }
        if depth == 0:                            
            self.root = node
        return node

    def path_length(self, x, node=None, depth=0):
        if node is None:
            node = self.root
        if node['type'] == 'external':
            return depth + c_factor(node['size'])
        if x[node['feature']] < node['split_value']:
            return self.path_length(x, node['left'], depth + 1)
        else:
            return self.path_length(x, node['right'], depth + 1)


class IsolationForest:
    # n_trees=100, sample_size=256 are the paper's recommended defaults.
    def __init__(self, n_trees=100, sample_size=256, random_state=None) -> None:
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.trees = []
        if random_state is not None:
            np.random.seed(random_state)

    def fit(self, X):
        n = len(X)
        self.sample_size = min(self.sample_size, n)
        self.height_limit = int(np.ceil(np.log2(self.sample_size)))
        self.trees = []
        for _ in range(self.n_trees):
            idx = np.random.choice(n, self.sample_size, replace=False)
            tree = IsolationTree(self.height_limit)
            tree.fit(X[idx])
            self.trees.append(tree)
        return self

    def anomaly_score(self, X):
        c_n = c_factor(self.sample_size)
        scores = np.zeros(len(X))
        for i, x in enumerate(X):
            path_lengths = [tree.path_length(x) for tree in self.trees]
            avg_path_length = np.mean(path_lengths)
            scores[i] = 2 ** (-avg_path_length / c_n)
        return scores