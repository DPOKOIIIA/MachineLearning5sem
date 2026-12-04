import numpy as np
from collections import Counter


def find_best_split(feature_vector, target_vector):
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    if feature_vector.ndim != 1 or target_vector.ndim != 1 or len(feature_vector) != len(target_vector):
        raise ValueError("Vectors must be one-dimensional and have equal length")
    if len(feature_vector) < 2:
        return np.array([]), np.array([]), None, None
    order = np.argsort(feature_vector, kind="mergesort")
    values = feature_vector[order]
    targets = target_vector[order]
    positions = np.flatnonzero(values[:-1] < values[1:])
    thresholds = (values[positions] + values[positions + 1]) / 2
    if len(thresholds) == 0:
        return thresholds, np.array([]), None, None
    binary = (targets == 1).astype(float)
    positives = np.cumsum(binary)
    total = len(targets)
    left_n = positions + 1
    right_n = total - left_n
    left_pos = positives[positions]
    right_pos = positives[-1] - left_pos
    left_p = left_pos / left_n
    right_p = right_pos / right_n
    left_gini = 1 - left_p ** 2 - (1 - left_p) ** 2
    right_p_rate = right_pos / right_n
    right_gini = 1 - right_p_rate ** 2 - (1 - right_p_rate) ** 2
    ginis = -(left_n / total * left_gini + right_n / total * right_gini)
    best_idx = int(np.argmax(ginis))
    return thresholds, ginis, float(thresholds[best_idx]), float(ginis[best_idx])


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if any(t not in ("real", "categorical") for t in feature_types):
            raise ValueError("There is unknown feature type")
        self._tree = {}
        self._feature_types = list(feature_types)
        self._max_depth = max_depth
        self._min_samples_split = 2 if min_samples_split is None else min_samples_split
        self._min_samples_leaf = 1 if min_samples_leaf is None else min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        sub_X = np.asarray(sub_X)
        sub_y = np.asarray(sub_y)
        counts = Counter(sub_y.tolist())
        majority_class = counts.most_common(1)[0][0]
        if len(counts) == 1 or (self._max_depth is not None and depth >= self._max_depth) or len(sub_y) < self._min_samples_split:
            node["type"] = "terminal"
            node["class"] = majority_class
            return
        feature_best = None
        threshold_best = None
        gini_best = -np.inf
        split_best = None
        categories_best = None
        for feature, feature_type in enumerate(self._feature_types):
            values = sub_X[:, feature]
            if feature_type == "real":
                _, _, threshold, score = find_best_split(values.astype(float), sub_y)
                if threshold is None:
                    continue
                split = values.astype(float) < threshold
                categories = None
            else:
                categories = np.unique(values)
                if len(categories) < 2:
                    continue
                positive_rates = {}
                for category in categories:
                    mask = values == category
                    positive_rates[category] = np.mean(sub_y[mask] == 1)
                ordered = sorted(categories, key=lambda category: (positive_rates[category], str(category)))
                ranks = np.array([ordered.index(value) for value in values])
                _, _, threshold, score = find_best_split(ranks, sub_y)
                if threshold is None:
                    continue
                split = ranks < threshold
                categories = [ordered[i] for i in range(len(ordered)) if i < threshold]
            if split.sum() < self._min_samples_leaf or (~split).sum() < self._min_samples_leaf:
                continue
            if score > gini_best:
                feature_best = feature
                threshold_best = threshold
                gini_best = score
                split_best = split
                categories_best = categories
        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = majority_class
            return
        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = categories_best
        node["left_child"] = {}
        node["right_child"] = {}
        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split_best], sub_y[~split_best], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]
        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            go_left = float(x[feature]) < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]
        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError("X must be two-dimensional and y must be one-dimensional with equal lengths")
        if X.shape[1] != len(self._feature_types):
            raise ValueError("feature_types length must match the number of columns in X")
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._predict_node(x, self._tree) for x in X])
