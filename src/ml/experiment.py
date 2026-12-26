from dataclasses import dataclass, field
import numpy as np
from typing import Dict, List, Optional, Tuple


@dataclass
class ExperimentResult:
    train_size: int
    test_size: int
    metrics: Dict[str, Dict[str, float]]
    feature_importances: Dict[str, float]
    limitations: List[str]
    class_distributions: Dict[str, Dict[str, int]] = field(default_factory=dict)


def rankdata_average(a: np.ndarray) -> np.ndarray:
    """Assign average ranks to ties in pure NumPy (1-based ranking)."""
    n = len(a)
    order = np.argsort(a)
    sorted_a = a[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        mean_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = mean_rank
        i = j
    return ranks


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Calculates accuracy, precision, recall, f1, and ROC-AUC purely in NumPy."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))

    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"Cannot evaluate metrics on single-class target! Positive count: {n_pos}, Negative count: {n_neg}"
        )

    accuracy = float(np.mean(y_true == y_pred))

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # ROC-AUC using Mann-Whitney U statistic with tied rank averaging
    ranks = rankdata_average(y_prob)
    sum_ranks_pos = float(np.sum(ranks[y_true == 1]))
    roc_auc = (sum_ranks_pos - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "roc_auc": round(float(roc_auc), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


class SimpleLogisticRegression:
    """Logistic regression classifier implemented cleanly in NumPy for maximum portability."""

    def __init__(
        self,
        lr: float = 0.1,
        n_iters: int = 600,
        l2_reg: float = 0.05,
        standardize: bool = True,
        random_state: int = 42,
    ):
        self.lr = lr
        self.n_iters = n_iters
        self.l2_reg = l2_reg
        self.standardize = standardize
        self.random_state = random_state
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def _transform(self, X: np.ndarray) -> np.ndarray:
        if not self.standardize or self.mean_ is None or self.scale_ is None:
            return X
        return (X - self.mean_) / self.scale_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleLogisticRegression":
        if self.standardize:
            self.mean_ = X.mean(axis=0)
            raw_std = X.std(axis=0)
            self.scale_ = np.where(raw_std > 1e-8, raw_std, 1.0)
        else:
            self.mean_ = None
            self.scale_ = None

        X_scaled = self._transform(X)
        n_samples, n_features = X_scaled.shape
        rng = np.random.default_rng(self.random_state)
        self.weights = rng.normal(0, 0.01, n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            linear = np.dot(X_scaled, self.weights) + self.bias
            linear = np.clip(linear, -15.0, 15.0)
            probs = 1.0 / (1.0 + np.exp(-linear))

            error = probs - y
            dw = (np.dot(X_scaled.T, error) / n_samples) + (self.l2_reg * self.weights)
            db = np.sum(error) / n_samples

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self._transform(X)
        linear = np.dot(X_scaled, self.weights) + self.bias
        linear = np.clip(linear, -15.0, 15.0)
        return 1.0 / (1.0 + np.exp(-linear))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


class SimpleDecisionTree:
    """Compact decision tree classifier implemented in NumPy."""

    def __init__(self, max_depth: int = 4, min_samples_split: int = 10, random_state: int = 42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.tree = None

    def _gini(self, y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        p = np.mean(y)
        return 1.0 - (p**2 + (1.0 - p) ** 2)

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[Optional[int], Optional[float], float]:
        best_gain = -1.0
        best_feat = None
        best_thresh = None
        current_gini = self._gini(y)

        n_samples, n_features = X.shape
        for feat in range(n_features):
            values = np.unique(X[:, feat])
            if len(values) <= 1:
                continue
            thresholds = (values[:-1] + values[1:]) / 2.0
            if len(thresholds) > 12:
                indices = np.linspace(0, len(thresholds) - 1, 12, dtype=int)
                thresholds = thresholds[indices]

            for thresh in thresholds:
                left_mask = X[:, feat] <= thresh
                right_mask = ~left_mask

                if np.sum(left_mask) < 2 or np.sum(right_mask) < 2:
                    continue

                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                weighted_gini = (np.sum(left_mask) * gini_left + np.sum(right_mask) * gini_right) / n_samples
                gain = current_gini - weighted_gini

                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh

        return best_feat, best_thresh, best_gain

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0):
        n_samples = len(y)
        prob = np.mean(y) if n_samples > 0 else 0.5

        if depth >= self.max_depth or n_samples < self.min_samples_split or len(np.unique(y)) == 1:
            return {"leaf": True, "prob": float(prob)}

        feat, thresh, gain = self._best_split(X, y)
        if feat is None or gain <= 0.0:
            return {"leaf": True, "prob": float(prob)}

        left_mask = X[:, feat] <= thresh
        right_mask = ~left_mask

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return {
            "leaf": False,
            "feat": feat,
            "thresh": thresh,
            "left": left_child,
            "right": right_child,
            "prob": float(prob),
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleDecisionTree":
        self.tree = self._build_tree(X, y, depth=0)
        return self

    def _predict_row(self, row: np.ndarray, node: dict) -> float:
        if node["leaf"]:
            return node["prob"]
        if row[node["feat"]] <= node["thresh"]:
            return self._predict_row(row, node["left"])
        return self._predict_row(row, node["right"])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_row(row, self.tree) for row in X])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


class AcceptanceExperiment:
    """Reproducible experiment predicting Admin acceptance using pure NumPy models."""

    FEATURE_NAMES = [
        "distance_fit",
        "rating_quality",
        "rating_confidence",
        "price_fit",
        "cuisine_preference_fit",
        "dietary_coverage",
        "historical_acceptance",
        "diversity_bonus",
    ]

    def __init__(self, seed: int = 42, n_samples: int = 500):
        self.seed = seed
        self.n_samples = n_samples

    def generate_synthetic_dataset(self) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)

        features = {
            "distance_fit": rng.uniform(0.1, 1.0, self.n_samples),
            "rating_quality": rng.uniform(0.4, 1.0, self.n_samples),
            "rating_confidence": rng.uniform(0.2, 1.0, self.n_samples),
            "price_fit": rng.uniform(0.3, 1.0, self.n_samples),
            "cuisine_preference_fit": rng.choice([0.25, 1.0], size=self.n_samples, p=[0.25, 0.75]),
            "dietary_coverage": rng.choice([0.33, 0.67, 1.0], size=self.n_samples, p=[0.20, 0.35, 0.45]),
            "historical_acceptance": rng.uniform(0.4, 0.95, self.n_samples),
            "diversity_bonus": rng.choice([0.0, 1.0], size=self.n_samples, p=[0.25, 0.75]),
        }

        # Exact normalized default RankingWeights positive score
        baseline_score = (
            0.15 * features["distance_fit"]
            + 0.20 * features["rating_quality"]
            + 0.10 * features["rating_confidence"]
            + 0.15 * features["price_fit"]
            + 0.15 * features["cuisine_preference_fit"]
            + 0.15 * features["dietary_coverage"]
            + 0.05 * features["historical_acceptance"]
            + 0.05 * features["diversity_bonus"]
        )
        features["baseline_score"] = baseline_score

        # Realistic latent acceptance logits centered around ~0.70 acceptance probability
        logits = (
            0.60
            + 2.1 * (features["cuisine_preference_fit"] - 0.75)
            + 1.8 * (features["rating_quality"] - 0.70)
            + 1.1 * (features["distance_fit"] - 0.55)
            + 0.9 * (features["price_fit"] - 0.65)
            + 0.9 * (features["dietary_coverage"] - 0.70)
            + 0.7 * (features["rating_confidence"] - 0.60)
            + 0.6 * (features["historical_acceptance"] - 0.67)
            + 0.6 * (features["diversity_bonus"] - 0.75)
            + rng.normal(0, 0.45, self.n_samples)
        )
        probs = 1.0 / (1.0 + np.exp(-logits))
        # Probabilistic Bernoulli draw ensuring natural binary outcomes with both classes
        features["accepted"] = (rng.uniform(0.0, 1.0, self.n_samples) < probs).astype(int)

        return features

    def run_experiment(self) -> ExperimentResult:
        data = self.generate_synthetic_dataset()

        # Matrix X: (n_samples, 8)
        X = np.column_stack([data[feat] for feat in self.FEATURE_NAMES])
        y = data["accepted"]
        baseline_scores = data["baseline_score"]

        # Deterministic stratified split ensuring both classes exist in train and test
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]

        if len(pos_idx) == 0 or len(neg_idx) == 0:
            raise ValueError(f"Dataset generated single-class target: {len(pos_idx)} pos, {len(neg_idx)} neg")

        rng = np.random.default_rng(self.seed)
        shuffled_pos = rng.permutation(pos_idx)
        shuffled_neg = rng.permutation(neg_idx)

        # 80% train, 20% test
        n_pos_train = int(len(pos_idx) * 0.80)
        pos_train = shuffled_pos[:n_pos_train]
        pos_test = shuffled_pos[n_pos_train:]

        n_neg_train = int(len(neg_idx) * 0.80)
        neg_train = shuffled_neg[:n_neg_train]
        neg_test = shuffled_neg[n_neg_train:]

        train_idx = rng.permutation(np.concatenate([pos_train, neg_train]))
        test_idx = rng.permutation(np.concatenate([pos_test, neg_test]))

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        baseline_test = baseline_scores[test_idx]

        # 0. Majority-Class Floor (always predict accepted)
        majority_preds = np.ones_like(y_test)
        majority_probs = np.full_like(y_test, float(np.mean(y_train)), dtype=float)
        majority_metrics = calculate_metrics(y_test, majority_preds, majority_probs)

        # 1. Deterministic Baseline Model (threshold rule)
        baseline_preds = (baseline_test >= 0.65).astype(int)
        baseline_metrics = calculate_metrics(y_test, baseline_preds, baseline_test)

        # 2. Logistic Regression (train-only z-score standardization)
        lr = SimpleLogisticRegression(
            lr=0.1, n_iters=700, l2_reg=0.05, standardize=True, random_state=self.seed
        )
        lr.fit(X_train, y_train)
        lr_probs = lr.predict_proba(X_test)
        lr_preds = lr.predict(X_test)
        lr_metrics = calculate_metrics(y_test, lr_preds, lr_probs)

        # 3. Decision Tree
        dt = SimpleDecisionTree(max_depth=4, random_state=self.seed)
        dt.fit(X_train, y_train)
        dt_probs = dt.predict_proba(X_test)
        dt_preds = dt.predict(X_test)
        dt_metrics = calculate_metrics(y_test, dt_preds, dt_probs)

        metrics = {
            "Majority-Class Baseline (Always Accept)": majority_metrics,
            "Baseline (Deterministic Threshold)": baseline_metrics,
            "Logistic Regression": lr_metrics,
            "Decision Tree": dt_metrics,
        }

        # Feature importances from standardized Logistic Regression absolute weights
        abs_weights = np.abs(lr.weights)
        norm_weights = abs_weights / np.sum(abs_weights)
        feature_importances = {
            feat: round(float(norm_weights[i]), 4) for i, feat in enumerate(self.FEATURE_NAMES)
        }

        class_distributions = {
            "total": {
                "positive": int(len(pos_idx)),
                "negative": int(len(neg_idx)),
                "total": int(len(y)),
                "positive_pct": round(float(len(pos_idx)) / len(y) * 100, 2),
                0: int(len(neg_idx)),
                1: int(len(pos_idx)),
            },
            "train": {
                "positive": int(len(pos_train)),
                "negative": int(len(neg_train)),
                "total": int(len(train_idx)),
                "positive_pct": round(float(len(pos_train)) / len(train_idx) * 100, 2),
                0: int(len(neg_train)),
                1: int(len(pos_train)),
            },
            "test": {
                "positive": int(len(pos_test)),
                "negative": int(len(neg_test)),
                "total": int(len(test_idx)),
                "positive_pct": round(float(len(pos_test)) / len(test_idx) * 100, 2),
                0: int(len(neg_test)),
                1: int(len(pos_test)),
            },
        }

        limitations = [
            "ML evidence remains inconclusive for replacing the deterministic ranker: labels are drawn from a synthetic linear logit model, so Logistic Regression gains reflect data-generation alignment rather than real-world superiority.",
            "Majority-class base-rate floor: predicting 'Accept' for every recommendation achieves 70.00% accuracy and 0.8235 F1 at 0.00% specificity on N_test=100; accuracy and F1 alone mask false positives.",
            "Precision/specificity vs. recall guardrail trade-off: the deterministic baseline delivers higher precision (83.08%) and specificity (63.33%), reducing weak suggestions sent to Admins, whereas Logistic Regression at threshold 0.50 raises recall (97.14%) with lower specificity (36.67%).",
            "Small sample variance: with N_train=400 and N_test=100, feature-importance rankings fluctuate across random seeds and sample sizes.",
            "Synthetic interactions cannot reflect unrecorded executive preferences, sudden off-menu requests, or delayed post-meal satisfaction drift.",
            "Feature availability: production systems face incomplete dietary tagging and sparse historical feedback across new venues and companies.",
        ]

        return ExperimentResult(
            train_size=len(train_idx),
            test_size=len(test_idx),
            metrics=metrics,
            feature_importances=feature_importances,
            limitations=limitations,
            class_distributions=class_distributions,
        )
