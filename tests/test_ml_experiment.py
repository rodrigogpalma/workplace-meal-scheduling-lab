import numpy as np
import pytest
from src.ml.experiment import (
    AcceptanceExperiment,
    ExperimentResult,
    SimpleLogisticRegression,
    calculate_metrics,
)


def test_calculate_metrics_deterministic_roc_auc_and_metrics():
    # Case 1: Perfect separation
    y_true_perf = np.array([0, 0, 1, 1])
    y_pred_perf = np.array([0, 0, 1, 1])
    y_prob_perf = np.array([0.1, 0.2, 0.8, 0.9])
    m_perf = calculate_metrics(y_true_perf, y_pred_perf, y_prob_perf)
    assert m_perf["accuracy"] == 1.0
    assert m_perf["precision"] == 1.0
    assert m_perf["recall"] == 1.0
    assert m_perf["f1"] == 1.0
    assert m_perf["roc_auc"] == 1.0

    # Case 2: Complete inversion
    y_true_inv = np.array([0, 0, 1, 1])
    y_pred_inv = np.array([1, 1, 0, 0])
    y_prob_inv = np.array([0.9, 0.8, 0.2, 0.1])
    m_inv = calculate_metrics(y_true_inv, y_pred_inv, y_prob_inv)
    assert m_inv["accuracy"] == 0.0
    assert m_inv["precision"] == 0.0
    assert m_inv["recall"] == 0.0
    assert m_inv["f1"] == 0.0
    assert m_inv["roc_auc"] == 0.0

    # Case 3: Tied probabilities (should average tied ranks)
    y_true_ties = np.array([0, 0, 1, 1])
    y_pred_ties = np.array([0, 1, 1, 1])
    y_prob_ties = np.array([0.5, 0.5, 0.5, 0.5])
    m_ties = calculate_metrics(y_true_ties, y_pred_ties, y_prob_ties)
    assert m_ties["roc_auc"] == 0.5

    # Case 4: Known ranking with partial overlap
    # y_true: [0, 1, 0, 1]
    # y_prob: [0.1, 0.4, 0.35, 0.8]
    # sorted probs: 0.1 (neg, rank 1), 0.35 (neg, rank 2), 0.4 (pos, rank 3), 0.8 (pos, rank 4)
    # sum_ranks_pos = 3 + 4 = 7
    # U = 7 - 2*3/2 = 4
    # AUC = 4 / (2*2) = 1.0
    y_true_part = np.array([0, 1, 0, 1])
    y_prob_part = np.array([0.1, 0.4, 0.35, 0.8])
    y_pred_part = (y_prob_part >= 0.5).astype(int)
    m_part = calculate_metrics(y_true_part, y_pred_part, y_prob_part)
    assert m_part["roc_auc"] == 1.0


def test_synthetic_dataset_has_both_classes_and_realistic_distribution():
    experiment = AcceptanceExperiment(seed=42, n_samples=500)
    data = experiment.generate_synthetic_dataset()
    y = data["accepted"]

    unique_classes, counts = np.unique(y, return_counts=True)
    # Must have both class 0 (override/reject) and class 1 (accept)
    assert len(unique_classes) == 2, f"Target is single-class! Found classes: {unique_classes}"
    class_counts = dict(zip(unique_classes, counts))

    # Expect between 20% and 45% overrides (class 0) for workplace meal recommendations
    pos_rate = class_counts[1] / len(y)
    assert 0.55 <= pos_rate <= 0.85, f"Positive rate {pos_rate:.2f} is outside realistic boundaries"
    assert class_counts[0] >= 50
    assert class_counts[1] >= 50


def test_ml_acceptance_experiment_is_stratified_and_exposes_distributions():
    experiment = AcceptanceExperiment(seed=42, n_samples=300)
    result = experiment.run_experiment()

    assert isinstance(result, ExperimentResult)
    # Check dataset split sizes
    assert result.train_size > 0
    assert result.test_size > 0
    assert (result.train_size + result.test_size) == 300

    # Ensure class distributions are exposed and non-trivial
    assert hasattr(result, "class_distributions")
    for split_name in ["total", "train", "test"]:
        assert split_name in result.class_distributions
        dist = result.class_distributions[split_name]
        assert 0 in dist and 1 in dist
        assert dist[0] > 0, f"Split {split_name} has 0 negative samples!"
        assert dist[1] > 0, f"Split {split_name} has 0 positive samples!"

    # Verify metrics are non-trivial (ROC-AUC not just default 0.5 fallback)
    for model_name, metrics in result.metrics.items():
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0
        assert 0.0 <= metrics["roc_auc"] <= 1.0
        # ROC-AUC should be a real evaluated number > 0.5 for learned models
        if "Baseline" not in model_name:
            assert metrics["roc_auc"] > 0.50

    # Ensure baseline comparison is recorded
    assert "Baseline (Deterministic Threshold)" in result.metrics
    assert "Logistic Regression" in result.metrics
    assert "Decision Tree" in result.metrics

    # Check feature importances exist
    assert len(result.feature_importances) > 0
    assert "cuisine_preference_fit" in result.feature_importances

    # Ensure limitations are explicitly articulated
    assert len(result.limitations) >= 3


def test_ml_experiment_deterministic_across_identical_seeds():
    exp1 = AcceptanceExperiment(seed=42, n_samples=200)
    res1 = exp1.run_experiment()

    exp2 = AcceptanceExperiment(seed=42, n_samples=200)
    res2 = exp2.run_experiment()

    assert res1.metrics["Logistic Regression"]["roc_auc"] == res2.metrics["Logistic Regression"]["roc_auc"]
    assert res1.metrics["Decision Tree"]["accuracy"] == res2.metrics["Decision Tree"]["accuracy"]
    assert res1.class_distributions == res2.class_distributions


def test_calculate_metrics_exposes_specificity_and_confusion_counts():
    y_true = np.array([0, 0, 1, 1])
    y_pred_all_pos = np.array([1, 1, 1, 1])
    y_prob = np.array([0.7, 0.7, 0.7, 0.7])
    metrics = calculate_metrics(y_true, y_pred_all_pos, y_prob)

    assert metrics["tp"] == 2
    assert metrics["fp"] == 2
    assert metrics["tn"] == 0
    assert metrics["fn"] == 0
    assert metrics["specificity"] == 0.0

    y_pred_partial = np.array([0, 1, 1, 0])
    m_partial = calculate_metrics(y_true, y_pred_partial, np.array([0.1, 0.8, 0.9, 0.2]))
    assert m_partial["tp"] == 1
    assert m_partial["fp"] == 1
    assert m_partial["tn"] == 1
    assert m_partial["fn"] == 1
    assert m_partial["specificity"] == 0.5


def test_experiment_aligns_features_with_ranking_engine_and_includes_majority_baseline():
    expected_features = [
        "distance_fit",
        "rating_quality",
        "rating_confidence",
        "price_fit",
        "cuisine_preference_fit",
        "dietary_coverage",
        "historical_acceptance",
        "diversity_bonus",
    ]
    assert AcceptanceExperiment.FEATURE_NAMES == expected_features
    assert "historical_review_score" not in AcceptanceExperiment.FEATURE_NAMES

    res = AcceptanceExperiment(seed=42, n_samples=500).run_experiment()
    assert "Majority-Class Baseline (Always Accept)" in res.metrics
    maj = res.metrics["Majority-Class Baseline (Always Accept)"]
    assert maj["roc_auc"] == 0.5
    assert maj["specificity"] == 0.0


def test_logistic_regression_standardizes_using_training_statistics_only():
    rng = np.random.default_rng(7)
    X_train = rng.normal(loc=10.0, scale=2.0, size=(80, 3))
    y_train = (X_train[:, 0] > 10.0).astype(int)
    X_test_shifted = rng.normal(loc=100.0, scale=50.0, size=(20, 3))

    expected_mean = X_train.mean(axis=0)
    expected_scale = X_train.std(axis=0)

    lr = SimpleLogisticRegression(standardize=True, random_state=7)
    lr.fit(X_train, y_train)
    assert np.allclose(lr.mean_, expected_mean)
    assert np.allclose(lr.scale_, expected_scale)

    _ = lr.predict_proba(X_test_shifted)
    assert np.allclose(lr.mean_, expected_mean)
    assert np.allclose(lr.scale_, expected_scale)
