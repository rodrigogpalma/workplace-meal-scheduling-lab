# Machine Learning Experiments

## Experiment 1: Admin Acceptance Prediction

### Purpose
Evaluate whether a simple learned classifier predicts Admin recommendation acceptance from candidate features more effectively than a deterministic scoring threshold, while comparing both against a majority-class floor.

### Hypothesis
A trained linear classifier or decision tree may adapt to feature trade-offs better than a static linear cutoff, shifting precision, specificity, and recall.

### Methodology
- **Target Variable**: Binary Admin decision (`accepted = 1`, `override = 0`).
- **Dataset**: 500 synthetic historical recommendation interactions generated under a fixed random seed (`seed = 42`).
- **Outcome Generation**: Centered latent logit utility over the exact 8 positive features used by `RankingEngine`, with Gaussian noise (`σ = 0.45`) and probabilistic Bernoulli draws ($P(\text{accepted}=1) = \sigma(\text{logit})$).
- **Stratified Data Split**:
  - **Total**: 500 samples (350 Accepted [70.00%], 150 Overridden [30.00%])
  - **Training Set (80%)**: 400 samples (280 Accepted [70.00%], 120 Overridden [30.00%])
  - **Test Set (20%)**: 100 samples (70 Accepted [70.00%], 30 Overridden [30.00%])
- **Features Evaluated** (aligned 1:1 with `RankingWeights` positive factors):
  1. `distance_fit`
  2. `rating_quality`
  3. `rating_confidence`
  4. `price_fit`
  5. `cuisine_preference_fit`
  6. `dietary_coverage`
  7. `historical_acceptance`
  8. `diversity_bonus`
- **Models**:
  - **Majority-Class Baseline (Always Accept)**: Constant positive predictor (`1`) establishing the base-rate floor.
  - **Deterministic Baseline**: Predict acceptance if the exact default normalized `RankingEngine` positive score $\ge 0.65$.
  - **Logistic Regression**: Pure NumPy gradient descent with train-only z-score standardization and L2 regularization ($\lambda = 0.05$, learning rate = $0.10$, 700 iterations).
  - **Decision Tree**: Pure NumPy recursive binary tree (max depth = 4, minimum split size = 10, Gini criterion).
- **Evaluation Metric Standards**:
  - Exact Mann-Whitney U calculation with tied-rank averaging for ROC-AUC.
  - Specificity (TNR) and raw `TP / FP / TN / FN` confusion counts to expose false positives under class imbalance.
  - Strict assertion against single-class evaluation.

### Verified Results (Test Set, N=100, Seed=42)

| Model | Accuracy | Precision | Recall | Specificity (TNR) | F1 Score | ROC-AUC | TP / FP / TN / FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Majority-Class Baseline (Always Accept)** | 70.00% | 70.00% | **100.00%** | 0.00% | 0.8235 | 0.5000 | 70 / 30 / 0 / 0 |
| **Deterministic Baseline (Cutoff ≥ 0.65)** | 73.00% | **83.08%** | 77.14% | **63.33%** | 0.8000 | 0.7348 | 54 / 11 / 19 / 16 |
| **Logistic Regression (Standardized)** | **79.00%** | 78.16% | 97.14% | 36.67% | **0.8662** | **0.7857** | 68 / 19 / 11 / 2 |
| **Decision Tree (Depth 4)** | 72.00% | 76.25% | 87.14% | 36.67% | 0.8133 | 0.5964 | 61 / 19 / 11 / 9 |

### Feature Importance (Standardized Logistic Regression Normalized |Coefficients|)

1. `cuisine_preference_fit`: 35.36%
2. `distance_fit`: 19.84%
3. `rating_quality`: 14.35%
4. `rating_confidence`: 11.00%
5. `diversity_bonus`: 9.26%
6. `dietary_coverage`: 6.08%
7. `historical_acceptance`: 3.92%
8. `price_fit`: 0.19%

### Scientific Conclusion: ML Evidence Remains Inconclusive

1. **Base-Rate Floor Matters**: Predicting `Accept` for every recommendation yields 70.00% accuracy and 0.8235 F1 at 0.00% specificity. Evaluating accuracy or F1 without specificity hides weak suggestions reaching Admins.
2. **Data-Generation Alignment vs. Operational Guardrails**: Standardized Logistic Regression reaches higher ROC-AUC (0.7857) and F1 (0.8662) because synthetic labels come from a linear logit model. Even so, at threshold `0.50` it drops to 36.67% specificity (`FP=19`), whereas the deterministic baseline keeps higher precision (83.08%) and specificity (63.33%, `FP=11`).
3. **Small-Sample Variance**: The Decision Tree drops to 0.5964 ROC-AUC on `N=100`, and linear coefficients fluctuate across seeds and sample sizes (`N_train=400`). Notice `price_fit` receives only 0.19% weight despite a 0.9 coefficient in the generator.
4. **Evidence Boundary**: This benchmark demonstrates disciplined offline evaluation, train-only preprocessing, and metric trade-offs on synthetic data—not proof that ML should replace an explainable linear ranker without real interaction logs.
