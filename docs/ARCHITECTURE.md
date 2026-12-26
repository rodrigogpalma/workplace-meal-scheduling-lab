# System Architecture

## Overview

The Meal Scheduling Optimizer Lab solves the upstream scheduling problem for workplace meal programs: which restaurants should appear in a company's weekly rotation under operational, economic, and preference constraints.

```
                    ┌───────────────────────────┐
                    │    Company Meal Plan      │
                    │ (Location, Budget, Rules) │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │    Candidate Retrieval    │
                    │  (Fixture / Google Places)│
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │  Hard Constraints Filter  │
                    │(Distance, Rating, Budget) │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │   Transparent Ranker      │
                    │ (Configurable Linear Sum) │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │ Multi-Day Weekly Rotation │
                    │(1 Rec + 3 Alts, Diversity)│
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │  Admin Overrides (HITL)   │
                    │ (Accept / Replace / Reject│
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │   Feedback Persistence    │
                    │ (SQLite & Synthetic Signals│
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │ Metrics & ML Experiments  │
                    │ (Adoption, Review, Models)│
                    └───────────────────────────┘
```

## Core Modules

### 1. Domain (`src/domain/`)
Encapsulates all typed data contracts:
- `CompanyProfile`: Workplace location, headcount, subsidy, budget, schedule days, dietary targets, and tolerance limits.
- `RestaurantCandidate`: Place attributes (ratings, reviews, coordinates, price level) with explicit distinction between public and synthetic fields.
- `ConstraintResult`: Binary eligibility and specific rejection reasons.
- `ScoredCandidate`: Normalized feature scores and transparent composite score.
- `WeeklySchedule`: Multi-day schedule containing daily recommendations, alternatives, and diversity metrics.
- `AdminFeedbackRecord` & `EmployeeFeedbackSignal`: Interaction contracts persisted to SQLite.

### 2. Candidate Providers (`src/providers/`)
Implements an adapter pattern behind `RestaurantProvider`:
- `load_default_company_profile()`: Loads `data/fixtures/company_profile.json` as the single runtime source of default `CompanyProfile` values in Streamlit.
- `FixtureRestaurantProvider`: Loads 20 synthetic restaurant candidates anchored in central Durham, NC from local JSON fixtures. Calculates haversine distance. Requires zero external credentials.
- `GooglePlacesRestaurantProvider`: Sends `POST` requests to Google Places API (New) (`https://places.googleapis.com/v1/places:searchNearby`) with `X-Goog-Api-Key` and `X-Goog-FieldMask` headers and a hard per-session limit (`max_requests_per_run=5`). Delegates cuisine normalization to `CategoryClassifier`, attaches defense-in-depth `httpx`/`httpcore` key-redaction logging filters, preserves `None` for omitted or `PRICE_LEVEL_UNSPECIFIED` metadata, maps `businessStatus == "OPERATIONAL"` to venue operational status with `delivery_status="unverified"`, and falls back to fixtures if credentials are missing or requests fail.

### 3. Classification (`src/classification/`)
Implements `CategoryClassifier`:
- `RuleBasedFallbackClassifier`: Deterministic keyword normalizer for cuisines, dietary requirements, and Admin override reasons.
- `TypeSafeClassifierAdapter`: Architectural adapter boundary wired into both `GooglePlacesRestaurantProvider` (cuisine normalization) and the Admin override form (`auto (classify from note)` / `other` with note). Currently delegates strictly to the local deterministic rule-based fallback (`is_live=False`); live external network calls are not implemented.

### 4. Ranking and Hard Constraints (`src/scheduling/`, `src/ranking/`, `src/explanations/`)
- `ConstraintFilter`: Enforces non-negotiable operational boundaries (venue operational status, delivery availability under an explicit prototype assumption toggle `allow_unverified_delivery=True`, max distance, budget limits, minimum rating, and review counts). Excluded candidates are never scored. When public price information is missing (`price_level=None`), the candidate preserves `None` and budget constraints are not applied because price information is unavailable; budget eligibility is not considered verified.
- `RankingEngine`: Computes bounded [0.0, 1.0] features:
  - `distance_fit`, `rating_quality`, `rating_confidence`, `price_fit` (when public price is missing, uses an internal neutral prototype estimate of US$18, which is an internal ranking heuristic only, not an observed price from Google Places, and does not overwrite the missing field), `cuisine_preference_fit`, `dietary_coverage`, `historical_acceptance`, `diversity_bonus`, `repetition_penalty`.
  Normalizes positive weights to sum to 1.0 (validating that total positive weight > 0). Resolves ties deterministically using `place_id`.
- `WeeklyScheduler`: Generates a 5-day rotation. Enforces non-consecutive cuisine diversity across the week and supplies up to three viable alternatives per date. During a scheduling run, previously used candidates may re-enter the candidate pool when fewer than four unused eligible candidates remain. Reintroduced candidates retain the repetition penalty. Raises `NoFeasibleCandidatesError` if the feasible pool is empty. Note: This candidate reuse is within-run behavior; a persistent cross-run rolling 14-day repetition window is not yet implemented.
- `ExplanationBuilder`: Constructs structured, evidence-based explanations directly from feature inputs without generative hallucination.

### 5. Feedback and Persistence (`src/feedback/`, `src/evaluation/`)
- `FeedbackRepository`: SQLite database storing Admin decisions, replacement choices, reason codes, and synthetic employee reviews. Enforces uniqueness on `(company_id, date)` with automatic schema migration and deduplication for legacy databases. Streamlit sessions default to isolated temporary SQLite databases (`create_isolated_session_db_path()`) to prevent cross-session leakage; set `MEAL_SCHEDULER_DB_PATH` for explicit local persistence across restarts.
- `SyntheticFeedbackGenerator`: Deterministic employee signals with a fixed seed (`seed=42`). Rejections cancel orders and log no employee feedback.
- `MetricsCalculator`: Differentiates Product Metrics (acceptance rate, override rate, employee satisfaction) from Current Plan Metrics (pre-filtered ineligible candidates, repetition rate). Removed the constant zero violation invariant.

### 6. Machine Learning Experimentation (`src/ml/`)
- `AcceptanceExperiment`: Compares a majority-class floor (`Always Accept`) and the deterministic normalized baseline threshold (`>= 0.65`) against train-only z-score standardized Logistic Regression (`l2_reg=0.05`) and a Decision Tree (`max_depth=4`) over the exact 8 positive features scored by `RankingEngine`. Evaluates Accuracy, Precision, Recall, Specificity (TNR), F1, ROC-AUC, and `TP / FP / TN / FN` confusion counts. Current evidence remains inconclusive for replacing the deterministic ranker without real interaction data.

### 7. Continuous Integration (`.github/workflows/ci.yml`)
- Runs on `push` to `main` and all `pull_request` events with `permissions: contents: read` and SHA-pinned GitHub Actions (`actions/checkout`, `actions/setup-python`). Executes `gitleaks detect --redact` and the deterministic zero-credential `pytest` suite.
