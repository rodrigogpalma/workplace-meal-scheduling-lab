# Workplace Meal Scheduling Lab

[Try the interactive demo in English or Portuguese](https://rodrigogpalma.github.io/workplace-meal-scheduling-lab/) · Explore a simplified lunch selection and compare fixed ML results in your browser.

An independent technical product laboratory and portfolio project by **Rodrigo Palma** (Senior Technical Product Manager & AI Product Builder), exploring recommendation, constrained ranking, human-in-the-loop feedback, ML experimentation, and governance for workplace meal scheduling.

![Meal Scheduling Optimizer Lab — Synthetic Fixture Demo](docs/assets/app_preview.png)

---

## The Business Problem

Corporate meal programs must decide which restaurants appear on a company's weekly schedule **before** employees select individual meals.

This upstream scheduling decision balances competing needs:
- employee cuisine preferences and dietary coverage;
- per-meal subsidy and maximum budget caps;
- delivery radius and minimum restaurant quality thresholds;
- weekly cuisine variety without excessive repetition;
- operational workload for workplace administrators.

Rather than jumping to an opaque ML ranker, this lab implements an explainable, two-stage recommendation loop that enforces hard operational rules first, keeps human judgment in control through Admin overrides, and tests whether simple ML models add measurable value over a deterministic baseline.

```text
Company Meal Plan (Location, Subsidy, Budget, Rules)
  → Candidate Retrieval (20 Synthetic Fixtures | Optional Google Places Adapter)
  → Stage 1: Hard Constraints Filter (Venue Status, Delivery, Distance, Budget, Rating)
  → Stage 2: Normalized Linear Baseline Ranker (Bounded [0, 1] Features)
  → Multi-Day Weekly Rotation (1 Recommendation + Up to 3 Alternatives per Day)
  → Human-in-the-Loop Admin Overrides (Accept / Replace / Reject + Reason Code)
  → Idempotent SQLite Persistence & Synthetic Employee Feedback Signals
  → Operational Metrics & Reproducible ML Acceptance Experiment
```

---

## Recommendation, Ranking & Scheduling Strategy

1. **Two-Stage Separation (Constraints Before Scoring)**: Ineligible candidates are excluded before ranking. High ratings or preferred cuisines never compensate for exceeding the maximum delivery radius, failing minimum review confidence, or violating budget rules.
2. **Normalized Linear Baseline Ranker**: Eight positive features are bounded to `[0.0, 1.0]`: `distance_fit`, `rating_quality`, `rating_confidence`, `price_fit`, `cuisine_preference_fit`, `dietary_coverage`, `historical_acceptance`, and `diversity_bonus`. Positive weights are normalized to sum to `1.0` (raising `ValueError` if total positive weight is non-positive), preventing score saturation from arbitrary slider settings. `repetition_penalty` is subtracted explicitly afterward. Ties break deterministically by `rating`, `user_ratings_count`, and ascending `place_id`.
3. **Multi-Day Weekly Rotation**: The scheduler generates a calendar-aligned rotation matching configured delivery weekdays (e.g., Monday–Friday), returning **1 recommendation and up to 3 viable alternatives per day**. It enforces non-consecutive cuisine diversity and within-run place avoidance. When fewer than four unused eligible candidates remain during a run, previously used candidates may re-enter the pool while retaining their repetition penalty. If zero candidates pass hard constraints, it raises `NoFeasibleCandidatesError` with an actionable breakdown instead of failing silently.
4. **Evidence-Based Explanations**: Explanations are assembled deterministically from the candidate's feature vector and provenance tags (`synthetic reviews` vs. `public reviews`)—no LLM generates unsupported justifications.

---

## Operational Constraints & Product Decisions

Key trade-offs are documented in [docs/PRODUCT_BRIEF.md](docs/PRODUCT_BRIEF.md) and [docs/DECISIONS.md](docs/DECISIONS.md):

- **Hard constraints vs. soft preferences**: Operational viability (status, radius, observed price ceiling, minimum rating, minimum review count) is enforced as binary exclusion; distance proximity, dietary match, cuisine fit, and variety act as weighted soft preferences.
- **Missing public price metadata**: When Google Places omits `price_level` (`None`), the field stays `None` and budget filtering is skipped because price eligibility cannot be verified. Ranking applies an internal neutral heuristic of US$18 for `price_fit`—never presented as an observed price.
- **Truthful delivery semantics**: Google Places API (New) `businessStatus=OPERATIONAL` confirms only that a venue is physically open, not that it handles corporate catering delivery. Live candidates are labeled `delivery_status="unverified"` (`is_open_for_delivery=False`) and pass only under an explicit prototype toggle (`allow_unverified_delivery=True`).
- **Classification adapter boundary**: `TypeSafeClassifierAdapter` is wired into both `GooglePlacesRestaurantProvider` (cuisine normalization) and the Admin override form (optional note-to-reason classification), while operating strictly in deterministic rule-based fallback mode (`is_live=False`).
- **Baseline before ML & zero-secret portability**: The core loop and ML algorithms run in pure Python and NumPy with zero required credentials, avoiding direct dependencies on heavier ML packages (`scikit-learn`, `pandas`, `scipy`).

---

## Human-in-the-Loop Feedback Mechanism

Human overrides are treated as structured product signals rather than errors:

- **Admin decisions**: For each scheduled day, an Admin can **Accept**, **Replace** (choosing from viable alternatives), or **Reject** (canceling the meal) with a reason code (`cuisine mismatch`, `too expensive`, `too far`, `repetitive`, `dietary mismatch`, `operational concern`, `employee request`, `other`, or `auto (classify from note)`) and an optional note (capped at 200 characters).
- **Rejection semantics**: Rejecting a meal cancels it—no employee feedback is generated, and any prior employee signal for that date is deleted.
- **Session-isolated idempotent persistence**: Records are stored in SQLite keyed on `(company_id, date)` with `ON CONFLICT ... DO UPDATE` upserts and automatic schema migration/deduplication for legacy databases. By default, each Streamlit session uses an isolated temporary SQLite file to prevent cross-session state leakage; set `MEAL_SCHEDULER_DB_PATH` to persist to a specific local file.
- **Synthetic employee signals**: Accepted and replaced meals generate deterministic employee signals (`seed=42`)—participation rate, average review score, dietary satisfaction, and repeat-request flag—to exercise outcome measurement.
- **Current scope boundary**: Persisted feedback feeds operational and evaluation metrics only; automated ranker retraining or dynamic weight updates from Admin overrides are **not** implemented in this prototype.

---

## ML Experiment Methodology & Results

To test whether a simple learned model outperforms a deterministic rule, `AcceptanceExperiment` (`src/ml/experiment.py`) generates **500 synthetic historical interactions** (`seed=42`) using a probabilistic Bernoulli draw from a centered latent logit utility model over the exact **8 positive features** scored by `RankingEngine` (including `diversity_bonus`).

- **Stratified split (80/20)**: Total 500 samples (`350` accepted [70.00%], `150` overridden [30.00%]); Train 400 (`280` / `120`); Test 100 (`70` / `30`).
- **Models implemented in pure NumPy**:
  - **Majority-Class Baseline (Always Accept)**: Base-rate floor predicting `1` for every recommendation.
  - **Deterministic Baseline**: Predict acceptance when the exact default normalized `RankingEngine` positive score ≥ `0.65`.
  - **Logistic Regression**: Train-only z-score standardization followed by gradient descent with L2 regularization (`λ=0.05`, `lr=0.10`, `700` iterations).
  - **Decision Tree**: Recursive binary splits (`max_depth=4`, `min_samples_split=10`, Gini impurity).
- **Evaluation metrics**: Exact Mann-Whitney U ROC-AUC with average ranks for ties, plus Specificity (TNR) and raw `TP / FP / TN / FN` confusion counts.

### Verified Test-Set Results (`N=100`, `seed=42`)

| Model | Accuracy | Precision | Recall | Specificity (TNR) | F1 Score | ROC-AUC | TP / FP / TN / FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Majority-Class Baseline (Always Accept)** | 70.00% | 70.00% | **100.00%** | 0.00% | 0.8235 | 0.5000 | 70 / 30 / 0 / 0 |
| **Deterministic Baseline (Cutoff ≥ 0.65)** | 73.00% | **83.08%** | 77.14% | **63.33%** | 0.8000 | 0.7348 | 54 / 11 / 19 / 16 |
| **Logistic Regression (Standardized)** | **79.00%** | 78.16% | 97.14% | 36.67% | **0.8662** | **0.7857** | 68 / 19 / 11 / 2 |
| **Decision Tree (Depth 4)** | 72.00% | 76.25% | 87.14% | 36.67% | 0.8133 | 0.5964 | 61 / 19 / 11 / 9 |

### Scientific Conclusion: ML Evidence Remains Inconclusive

**This experiment does not justify replacing the deterministic baseline with ML in production.**
- Always predicting `Accept` already reaches **70.00% accuracy** and **0.8235 F1** at **0.00% specificity**—showing why accuracy and F1 alone are misleading under a 70% acceptance base rate.
- The **deterministic baseline** achieves the highest **precision (83.08%)** and **specificity (63.33%)**, sending the fewest weak recommendations (`FP=11`) to Admins.
- **Standardized Logistic Regression** achieves the highest ROC-AUC (`0.7857`) and F1 (`0.8662`) because the synthetic labels are drawn from a linear logit model, yet it drops to **36.67% specificity (`FP=19`)** at threshold `0.50`.
- The **Decision Tree** overfits this small sample (`N_train=400`, `N_test=100`), dropping to **0.5964 ROC-AUC**.

Full methodology, guardrail trade-offs, and standardized feature importances are documented in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

---

## Architecture & Project Structure

Domain logic, provider adapters, persistence, ML experimentation, and Streamlit presentation are decoupled cleanly (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)):

```text
workplace-meal-scheduling-lab/
├── .github/workflows/ci.yml          # SHA-pinned CI (gitleaks + pytest, read-only perms)
├── README.md
├── LICENSE                           # MIT License
├── AGENTS.md                         # Engineering, security, and documentation operating rules
├── pyproject.toml                    # Project metadata and pytest configuration
├── requirements.txt                  # Minimal runtime and test dependencies (no unused SDKs)
├── .env.example                      # Empty placeholder variable names only
├── app/
│   ├── __init__.py
│   ├── streamlit_app.py              # 5-tab interactive UI (loads defaults from fixture JSON)
│   └── ui_helpers.py                 # HTML-escaped card and sanitized Markdown table helpers
├── src/
│   ├── domain/                       # Typed dataclass contracts and enums
│   ├── providers/                    # RestaurantProvider ABC, Fixture (+ profile loader), Places API (New)
│   ├── classification/               # CategoryClassifier ABC, Rule-Based fallback, TypeSafe boundary
│   ├── ranking/                      # Bounded feature extraction and normalized linear ranker
│   ├── scheduling/                   # Hard constraint filter and multi-day WeeklyScheduler
│   ├── explanations/                 # Deterministic, provenance-aware explanation builder
│   ├── feedback/                     # SQLite repository (session isolation & migration) and synthetic signals
│   ├── evaluation/                   # Historical feedback vs. current-plan metrics calculator
│   └── ml/                           # Pure NumPy Logistic Regression, Decision Tree, and metrics
├── data/
│   └── fixtures/                     # Synthetic company profile (runtime default) and 20 fictional venues
├── tests/                            # 59 deterministic pytest tests (unit, regression, e2e)
└── docs/
    ├── assets/app_preview.png        # Demo screenshot captured with synthetic fixture data
    ├── PRODUCT_BRIEF.md              # Product framing, scope, and success criteria
    ├── ARCHITECTURE.md               # Module architecture and data flow
    ├── DECISIONS.md                  # Architecture decision log (Decisions 1–17)
    ├── EXPERIMENTS.md                # ML experiment methodology and verified results
    ├── LIMITATIONS.md                # Data, operational, and model limitations
    └── EVIDENCE_AND_ASSUMPTIONS.md   # Public vs. synthetic provenance boundary
```

---

## Running Locally

### Prerequisites
- Python **3.12+**

### Setup, Test & Launch (Zero Credentials Required)

```bash
# 1. Clone the repository and enter the directory
git clone https://github.com/rodrigogpalma/workplace-meal-scheduling-lab.git
cd workplace-meal-scheduling-lab

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 3. Install dependencies (portable invocation)
python -m pip install -r requirements.txt

# 4. Run the automated test suite (59 tests, ~1.2s, zero network calls)
python -m pytest

# 5. Launch the interactive Streamlit demo (fixture mode by default)
python -m streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser. All 20 default restaurant fixtures, Admin override logging, metrics, and ML experiments work offline with **no API keys**.

### Optional Environment Variables

If you later choose to test the Google Places API (New) adapter (`POST places.googleapis.com/v1/places:searchNearby` with `X-Goog-Api-Key` and `X-Goog-FieldMask` headers), copy `.env.example` to `.env` (git-ignored) and set `GOOGLE_PLACES_API_KEY`. The app calls `load_dotenv()` on startup and enforces a hard per-session request cap (`max_requests_per_run=5`), degrading gracefully to synthetic fixtures on missing keys, quota limits, or errors. `TYPESAFE_API_KEY` and `JEV_API_KEY` are recognized placeholders only; live TypeSafe/JEV network calls are not implemented (`is_live=False`). Optionally set `MEAL_SCHEDULER_DB_PATH` to persist Admin feedback to a specific local SQLite file instead of the default session-isolated temporary database.

---

## Limitations & Prototype vs. Commercial Product

This repository is an **independent learning and portfolio prototype**, not a commercial workplace meal platform. Key boundaries are detailed in [docs/LIMITATIONS.md](docs/LIMITATIONS.md) and [docs/EVIDENCE_AND_ASSUMPTIONS.md](docs/EVIDENCE_AND_ASSUMPTIONS.md).

| Dimension | This Lab Prototype | Commercial Workplace Meal Platform |
|---|---|---|
| **Restaurant Data** | 20 fictional fixtures anchored in central Durham, NC (or optional Google Places metadata) | Verified partner catalog with contracted menus, capacity, and SLAs |
| **Delivery Verification** | Synthetic flags in fixture mode; `unverified` in live Google Places mode | Confirmed catering eligibility, loading-dock rules, and delivery windows |
| **Operational Constraints** | Distance, observed price ceiling, rating, review count, venue/delivery status (cutoffs & minimums are informational) | Live cutoffs, headcount scaling, kitchen capacity, tax/billing compliance |
| **Dietary Coverage** | Restaurant-level cuisine/dietary tags | Item-level ingredients and severe-allergen verification |
| **Repetition Control** | Within-run avoidance, non-consecutive cuisines, penalty-based reuse when `<4` eligible candidates remain | Persistent cross-week / 14-day rolling calendar history |
| **Feedback Loop** | SQLite persistence for metrics & evaluation; no automated ranker retraining | Online telemetry, delayed satisfaction modeling, controlled A/B experiments |
| **ML Scope** | Offline benchmark on 500 synthetic samples (`seed=42`) demonstrating inconclusive ML gains | Production training pipelines, drift monitoring, feature stores, governance |

---

## Product Ownership & AI-Orchestrated Engineering

- **Rodrigo Palma** owned the **product and governance layer**: problem framing, domain modeling, product decisions, solution architecture, hard-constraint vs. soft-preference design, provenance and evidence boundaries, acceptance criteria, and final validation/release decisions.
- **AI coding and review agents** were orchestrated for implementation, test authoring, refactoring, and structured technical reviews under explicit operating rules in [AGENTS.md](AGENTS.md).
- This project does **not** claim full manual authorship of all source code, nor does it represent professional experience operating production ML infrastructure or proprietary commercial scheduling systems.

---

## License

This project is licensed under the [MIT License](LICENSE).
