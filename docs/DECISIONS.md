# Architecture Decision Log

## Decision 1: Fixture-First Architecture with Graceful Adapter Degradation

- **Date**: 2026-09-30
- **Status**: Accepted
- **Context**: The product loop requires restaurant candidate data and text classification. External APIs (Google Places, TypeSafe/JEV) may lack credentials or hit rate limits during testing and portfolio evaluation.
- **Decision**: Put all external providers behind abstract interfaces (`RestaurantProvider`, `CategoryClassifier`). Implement deterministic, self-contained fixtures as first-class defaults. When API keys are absent or requests fail, the application falls back automatically to fixture mode.
- **Consequences**: Zero-friction setup for new contributors and reviewers. Guarantees deterministic testing without external API costs or failures.

## Decision 2: Pure Domain Logic Separated from Streamlit and External SDKs

- **Date**: 2026-09-30
- **Status**: Accepted
- **Context**: Embedding ranking logic, hard constraints, and database queries directly into Streamlit scripts causes tight coupling, hinders automated unit testing, and makes the system brittle.
- **Decision**: Keep all domain entities, ranking mathematics, constraint filtering, schedule rotations, and persistence in `src/`. Streamlit serves strictly as a presentation layer consuming domain services.
- **Consequences**: High testability via pytest, clean module boundaries, and presentation-ready code architecture.

## Decision 3: Explicit Linear Baseline Ranker Before Machine Learning

- **Date**: 2026-09-30
- **Status**: Accepted
- **Context**: Jumping straight into complex or opaque ML rankers obscures the feature contributions and makes it impossible to evaluate whether machine learning adds genuine value.
- **Decision**: Implement a transparent, weighted linear scoring formula with configurable weights and normalized features (`distance_fit`, `rating_quality`, `price_fit`, etc.). Build a simple, reproducible ML acceptance classification experiment only after the deterministic pipeline and feedback loops operate end to end.
- **Consequences**: Clear baseline benchmark, fully explainable recommendation decisions for Admins, and measurable ML comparison.

## Decision 4: Deterministic Synthetic Behavior and Random Seed

- **Date**: 2026-09-30
- **Status**: Accepted
- **Context**: The product loop needs employee reviews, participation signals, and historical acceptance data to demonstrate the scheduling feedback loop and train predictive models.
- **Decision**: Generate synthetic employee feedback and historical interactions using a fixed random seed (`RANDOM_SEED=42`). Label all synthetic signals explicitly in the UI and documentation.
- **Consequences**: Entirely reproducible evaluation runs. Complete honesty regarding the synthetic nature of the data.

## Decision 5: Resilient NumPy ML Implementation and Dependency Minimalism

- **Date**: 2026-09-30 (Updated 2026-10-01)
- **Status**: Accepted
- **Context**: Heavy ML and data-frame packages (`scikit-learn`, `pandas`, `scipy`) add large binary wheels and obscure the underlying scoring and classification math for a lightweight scheduling prototype.
- **Decision**: Implement Logistic Regression, Decision Tree classification, and metrics (Accuracy, Precision, Recall, F1, ROC-AUC) directly using clean NumPy algorithms, avoiding direct dependencies on heavier packages like `scikit-learn` or `pandas`. Render tables natively via Markdown tables (`render_table`) instead of `st.dataframe`. Audit and trim `requirements.txt` to remove unused dependencies (`pandas`, `scikit-learn`, `scipy`, `typesafe-sdk`, and `pydantic`).
- **Consequences**: Keeps direct runtime and test dependencies minimal, makes model mechanics directly inspectable in pure NumPy, and ensures fast, portable local installation across operating systems.

## Decision 6: Normalization of Positive Ranking Weights

- **Date**: 2026-10-01
- **Status**: Accepted
- **Context**: Configurable slider weights could sum to more than 1.0. When unnormalized weights exceed 1.0, the positive baseline score saturates at 1.0, hiding relative candidate differences and muting repetition penalties.
- **Decision**: Normalize positive feature weights to sum strictly to 1.0 in `RankingWeights.normalized_positive_weights()`. Compute the positive score in the range [0.0, 1.0], and explicitly subtract the repetition penalty afterwards.
- **Consequences**: Baseline scores never saturate from arbitrary slider configurations. Repetition penalties remain mathematically explicit and observable.

## Decision 7: Probabilistic Stratified Synthetic Dataset and Tied-Rank ROC-AUC

- **Date**: 2026-10-01 (Updated 2026-10-01)
- **Status**: Accepted
- **Context**: The original synthetic dataset generated 100% positive outcomes because latent utility values were all positive. An unused validation split added complexity without serving any hyperparameter tuning or early stopping. Unadjusted rank assignment during ROC-AUC calculation inflated tied predictions.
- **Decision**: Generate binary outcomes probabilistically via Bernoulli trials against a logistic sigmoid of centered latent utility. Implement deterministic stratified partitioning across an 80% train and 20% test split. Compute ROC-AUC via the Mann-Whitney U statistic with average ranks for tied prediction values.
- **Consequences**: Models evaluate against a realistic binary classification task (70.6% positive / 29.4% negative). Evaluation metrics are mathematically sound, and the pipeline avoids unused validation overhead.

## Decision 8: Idempotent Feedback Logging and Rejection Cleanup

- **Date**: 2026-10-01
- **Status**: Accepted
- **Context**: In the original implementation, rejected recommendations generated synthetic employee feedback as if meals had been served. Repeated Admin submissions for the same date also appended duplicate conflicting records.
- **Decision**: Key Admin decisions and employee feedback strictly by `(company_id, date)`. Use `ON CONFLICT (company_id, date) DO UPDATE` for idempotent updates. When an Admin rejects a recommendation, delete any existing employee feedback record for that date and generate no new employee signals.
- **Consequences**: Canceled meals produce no employee ratings. Resubmitting decisions remains consistent and idempotent.

## Decision 9: Truthful External Provider Semantics

- **Date**: 2026-10-01 (Updated 2026-10-01)
- **Status**: Accepted
- **Context**: Google Places `business_status=OPERATIONAL` only indicates that a venue is physically open, not that it provides catering delivery. TypeSafe/JEV classification previously simulated integration while relying entirely on local fallback rules.
- **Decision**: Map Google Places candidates to `venue_operational_status="operational"`, `delivery_status="unverified"`, and `is_open_for_delivery=False`. Allow unverified candidates to proceed in `ConstraintFilter(allow_unverified_delivery=True)` as an explicit prototype assumption. Explicitly set `TypeSafeClassifierAdapter.is_live = False` and state in UI and documentation that TypeSafe operates in deterministic fallback mode.
- **Consequences**: Eliminates false capability claims. Preserves semantic integrity across public and synthetic boundaries.

## Decision 10: Transactional SQLite Migration for Legacy Schemas

- **Date**: 2026-10-01
- **Status**: Accepted
- **Context**: Databases created on `main` lacked unique constraints on `(company_id, date)`, causing upsert queries with `ON CONFLICT` to crash with `OperationalError`.
- **Decision**: Implement an automatic schema migration on repository startup: deduplicate rows deterministically by `(company_id, date)` keeping the latest record, then create unique indexes on both `admin_feedback` and `employee_feedback`.
- **Consequences**: Existing databases upgrade safely without external migration frameworks or data loss.

## Decision 11: Feasible Candidate Pool Boundary Handling

- **Date**: 2026-10-01
- **Status**: Accepted
- **Context**: When company operational constraints excluded all candidates, the scheduler raised an unhandled `IndexError`. Additionally, the UI hardcoded a promise of 3 alternatives even when fewer candidates existed.
- **Decision**: Detect empty candidate pools before ranking and raise `NoFeasibleCandidatesError` with actionable diagnosis. Catch this exception in Streamlit to present a clear recovery message. Display truthful alternative counts dynamically.
- **Consequences**: Prevents UI crashes and accurately reflects available alternatives.

## Decision 12: Ranking Engine Edge Cases and Deterministic Tie-Breaking

- **Date**: 2026-10-01
- **Status**: Accepted
- **Context**: Non-positive total positive weights were silently replaced with uniform defaults, and tied candidates lacked a final deterministic tie-breaker.
- **Decision**: Raise `ValueError` when total positive weight is non-positive. Apply `place_id` ascending as a final tie-breaker after score, rating, and user ratings count.
- **Consequences**: Explicit configuration validation and fully deterministic candidate ordering.

## Decision 13: Fully Synthetic Fixture Architecture

- **Date**: 2026-10-01
- **Status**: Accepted
- **Context**: Rather than combining real restaurant identities with synthetic operational attributes, the portfolio repository uses a fully synthetic fixture set anchored in realistic Durham, NC coordinates. This avoids misrepresenting any real business with synthetic delivery attributes, ratings, or operational constraints.
- **Decision**: Adopt a fully synthetic fixture design:
  1. Use fictional restaurant identities (e.g., `Bull City Kitchen`, `Oak & Grain Mediterranean`, `Triangle Tacos`, `Durham Green Table`) with plausible Durham coordinates and realistic cuisine tags.
  2. Keep operational scheduling attributes (order minimums, cutoff windows, delivery status, historical acceptance) as explicitly labeled synthetic assumptions (`operational_attributes_source="synthetic_portfolio_assumption"`).
  3. Represent boundary failure cases with explicitly labeled synthetic entries (`Synthetic Out-of-Radius Candidate`, `Synthetic Low-Rating Candidate`, `Synthetic High-Price Candidate`, `Synthetic Unavailable Candidate`).
  4. Preserve the Google Places adapter as an optional live mode that queries real public venues with truthful unverified delivery status.
- **Consequences**: Deterministic, self-contained demonstration with realistic geographic dispersion around Durham, NC without attributing synthetic behavior or ratings to real businesses.

## Decision 14: Provenance Separation, Weekday Alignment, and Session Request Budgets

- **Date**: 2026-10-06
- **Status**: Accepted
- **Context**: Several boundary behaviors required hardening to keep data provenance, scheduling semantics, logging, and API budgets consistent across the app and adapters.
- **Decision**:
  1. Differentiate fixture provenance from live Google Places provenance in explanations and badges; never label synthetic ratings as public reviews or synthetic delivery as confirmed.
  2. Preserve missing Google Places metadata (`rating`, `user_ratings_total`, `price_level`) as `None` rather than fabricating values; tag live candidate identity and metadata provenance to `google_places_api`.
  3. Advance schedule dates deterministically to match configured delivery weekdays (e.g., `Monday`, `Wednesday`, `Friday`) and document within-run candidate reuse when fewer than four unused eligible candidates remain.
  4. Sanitize Google Places exception logging to record error types without formatting raw exception strings or URLs that could expose API keys.
  5. Persist `GooglePlacesRestaurantProvider` across Streamlit reruns in `st.session_state` to enforce the per-session request budget (`max_requests_per_run=5`).
  6. Document explicitly that persisted feedback drives operational and evaluation metrics only; automated ranker retraining is out of prototype scope.
- **Consequences**: Clean separation between observed public facts and synthetic prototype assumptions across all layers, accurate weekday scheduling, and bounded external API usage.

## Decision 15: Missing-Price Policy, Within-Run Candidate Reuse, and Synthetic Delivery Labels

- **Date**: 2026-10-06
- **Status**: Accepted
- **Context**: Three boundary behaviors required explicit specification across code, UI, and documentation:
- **Decision**:
  1. Document missing-price policy: When Google Places `price_level` is `None`, the candidate preserves `None`. Budget constraints are skipped because price information is unavailable; budget eligibility is unverified. Ranking applies an internal neutral estimate of US$18 for `price_fit`. This estimate is internal only, not an observed price from Google Places, and does not overwrite the provider field.
  2. Align candidate-reuse documentation across all specifications: During a scheduling run, previously used candidates may re-enter the candidate pool when fewer than four unused eligible candidates remain. Reintroduced candidates retain the repetition penalty. This is within-run behavior, not a persistent cross-run 14-day repetition window.
  3. Correct synthetic delivery labels in the candidate UI: Label open fixtures as `delivery: synthetic eligible` and unavailable fixtures (`place_fail_closed_01`) as `delivery: synthetic unavailable`.
- **Consequences**: Accurate documentation, consistent candidate-reuse terminology across all docs, and truthful candidate state labeling in UI tables.

## Decision 16: HTTP Query-Key Log Redaction and Markdown Table Sanitization

- **Date**: 2026-12-25
- **Status**: Accepted
- **Context**: Two defense-in-depth gaps existed in external data handling: `httpx` logs full request URLs—including `?key=<GOOGLE_PLACES_API_KEY>`—at `INFO` level on live calls, and `render_table` replaced `|` characters without normalizing embedded newlines, allowing multi-line strings to break Markdown table rows.
- **Decision**:
  1. Attach `_QueryKeyRedactionFilter` idempotently to the `httpx` and `httpcore` loggers inside `GooglePlacesRestaurantProvider` to replace `key=` query values with `[REDACTED]`. Support optional `http_client` injection so tests exercise the real `httpx.Client` logging pipeline via `MockTransport`.
  2. Extract `build_markdown_table` into `app/ui_helpers.py` and flatten line breaks via `splitlines()` while replacing `|` with `/` in every cell and header.
- **Consequences**: Live API query keys never leak through `httpx`/`httpcore` logs, and external strings or Admin notes cannot break rendered Markdown tables.

## Decision 17: Runtime Wiring, Places API (New), Session Isolation, ML Evaluation Rigor, and CI

- **Date**: 2026-12-25
- **Status**: Accepted
- **Context**: A critical review surfaced five architectural and methodological improvements: `company_profile.json` was passive in runtime, `CategoryClassifier` was unused, `GooglePlacesRestaurantProvider` called the legacy query-key endpoint, Streamlit wrote all feedback to a single shared SQLite file, `AcceptanceExperiment` lacked a majority-class floor, confusion counts, aligned features, and train-only standardization, and no CI workflow existed.
- **Decision**:
  1. Add `load_default_company_profile()` to drive Streamlit sidebar defaults and `CompanyProfile` construction directly from `data/fixtures/company_profile.json`.
  2. Wire `TypeSafeClassifierAdapter` (`is_live=False`) into `GooglePlacesRestaurantProvider` cuisine normalization and the Admin override form (`auto (classify from note)` / `other` with note), removing duplicated mapping code.
  3. Upgrade `GooglePlacesRestaurantProvider` to Google Places API (New) (`POST https://places.googleapis.com/v1/places:searchNearby`) with `X-Goog-Api-Key` and `X-Goog-FieldMask` headers while keeping HTTP log redaction as defense-in-depth.
  4. Isolate Streamlit sessions via temporary SQLite paths (`create_isolated_session_db_path()`) with optional `MEAL_SCHEDULER_DB_PATH` override and cap `Operational Note` at 200 characters.
  5. Align `AcceptanceExperiment` to the 8 positive `RankingEngine` features, apply train-only z-score standardization inside `SimpleLogisticRegression` (`l2_reg=0.05`), and report a majority-class baseline, specificity (TNR), and `TP / FP / TN / FN` confusion counts.
  6. Add `.github/workflows/ci.yml` with `permissions: contents: read`, SHA-pinned actions, `gitleaks detect --redact`, and zero-credential `pytest`.
- **Consequences**: Eliminates dead abstractions, removes API keys from URLs, prevents cross-session feedback contamination, strengthens ML evaluation honesty, and verifies every push/PR automatically.


## Browser preview

Serve docs/index.html through Pages. The standalone demo uses a snapshot of the synthetic fixture and a simplified one-meal filter for ten diners. Refresh the embedded rows when fixtures change. Distance, quality thresholds and weekly planning stay in Python. The ML panel reports the fixed README experiment independently of the filters.
