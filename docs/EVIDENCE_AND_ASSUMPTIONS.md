# Evidence and Assumptions

This document defines the data provenance boundaries, synthetic assumptions, and evaluation hypotheses used throughout the Meal Scheduling Optimizer Lab.

---

## 1. Public and External Data

When running in live or public-data mode (e.g., via the Google Places API adapter), the system treats only verifiable fields returned by external APIs as observed facts:

- **Restaurant identity**: Venue name and canonical place identifier.
- **Geographic location**: Latitude and longitude coordinates.
- **Public reputation metrics**: Aggregate rating score and user review counts.
- **Price tier**: Coarse price level indicators (e.g., 1 to 4).
- **Cuisine and category tags**: Primary business categories and venue types.
- **Venue operational status**: Whether the physical location is currently operational (`OPERATIONAL` vs. `CLOSED_PERMANENTLY` / `CLOSED_TEMPORARILY`).

### Important Public Boundary
Public place APIs do not confirm whether a restaurant participates in corporate catering, accepts bulk workplace deliveries, or delivers to specific office loading docks. The system marks delivery availability from public APIs as `unverified` rather than conflating physical venue operation with confirmed catering delivery.

### Missing Public Price Metadata Policy
Google Places often omits price levels (`price_level=None`). The system preserves `price_level=None` and does not invent or overwrite the missing public field. Under this condition:
- Budget constraints are not applied because price information is unavailable; budget eligibility is not considered verified.
- For ranking, the engine uses an internal neutral prototype estimate equivalent to US$18 for `price_fit`.
- This US$18 value is an internal ranking estimate only: it is not an observed restaurant price, is not supplied by Google Places, and does not overwrite the missing public field.
- User explanations and candidate tables clearly indicate that price information is unavailable.

---

## 2. Synthetic Data and Prototype Assumptions

To enable fully offline, deterministic execution and to protect business confidentiality, all operational, behavioral, and organizational attributes are explicitly synthetic:

- **Company Profile**: Office location, employee headcount, subsidy amounts, budget caps, preferred delivery days, and dietary goals.
- **Operational Constraints**: Order minimum amounts ($USD), lead-time cutoff windows (hours before delivery), and estimated kitchen prep times.
- **Historical Acceptance Records**: Prior synthetic Admin accept, replace, or reject decisions used for initial portfolio feature demonstrations and cold-start experiments (note: the current ranker does not retrain or update weights from persisted Admin decisions).
- **Employee Feedback**: Synthetic post-meal participation rates, meal review scores (1.0 to 5.0), and dietary satisfaction indicators generated from a fixed random seed (`seed=42`).
- **ML Interaction Dataset**: 500 synthetic historical recommendation samples with probabilistic binary labels ($P(\text{accepted}=1) = \sigma(\text{logit})$) for offline machine learning experimentation.
- **Default Fixture Candidates**: The default restaurant fixtures use fictional names, synthetic IDs, and plausible central Durham coordinates so that no real-world business is misrepresented by simulated ratings or operational metrics.

---

## 3. Portfolio Hypotheses

The following mechanisms represent prototype design hypotheses evaluated by this project:

- **Linear Feature Scoring**: Transparent linear combination of normalized bounded features (`distance_fit`, `rating_quality`, `rating_confidence`, `price_fit`, `cuisine_preference_fit`, `dietary_coverage`, `diversity_bonus`, `historical_acceptance`, and `repetition_penalty`).
- **Two-Stage Filtering**: Hard operational boundaries (radius, budget, venue status) strictly exclude infeasible venues before ranking, ensuring violations are never masked by soft preferences.
- **Weekly Schedule Diversity**: Multi-day scheduling enforces non-consecutive cuisine selections and within-run place avoidance. During a scheduling run, previously used candidates may re-enter the candidate pool when fewer than four unused eligible candidates remain. Reintroduced candidates retain the repetition penalty. This candidate reuse is within-run behavior and is not a persistent cross-run rolling 14-day repetition window.
- **Admin Feedback Loop**: Admin overrides (replacements and rejections) capture essential human operational context and persist feedback records for metrics measurement. Future ranking adaptation or weight retraining from persisted feedback is a production roadmap capability; the current ranker does not retrain or update weights from persisted Admin decisions.
- **Learned Acceptance Probability**: Testing whether supervised models (Logistic Regression, Decision Trees) can predict Admin acceptance more effectively than a deterministic threshold and a majority-class floor. (Current empirical finding: ML evidence remains inconclusive—standardized Logistic Regression fits the synthetic linear logits better, yet sacrifices specificity relative to the deterministic baseline and lacks real interaction data).

---

## 4. Evidence Rules

Every component, report, and user interface in this project adheres to five evidence rules:

1. **Do not invent API fields**: Only request and represent attributes documented in real external API contracts.
2. **Never treat synthetic attributes as observed facts**: Label all simulated operational and behavioral fields explicitly as synthetic.
3. **Do not claim proprietary insight**: The project explores general product and machine learning trade-offs; it does not claim knowledge of any proprietary commercial system.
4. **Distinguish observed from derived data**: Keep raw API outputs separate from normalized feature values and ranking scores.
5. **Acknowledge inconclusive results**: Report experimental trade-offs truthfully rather than asserting model superiority where evidence does not support it.
