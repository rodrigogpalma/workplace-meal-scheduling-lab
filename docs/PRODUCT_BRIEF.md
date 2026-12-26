# Meal Scheduling Optimizer Lab

## Status

Portfolio and learning project.

Canonical repository: https://github.com/rodrigogpalma/workplace-meal-scheduling-lab

Primary purpose: build practical capability in AI/ML Product Management by solving a realistic workplace meal scheduling and recommendation problem.

Secondary purpose: create a transparent, reproducible GitHub portfolio case demonstrating applied AI and ML product management.

## Boundary

This project is an independent technical product laboratory and portfolio project.

Use only:

- public product information;
- public restaurant/place data;
- synthetic company, employee, operational, and feedback data;
- independent product hypotheses and experiments.

Do not use or imply access to:

- proprietary ranking logic;
- private customer data;
- internal architecture;
- confidential business metrics;
- private datasets;
- production ML systems.

See `docs/EVIDENCE_AND_ASSUMPTIONS.md` for the evidence boundary.

## Product problem

A workplace meal program needs to decide which restaurants should appear in a company's future meal schedule.

The relevant decision is upstream of the employee's meal choice.

The simplified product loop is:

```text
company meal plan
-> restaurant candidates
-> hard constraints
-> transparent ranking
-> multi-day restaurant rotation
-> Admin accept / replace / reject
-> employee orders and reviews
-> metrics and feedback
-> next scheduling iteration
```

### Core product question

How can we improve schedule quality while reducing unnecessary manual Operations work without removing human judgment where it still adds value?

## Domain Product Model

A typical workplace meal program follows this workflow:

1. A company/Admin configures meal plans by location, subsidy, and ordering schedule.
2. A scheduling system or operations team proposes a recurring restaurant rotation.
3. Admins can view scheduled restaurants and request changes.
4. Employees view the available restaurants for a date and place or modify orders before the restaurant cutoff.
5. Restaurants have order cutoffs and minimum-dollar economics.
6. Employees can leave reviews.
7. Workplace chat tools (such as Slack or Microsoft Teams) can surface schedules, restaurant options, reminders, delivery updates, and review prompts.

Important distinction:

> Employees do not freely choose any restaurant in the marketplace for any day. The portfolio problem is the upstream scheduling decision: which restaurants should appear in a company's future rotation under business, operational, and preference constraints?

## Working hypothesis

A transparent recommendation/ranking and constrained-scheduling system can reduce manual scheduling effort while preserving or improving schedule quality, provided that it:

- respects hard operational and economic constraints;
- balances relevance and diversity;
- captures Admin overrides and structured feedback (future ranking adaptation from persisted feedback is a production capability);
- records synthetic employee feedback signals for outcome measurement;
- exposes understandable decision evidence.

This is a **portfolio hypothesis** for an automated workplace meal scheduling system.

## Primary user

Operations/Admin.

## Primary job to be done

Generate a sensible weekly restaurant rotation for a company while:

- exposing why each restaurant was selected;
- showing viable alternatives;
- respecting hard constraints;
- preserving human override;
- capturing structured feedback.

## MVP

The first usable version should allow a user to:

1. Define a sample company location and meal plan:
   - delivery days;
   - delivery time;
   - subsidy/budget;
   - employee count;
   - dietary coverage targets;
   - cuisine preferences;
   - maximum radius;
   - repetition window (informational parameter; within-run place avoidance enforced);
   - minimum quality threshold.
2. Retrieve nearby restaurant candidates from:
   - a deterministic fixture provider; and
   - Google Places when credentials are available.
3. Enrich candidates with public attributes and clearly labeled synthetic portfolio attributes.
4. Apply company-level hard constraints.
5. Generate a transparent multi-day restaurant schedule.
6. Show:
   - one recommended restaurant per date;
   - up to three alternatives, depending on feasible pool size;
   - score components;
   - exclusion reasons for hard-constraint failures.
7. Allow the Admin to:
   - Accept;
   - Replace;
   - Reject;
   - record a reason code;
   - optionally add a note.
8. Persist Admin feedback.
9. Generate deterministic synthetic employee order/review signals.
10. Show simple product and system metrics.
11. Run a first reproducible ML experiment only after the deterministic loop works.

### MVP success

A complete end-to-end loop works for one synthetic company:

```text
restaurant candidates
-> constrained weekly schedule
-> Admin decision
-> synthetic employee feedback
-> updated evaluation signals
```

The application must also work in fixture mode without external API credentials.

## Data strategy

### Public restaurant data

Primary live source: Google Places API.

Potential fields, subject to API availability and terms:

- place ID;
- name;
- types/categories;
- rating;
- user rating count;
- price level;
- business status;
- coordinates;
- opening hours;
- other explicitly available public attributes.

Do not invent Google Places fields.

If a feature is useful to the product but unavailable from Google Places, represent it explicitly as synthetic portfolio data.

### Synthetic business data

Create synthetic data for:

- company profile;
- office location;
- budget/subsidy;
- lunch windows;
- cuisine preferences;
- exclusions;
- minimum rating;
- maximum radius;
- preferred price band;
- repetition rules;
- dietary preferences;
- past schedule;
- prior feedback;
- optional order minimums/cutoffs where needed for the experiment.

### Feedback data

Explicit Admin signals:

- accepted recommendation;
- rejected recommendation;
- replacement;
- reason code;
- free-text note.

Synthetic employee signals:

- order participation rate;
- average review score;
- dietary satisfaction;
- repeat-request signal.

## JEV / TypeSafe

JEV is an optional classification component, **not the ranker**.

Potential uses:

- cuisine/category normalization;
- restaurant segmentation;
- dietary-suitability classification;
- review/theme classification;
- override-reason classification.

JEV outputs may become structured features consumed by the baseline ranker or later ML experiments.

## Baseline ranking

Start without machine learning.

Candidate normalized features:

- `distance_fit`
- `rating_quality`
- `rating_confidence`
- `price_fit`
- `cuisine_preference_fit`
- `dietary_coverage`
- `diversity_bonus`
- `historical_acceptance`
- `historical_review_score`
- `repetition_penalty`

Example conceptual form:

```text
ranking_score =
    w1 * distance_fit
  + w2 * rating_quality
  + w3 * preference_fit
  + w4 * price_fit
  + w5 * diversity
  + w6 * historical_acceptance
  - w7 * repetition_penalty
  - w8 * constraint_penalty
```

Weights must be explicit and editable.

### Why baseline first

- creates a benchmark;
- exposes assumptions;
- supports explainability;
- enables later comparison with learned approaches;
- avoids claiming ML value before measurement.

## Hard constraints

At minimum:

- within maximum radius;
- acceptable price/budget band where data exists (when public price data is unavailable, budget constraints are not applied because budget eligibility cannot be verified; ranking uses an internal neutral prototype estimate of US$18 for price_fit, which is an internal ranking estimate only, not an observed price from Google Places, and does not overwrite the missing public field);
- not closed/unavailable when availability data exists;
- configurable minimum rating/review-confidence rule;
- compatible schedule slot;
- within-run restaurant avoidance and repetition penalties (note: cross-run rolling 14-day repetition window is not yet implemented).

Hard constraints must be distinguishable from soft preferences.

## Scheduling

Do not return only a Top-K list.

Generate a weekly rotation across multiple dates.

For each date:

- recommend one restaurant;
- show up to three alternatives, depending on feasible pool size;
- avoid unnecessary repetition (within-run place avoidance, non-consecutive cuisine; during a scheduling run, previously used candidates may re-enter the candidate pool when fewer than four unused eligible candidates remain, retaining the repetition penalty);
- explain the score;
- expose hard constraints that removed candidates.

## Human-in-the-loop

Human override is a feature, not automatically a failure.

Track:

- acceptance rate;
- override rate;
- override reason;
- repeated override patterns;
- override outcomes.

Candidate reason codes:

- cuisine mismatch;
- too expensive;
- too far;
- repetitive;
- unavailable;
- dietary mismatch;
- operational concern;
- employee request;
- other.

Use overrides to discover:

- missing features;
- incorrect weights;
- data-quality problems;
- cases where human judgment should remain authoritative.

## Evaluation

Keep **model/system quality** separate from **product success**.

### System/ranking metrics

Candidate metrics:

- Precision@K;
- Recall@K where meaningful;
- NDCG@K;
- Mean Reciprocal Rank;
- acceptance rate @K;
- coverage;
- diversity;
- novelty;
- repetition rate.

### Product metrics

Candidate metrics:

- Admin recommendation acceptance rate;
- override rate;
- schedule quality score;
- manual intervention rate;
- employee satisfaction;
- restaurant diversity;
- repeat satisfaction;
- time spent creating a schedule.

### Guardrail metrics

- maximum-distance violations;
- unavailable restaurant recommendations;
- budget violations;
- excessive cuisine repetition;
- low-confidence recommendations;
- hard-constraint violation count.

## Explainability

Generate explanations from structured evidence only.

Example:

> Selected because it is close to the office, matches the target price band, has strong rating confidence, improves cuisine diversity, and was not scheduled earlier this week.

Do not use an LLM to invent reasons that are not represented in the underlying features.

## First ML experiment

Only after the deterministic end-to-end loop works.

Start simple:

- logistic regression; or
- a simple tree-based model.

Initial task:

> Predict Admin acceptance from synthetic historical interactions.

Requirements:

- fixed random seed;
- explicit stratified train/test methodology;
- at least one appropriate predictive metric;
- comparison with the deterministic baseline;
- explicit synthetic-data and sparsity limitations;
- no claim of superiority unless measured.

Do not begin with deep learning.

## Learning objectives

The project exists to practice:

- recommendation/ranking fundamentals;
- features and labels;
- deterministic baselines;
- feedback loops;
- offline evaluation;
- product metrics;
- human-in-the-loop design;
- override analysis;
- model/product trade-offs;
- explainability;
- experimentation;
- data quality;
- responsible automation;
- AI-orchestrated execution.

## Portfolio narrative

Preferred future description:

> My background is primarily Technical Product and applied AI. I wanted to deepen my understanding of ML Product Management, especially recommendation, ranking, evaluation, and feedback loops, so I built a small scheduling optimization product using public restaurant data and synthetic behavioral signals. I started with a deterministic baseline, added feedback capture and evaluation, then tested a simple learning-based ranking approach. I used AI coding tools for implementation while retaining ownership of product framing, feature design, constraints, metrics, validation, and final decisions.

Do not present this project as professional production ML experience.

## Definition of success

The project succeeds even if:

- the learned model does not beat the deterministic baseline.

The project is successful when the author can:

- explain ranking/recommendation fundamentals;
- define features and labels;
- distinguish hard constraints from preferences;
- design feedback loops;
- discuss offline vs. product evaluation;
- reason about model quality vs. business value;
- explain human overrides;
- show a working artifact;
- document decisions and learning;
- provide a credible Applied AI / ML Product case for a technical portfolio.
