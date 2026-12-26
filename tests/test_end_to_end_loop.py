import pytest
from src.domain.models import AdminDecision, AdminFeedbackRecord, CompanyProfile
from src.providers.fixture_provider import FixtureRestaurantProvider
from src.scheduling.constraints import ConstraintFilter
from src.scheduling.scheduler import WeeklyScheduler
from src.feedback.repository import FeedbackRepository
from src.feedback.synthetic import SyntheticFeedbackGenerator
from src.evaluation.calculator import MetricsCalculator
from src.ml.experiment import AcceptanceExperiment


def test_complete_end_to_end_product_loop(tmp_path):
    # 1. Company Meal Plan
    company = CompanyProfile(
        company_id="comp_test_e2e",
        name="Demo Company",
        office_lat=35.9940,
        office_lng=-78.8986,
        employee_count=85,
        subsidy_per_employee=18.0,
        budget_max_per_meal=26.0,
        delivery_days=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
        delivery_time="12:00",
        cuisine_preferences=["Mediterranean", "Asian", "Mexican", "Italian", "Salads"],
        dietary_targets=["Vegetarian", "Vegan", "Gluten-Free"],
        max_distance_km=8.0,
        repetition_window_days=14,
        min_rating=4.0,
        min_user_ratings_count=50,
    )

    # 2. Retrieve Candidate Restaurants
    provider = FixtureRestaurantProvider()
    candidates = provider.get_candidates(company)
    assert len(candidates) >= 15

    # 3. Hard Constraints Filtering
    constraint_filter = ConstraintFilter()
    passed, excluded = constraint_filter.filter_candidates(candidates, company)
    assert len(passed) > 0
    assert len(excluded) > 0

    # 4. Weekly Rotation Scheduling with Transparent Ranking & Explanations
    scheduler = WeeklyScheduler()
    schedule = scheduler.generate_weekly_schedule(company, candidates, start_date="2026-10-05")
    assert len(schedule.days) == 5
    assert schedule.diversity_score >= 0.80

    # 5. Human-in-the-Loop Admin Overrides
    db_file = str(tmp_path / "e2e_feedback.db")
    repo = FeedbackRepository(db_path=db_file)
    synth_gen = SyntheticFeedbackGenerator(seed=42)

    # Accept Monday, Replace Tuesday with Alt #1, Accept Wednesday, Accept Thursday, Reject Friday
    monday = schedule.days[0]
    tuesday = schedule.days[1]
    alt_tuesday = tuesday.alternatives[0]

    # Record Monday Accept
    repo.save_admin_feedback(
        AdminFeedbackRecord(
            feedback_id="e2e_fb_mon",
            company_id=company.company_id,
            date=monday.date,
            scheduled_place_id=monday.recommended.candidate.place_id,
            decision=AdminDecision.ACCEPTED,
        )
    )
    repo.save_employee_feedback(
        synth_gen.generate_employee_signal(monday.recommended.candidate, company, monday.date)
    )

    # Record Tuesday Replace
    repo.save_admin_feedback(
        AdminFeedbackRecord(
            feedback_id="e2e_fb_tue",
            company_id=company.company_id,
            date=tuesday.date,
            scheduled_place_id=tuesday.recommended.candidate.place_id,
            decision=AdminDecision.REPLACED,
            replacement_place_id=alt_tuesday.candidate.place_id,
            reason_code="cuisine mismatch",
            notes="Team craved alternative cuisine",
        )
    )
    repo.save_employee_feedback(
        synth_gen.generate_employee_signal(alt_tuesday.candidate, company, tuesday.date)
    )

    # 6. Evaluation Metrics
    calc = MetricsCalculator(repository=repo)
    metrics = calc.compute_metrics(company.company_id, average_recommendation_score=schedule.average_score)

    assert metrics.total_scheduled_meals == 2
    assert metrics.admin_acceptance_rate == 0.50
    assert metrics.admin_override_rate == 0.50
    assert metrics.average_employee_review_score > 3.0

    # 7. First Reproducible ML Experiment
    exp = AcceptanceExperiment(seed=42, n_samples=300)
    ml_result = exp.run_experiment()
    assert "Baseline (Deterministic Threshold)" in ml_result.metrics
    assert "Logistic Regression" in ml_result.metrics
    assert "Decision Tree" in ml_result.metrics
    assert ml_result.metrics["Logistic Regression"]["accuracy"] > 0.60
