import os
import pytest
from src.domain.models import (
    AdminDecision,
    AdminFeedbackRecord,
    CompanyProfile,
    EmployeeFeedbackSignal,
    RestaurantCandidate,
)
from src.feedback.repository import FeedbackRepository, create_isolated_session_db_path
from src.feedback.synthetic import SyntheticFeedbackGenerator
from src.evaluation.calculator import MetricsCalculator


@pytest.fixture
def temp_db_path(tmp_path):
    return str(tmp_path / "test_feedback.db")


@pytest.fixture
def sample_company():
    return CompanyProfile(
        company_id="comp_demo_01",
        name="Demo Company",
        office_lat=35.9940,
        office_lng=-78.8986,
        employee_count=85,
        subsidy_per_employee=18.0,
        budget_max_per_meal=26.0,
        delivery_days=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
        delivery_time="12:00",
        cuisine_preferences=["Mediterranean", "Asian", "Mexican"],
        dietary_targets=["Vegetarian", "Vegan"],
        max_distance_km=8.0,
        repetition_window_days=14,
        min_rating=4.0,
        min_user_ratings_count=50,
    )


@pytest.fixture
def sample_candidate():
    return RestaurantCandidate(
        place_id="place_med_01",
        name="Oak & Grain Mediterranean",
        cuisine="Mediterranean",
        rating=4.6,
        user_ratings_count=500,
        price_level=2,
        latitude=35.986,
        longitude=-78.906,
        distance_km=1.2,
        dietary_tags=["Vegetarian", "Vegan"],
        is_open_for_delivery=True,
    )


def test_feedback_repository_persists_and_retrieves_records(temp_db_path):
    repo = FeedbackRepository(db_path=temp_db_path)

    record1 = AdminFeedbackRecord(
        feedback_id="fb_01",
        company_id="comp_demo_01",
        date="2026-10-05",
        scheduled_place_id="place_med_01",
        decision=AdminDecision.ACCEPTED,
        notes="Great choice for Monday",
    )
    record2 = AdminFeedbackRecord(
        feedback_id="fb_02",
        company_id="comp_demo_01",
        date="2026-10-06",
        scheduled_place_id="place_wok_01",
        decision=AdminDecision.REPLACED,
        replacement_place_id="place_mex_01",
        reason_code="cuisine mismatch",
        notes="Team requested tacos instead",
    )

    repo.save_admin_feedback(record1)
    repo.save_admin_feedback(record2)

    history = repo.get_admin_feedback("comp_demo_01")
    assert len(history) == 2
    assert history[0].decision == AdminDecision.ACCEPTED
    assert history[1].decision == AdminDecision.REPLACED
    assert history[1].replacement_place_id == "place_mex_01"
    assert history[1].reason_code == "cuisine mismatch"


def test_synthetic_feedback_generator_produces_deterministic_signals(sample_company, sample_candidate):
    gen = SyntheticFeedbackGenerator(seed=42)

    signal1 = gen.generate_employee_signal(
        candidate=sample_candidate,
        company=sample_company,
        date="2026-10-05",
    )
    # Regenerate with same seed
    gen2 = SyntheticFeedbackGenerator(seed=42)
    signal2 = gen2.generate_employee_signal(
        candidate=sample_candidate,
        company=sample_company,
        date="2026-10-05",
    )

    assert isinstance(signal1, EmployeeFeedbackSignal)
    assert signal1.participation_rate == signal2.participation_rate
    assert signal1.average_rating == signal2.average_rating
    assert 0.0 <= signal1.participation_rate <= 1.0
    assert 1.0 <= signal1.average_rating <= 5.0
    assert 0.0 <= signal1.dietary_satisfaction <= 1.0


def test_metrics_calculator_computes_accurate_summary(temp_db_path):
    repo = FeedbackRepository(db_path=temp_db_path)

    # 3 accepted, 1 replaced, 1 rejected
    decisions = [
        ("fb_1", "2026-10-05", "p1", AdminDecision.ACCEPTED, None),
        ("fb_2", "2026-10-06", "p2", AdminDecision.ACCEPTED, None),
        ("fb_3", "2026-10-07", "p3", AdminDecision.REPLACED, "p3_alt"),
        ("fb_4", "2026-10-08", "p4", AdminDecision.ACCEPTED, None),
        ("fb_5", "2026-10-09", "p5", AdminDecision.REJECTED, None),
    ]
    for fid, d, pid, dec, rep in decisions:
        repo.save_admin_feedback(
            AdminFeedbackRecord(
                feedback_id=fid,
                company_id="c1",
                date=d,
                scheduled_place_id=pid,
                decision=dec,
                replacement_place_id=rep,
            )
        )

    # Add employee feedback signals
    ratings = [4.5, 4.2, 4.8, 4.0, 3.9]
    for i, r in enumerate(ratings):
        repo.save_employee_feedback(
            EmployeeFeedbackSignal(
                company_id="c1",
                date=f"2026-10-0{5+i}",
                place_id=f"p{i+1}",
                participation_rate=0.82,
                average_rating=r,
                dietary_satisfaction=0.90,
                repeat_request=(r >= 4.5),
            )
        )

    calc = MetricsCalculator(repository=repo)
    metrics = calc.compute_metrics("c1")

    assert metrics.total_scheduled_meals == 5
    # 3 accepted out of 5 = 60%
    assert metrics.admin_acceptance_rate == 0.60
    # 2 overrides (1 replaced + 1 rejected) out of 5 = 40%
    assert metrics.admin_override_rate == 0.40
    # Average of ratings: (4.5 + 4.2 + 4.8 + 4.0 + 3.9) / 5 = 4.28
    assert metrics.average_employee_review_score == 4.28


def test_admin_decision_semantics_and_rejection_no_employee_feedback(temp_db_path, sample_company, sample_candidate):
    repo = FeedbackRepository(db_path=temp_db_path)
    synth_gen = SyntheticFeedbackGenerator(seed=42)
    cid = sample_company.company_id

    # 1. Accept: meal is served from recommended
    rec_accepted = AdminFeedbackRecord(
        feedback_id="fb_mon",
        company_id=cid,
        date="2026-10-05",
        scheduled_place_id=sample_candidate.place_id,
        decision=AdminDecision.ACCEPTED,
    )
    repo.save_admin_feedback(rec_accepted)
    # Employee feedback generated for served candidate
    repo.save_employee_feedback(
        synth_gen.generate_employee_signal(sample_candidate, sample_company, "2026-10-05")
    )

    # 2. Replace: meal is served from replacement
    rep_candidate = RestaurantCandidate(
        place_id="place_rep_01",
        name="Replacement Tacos",
        cuisine="Mexican",
        rating=4.7,
        user_ratings_count=200,
        price_level=2,
        latitude=35.986,
        longitude=-78.906,
        distance_km=1.5,
    )
    rec_replaced = AdminFeedbackRecord(
        feedback_id="fb_tue",
        company_id=cid,
        date="2026-10-06",
        scheduled_place_id="place_wok_01",
        decision=AdminDecision.REPLACED,
        replacement_place_id=rep_candidate.place_id,
        reason_code="cuisine mismatch",
    )
    repo.save_admin_feedback(rec_replaced)
    # Employee feedback generated for replacement candidate
    repo.save_employee_feedback(
        synth_gen.generate_employee_signal(rep_candidate, sample_company, "2026-10-06")
    )

    # 3. Reject: meal was NOT served / canceled -> NO employee feedback must be generated
    rec_rejected = AdminFeedbackRecord(
        feedback_id="fb_wed",
        company_id=cid,
        date="2026-10-07",
        scheduled_place_id="place_closed_01",
        decision=AdminDecision.REJECTED,
        reason_code="unavailable",
    )
    repo.save_admin_feedback(rec_rejected)
    # Explicitly do NOT generate employee feedback for rejected meal

    admin_records = repo.get_admin_feedback(cid)
    emp_signals = repo.get_employee_feedback(cid)

    assert len(admin_records) == 3
    # Exactly 2 employee signals (for Accepted and Replaced). None for Rejected!
    assert len(emp_signals) == 2
    dates_with_employee_feedback = [s.date for s in emp_signals]
    assert "2026-10-05" in dates_with_employee_feedback
    assert "2026-10-06" in dates_with_employee_feedback
    assert "2026-10-07" not in dates_with_employee_feedback


def test_admin_resubmission_idempotency_and_rejection_cleanup(temp_db_path, sample_company, sample_candidate):
    repo = FeedbackRepository(db_path=temp_db_path)
    synth_gen = SyntheticFeedbackGenerator(seed=42)
    cid = sample_company.company_id

    date = "2026-10-05"
    # Step 1: Admin initially Accepts
    repo.save_admin_feedback(
        AdminFeedbackRecord(
            feedback_id="fb_mon",
            company_id=cid,
            date=date,
            scheduled_place_id="place_a",
            decision=AdminDecision.ACCEPTED,
        )
    )
    repo.save_employee_feedback(
        synth_gen.generate_employee_signal(sample_candidate, sample_company, date)
    )
    assert len(repo.get_employee_feedback(cid)) == 1

    # Step 2: Admin resubmits for same date with Replace
    alt_candidate = RestaurantCandidate(
        place_id="place_b",
        name="Place B",
        cuisine="Italian",
        rating=4.5,
        user_ratings_count=100,
        price_level=2,
        latitude=35.986,
        longitude=-78.906,
    )
    repo.save_admin_feedback(
        AdminFeedbackRecord(
            feedback_id="fb_mon",
            company_id=cid,
            date=date,
            scheduled_place_id="place_a",
            decision=AdminDecision.REPLACED,
            replacement_place_id="place_b",
        )
    )
    repo.save_employee_feedback(
        synth_gen.generate_employee_signal(alt_candidate, sample_company, date)
    )
    # Must NOT have duplicate records for the same company and date!
    signals_after_replace = repo.get_employee_feedback(cid)
    assert len(signals_after_replace) == 1
    assert signals_after_replace[0].place_id == "place_b"

    # Step 3: Admin changes mind and Rejects the meal for this date
    repo.save_admin_feedback(
        AdminFeedbackRecord(
            feedback_id="fb_mon",
            company_id=cid,
            date=date,
            scheduled_place_id="place_a",
            decision=AdminDecision.REJECTED,
        )
    )
    repo.delete_employee_feedback(cid, date)
    signals_after_reject = repo.get_employee_feedback(cid)
    assert len(signals_after_reject) == 0


def test_metrics_calculator_represents_empty_history_as_none_or_na(temp_db_path):
    repo = FeedbackRepository(db_path=temp_db_path)
    calc = MetricsCalculator(repository=repo)
    metrics = calc.compute_metrics("comp_empty")

    # With 0 logged decisions, rates must be None (N/A) rather than 0.0 (which falsely implies 0% acceptance)
    assert metrics.total_scheduled_meals == 0
    assert metrics.admin_acceptance_rate is None
    assert metrics.admin_override_rate is None
    assert metrics.average_employee_review_score is None
    assert metrics.repetition_rate is None


def test_admin_decision_idempotency_by_company_and_date(temp_db_path, sample_company):
    repo = FeedbackRepository(db_path=temp_db_path)
    cid = sample_company.company_id
    date = "2026-10-05"

    # Save first decision with ID 'fb_first'
    repo.save_admin_feedback(
        AdminFeedbackRecord(
            feedback_id="fb_first",
            company_id=cid,
            date=date,
            scheduled_place_id="place_1",
            decision=AdminDecision.ACCEPTED,
        )
    )

    # Save second decision for same company and date with different feedback_id 'fb_second'
    repo.save_admin_feedback(
        AdminFeedbackRecord(
            feedback_id="fb_second",
            company_id=cid,
            date=date,
            scheduled_place_id="place_1",
            decision=AdminDecision.REPLACED,
            replacement_place_id="place_2",
            reason_code="cuisine mismatch",
        )
    )

    # Only one logical Admin decision must remain for that company and date!
    records = repo.get_admin_feedback(cid)
    assert len(records) == 1
    assert records[0].feedback_id == "fb_second"
    assert records[0].decision == AdminDecision.REPLACED
    assert records[0].replacement_place_id == "place_2"


def test_sqlite_migration_from_legacy_schema(temp_db_path):
    import sqlite3

    # Create legacy schema without UNIQUE(company_id, date)
    conn = sqlite3.connect(temp_db_path)
    conn.execute(
        """
        CREATE TABLE admin_feedback (
            feedback_id TEXT PRIMARY KEY,
            company_id TEXT NOT NULL,
            date TEXT NOT NULL,
            scheduled_place_id TEXT NOT NULL,
            decision TEXT NOT NULL,
            replacement_place_id TEXT,
            reason_code TEXT,
            notes TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE employee_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            feedback_id TEXT,
            company_id TEXT NOT NULL,
            date TEXT NOT NULL,
            place_id TEXT NOT NULL,
            participation_rate REAL NOT NULL,
            average_rating REAL NOT NULL,
            dietary_satisfaction REAL NOT NULL,
            repeat_request INTEGER NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    # Insert duplicate records in both tables
    conn.execute(
        "INSERT INTO admin_feedback (feedback_id, company_id, date, scheduled_place_id, decision) VALUES (?, ?, ?, ?, ?)",
        ("fb_old_1", "comp_test", "2026-10-05", "place_a", "accepted"),
    )
    conn.execute(
        "INSERT INTO admin_feedback (feedback_id, company_id, date, scheduled_place_id, decision) VALUES (?, ?, ?, ?, ?)",
        ("fb_old_2", "comp_test", "2026-10-05", "place_b", "replaced"),
    )

    conn.execute(
        "INSERT INTO employee_feedback (feedback_id, company_id, date, place_id, participation_rate, average_rating, dietary_satisfaction, repeat_request) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("ef_1", "comp_test", "2026-10-05", "place_a", 0.7, 4.0, 0.8, 1),
    )
    conn.execute(
        "INSERT INTO employee_feedback (feedback_id, company_id, date, place_id, participation_rate, average_rating, dietary_satisfaction, repeat_request) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("ef_2", "comp_test", "2026-10-05", "place_b", 0.8, 4.5, 0.9, 1),
    )
    conn.commit()
    conn.close()

    # Initialize repository on legacy database - triggers migration
    repo = FeedbackRepository(db_path=temp_db_path)

    # Verify deduplication succeeded
    admin_records = repo.get_admin_feedback("comp_test")
    assert len(admin_records) == 1
    assert admin_records[0].feedback_id == "fb_old_2"

    emp_records = repo.get_employee_feedback("comp_test")
    assert len(emp_records) == 1
    assert emp_records[0].place_id == "place_b"

    # Verify subsequent upserts work seamlessly
    repo.save_admin_feedback(
        AdminFeedbackRecord(
            feedback_id="fb_new_3",
            company_id="comp_test",
            date="2026-10-05",
            scheduled_place_id="place_c",
            decision=AdminDecision.REJECTED,
        )
    )
    admin_after = repo.get_admin_feedback("comp_test")
    assert len(admin_after) == 1
    assert admin_after[0].decision == AdminDecision.REJECTED

    repo.save_employee_feedback(
        EmployeeFeedbackSignal(
            company_id="comp_test",
            date="2026-10-05",
            place_id="place_c",
            participation_rate=0.9,
            average_rating=5.0,
            dietary_satisfaction=1.0,
            repeat_request=True,
        )
    )
    emp_after = repo.get_employee_feedback("comp_test")
    assert len(emp_after) == 1
    assert emp_after[0].average_rating == 5.0


def test_synthetic_feedback_generator_handles_missing_rating(sample_company):
    gen = SyntheticFeedbackGenerator(seed=42)
    unrated_candidate = RestaurantCandidate(
        place_id="place_unrated_01",
        name="Unrated Candidate",
        cuisine="Mediterranean",
        rating=None,
        user_ratings_count=None,
        historical_review_score=4.1,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        dietary_tags=["Vegetarian"],
        is_open_for_delivery=True,
    )

    signal = gen.generate_employee_signal(
        candidate=unrated_candidate,
        company=sample_company,
        date="2026-10-05",
    )
    assert 1.0 <= signal.average_rating <= 5.0
    assert 0.0 <= signal.participation_rate <= 1.0


def test_isolated_session_db_paths_prevent_cross_session_contamination(monkeypatch, tmp_path):
    monkeypatch.delenv("MEAL_SCHEDULER_DB_PATH", raising=False)

    path_a = create_isolated_session_db_path()
    path_b = create_isolated_session_db_path()
    assert path_a != path_b

    repo_a = FeedbackRepository(db_path=path_a)
    repo_b = FeedbackRepository(db_path=path_b)
    repo_a.save_admin_feedback(
        AdminFeedbackRecord(
            feedback_id="fb_sess_a",
            company_id="comp_demo_01",
            date="2026-10-05",
            scheduled_place_id="place_bullcity_kitchen_01",
            decision=AdminDecision.ACCEPTED,
            notes="Session A private note",
        )
    )
    assert len(repo_a.get_admin_feedback("comp_demo_01")) == 1
    assert repo_b.get_admin_feedback("comp_demo_01") == []

    custom_db = str(tmp_path / "custom.db")
    monkeypatch.setenv("MEAL_SCHEDULER_DB_PATH", custom_db)
    assert create_isolated_session_db_path() == custom_db
    assert FeedbackRepository().db_path == custom_db
