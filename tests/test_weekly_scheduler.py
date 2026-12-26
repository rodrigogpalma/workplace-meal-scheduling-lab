import pytest
from src.domain.models import CompanyProfile, WeeklySchedule, ScheduledDay
from src.providers.fixture_provider import FixtureRestaurantProvider
from src.scheduling.scheduler import WeeklyScheduler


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
        cuisine_preferences=["Mediterranean", "Asian", "Mexican", "Italian", "Salads"],
        dietary_targets=["Vegetarian", "Vegan", "Gluten-Free"],
        max_distance_km=8.0,
        repetition_window_days=14,
        min_rating=4.0,
        min_user_ratings_count=50,
    )


def test_weekly_scheduler_generates_five_day_rotation(sample_company):
    provider = FixtureRestaurantProvider()
    candidates = provider.get_candidates(sample_company)

    scheduler = WeeklyScheduler()
    schedule = scheduler.generate_weekly_schedule(
        company=sample_company,
        candidates=candidates,
        start_date="2026-10-05",  # Monday
    )

    assert isinstance(schedule, WeeklySchedule)
    assert len(schedule.days) == 5

    scheduled_place_ids = []
    scheduled_cuisines = []

    for day in schedule.days:
        assert isinstance(day, ScheduledDay)
        assert day.recommended is not None
        assert len(day.alternatives) == 3
        # Ensure alternatives are distinct from recommended and each other
        alt_ids = [alt.candidate.place_id for alt in day.alternatives]
        assert day.recommended.candidate.place_id not in alt_ids
        assert len(set(alt_ids)) == 3
        # Excluded summary counts
        assert day.total_candidates_considered > 0
        assert day.total_excluded > 0
        assert day.recommended.explanation != ""

        scheduled_place_ids.append(day.recommended.candidate.place_id)
        scheduled_cuisines.append(day.recommended.candidate.cuisine)

    # In a 5-day rotation with diverse candidates, no restaurant should be repeated in the same week
    assert len(set(scheduled_place_ids)) == 5
    # High cuisine diversity: at least 4 distinct cuisines across 5 days
    assert len(set(scheduled_cuisines)) >= 4
    assert schedule.diversity_score >= 0.8
    assert hasattr(schedule, "repetition_rate")
    assert schedule.repetition_rate == round(1.0 - schedule.diversity_score, 4)
    assert schedule.average_score > 0.0


def test_weekly_scheduler_avoids_consecutive_same_cuisine(sample_company):
    provider = FixtureRestaurantProvider()
    candidates = provider.get_candidates(sample_company)

    scheduler = WeeklyScheduler()
    schedule = scheduler.generate_weekly_schedule(
        company=sample_company,
        candidates=candidates,
        start_date="2026-10-05",
    )

    cuisines = [day.recommended.candidate.cuisine for day in schedule.days]
    for i in range(len(cuisines) - 1):
        assert cuisines[i] != cuisines[i + 1], f"Consecutive cuisine repeat found: {cuisines[i]} on consecutive days"


def test_weekly_scheduler_raises_on_zero_feasible_candidates(sample_company):
    from src.scheduling.scheduler import NoFeasibleCandidatesError

    scheduler = WeeklyScheduler()
    # No candidates provided
    with pytest.raises(NoFeasibleCandidatesError, match="No candidates satisfied company operational constraints"):
        scheduler.generate_weekly_schedule(
            company=sample_company,
            candidates=[],
            start_date="2026-10-05",
        )


def test_weekly_scheduler_handles_limited_feasible_candidates(sample_company):
    from src.domain.models import RestaurantCandidate

    def make_cand(pid: str, name: str, cuisine: str) -> RestaurantCandidate:
        return RestaurantCandidate(
            place_id=pid,
            name=name,
            cuisine=cuisine,
            rating=4.5,
            user_ratings_count=100,
            price_level=2,
            latitude=sample_company.office_lat,
            longitude=sample_company.office_lng,
            distance_km=1.0,
            dietary_tags=[],
            is_open_for_delivery=True,
        )

    scheduler = WeeklyScheduler()

    # 1 feasible candidate: 1 recommendation, 0 alternatives
    c1 = [make_cand("p1", "Place 1", "Mexican")]
    sched_1 = scheduler.generate_weekly_schedule(sample_company, c1, start_date="2026-10-05")
    assert len(sched_1.days) == 5
    assert sched_1.diversity_score == 0.2
    assert sched_1.repetition_rate == 0.8
    for day in sched_1.days:
        assert day.recommended.candidate.place_id == "p1"
        assert len(day.alternatives) == 0  # Truthful 0 alternatives!

    # 2 feasible candidates: 1 recommendation, 1 alternative
    c2 = [make_cand("p1", "Place 1", "Mexican"), make_cand("p2", "Place 2", "Asian")]
    sched_2 = scheduler.generate_weekly_schedule(sample_company, c2, start_date="2026-10-05")
    assert len(sched_2.days) == 5
    for day in sched_2.days:
        assert len(day.alternatives) == 1  # Truthful 1 alternative!

    # 3 feasible candidates: 1 recommendation, 2 alternatives
    c3 = [make_cand("p1", "Place 1", "Mexican"), make_cand("p2", "Place 2", "Asian"), make_cand("p3", "Place 3", "Italian")]
    sched_3 = scheduler.generate_weekly_schedule(sample_company, c3, start_date="2026-10-05")
    assert len(sched_3.days) == 5
    for day in sched_3.days:
        assert len(day.alternatives) == 2  # Truthful 2 alternatives!


def test_weekly_scheduler_matches_configured_weekdays_mon_wed_fri(sample_company):
    provider = FixtureRestaurantProvider()
    candidates = provider.get_candidates(sample_company)

    sample_company.delivery_days = ["Monday", "Wednesday", "Friday"]
    scheduler = WeeklyScheduler()
    schedule = scheduler.generate_weekly_schedule(
        company=sample_company,
        candidates=candidates,
        start_date="2026-10-05",  # 2026-10-05 is a Monday
    )

    assert len(schedule.days) == 3
    # Check exact date correspondence
    assert schedule.days[0].day_of_week == "Monday"
    assert schedule.days[0].date == "2026-10-05"
    assert schedule.days[1].day_of_week == "Wednesday"
    assert schedule.days[1].date == "2026-10-07"
    assert schedule.days[2].day_of_week == "Friday"
    assert schedule.days[2].date == "2026-10-09"


def test_weekly_scheduler_matches_non_consecutive_tue_thu(sample_company):
    provider = FixtureRestaurantProvider()
    candidates = provider.get_candidates(sample_company)

    sample_company.delivery_days = ["Tuesday", "Thursday"]
    scheduler = WeeklyScheduler()
    schedule = scheduler.generate_weekly_schedule(
        company=sample_company,
        candidates=candidates,
        start_date="2026-10-05",  # Monday start
    )

    assert len(schedule.days) == 2
    assert schedule.days[0].day_of_week == "Tuesday"
    assert schedule.days[0].date == "2026-10-06"
    assert schedule.days[1].day_of_week == "Thursday"
    assert schedule.days[1].date == "2026-10-08"


def test_weekly_scheduler_handles_weekend_and_boundary_wrap(sample_company):
    provider = FixtureRestaurantProvider()
    candidates = provider.get_candidates(sample_company)

    sample_company.delivery_days = ["Friday", "Monday"]
    scheduler = WeeklyScheduler()
    schedule = scheduler.generate_weekly_schedule(
        company=sample_company,
        candidates=candidates,
        start_date="2026-10-09",  # Friday start
    )

    assert len(schedule.days) == 2
    assert schedule.days[0].day_of_week == "Friday"
    assert schedule.days[0].date == "2026-10-09"
    assert schedule.days[1].day_of_week == "Monday"
    assert schedule.days[1].date == "2026-10-12"
