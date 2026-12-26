import os
import pytest
from src.domain.models import CompanyProfile, RestaurantCandidate
from src.providers.fixture_provider import (
    FixtureRestaurantProvider,
    load_default_company_profile,
)


def test_company_profile_creation_and_defaults():
    profile = CompanyProfile(
        company_id="comp_demo_01",
        name="Demo Company",
        office_lat=35.9940,
        office_lng=-78.8986,
        employee_count=75,
        subsidy_per_employee=18.0,
        budget_max_per_meal=25.0,
        delivery_days=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
        delivery_time="12:00",
        cuisine_preferences=["Mediterranean", "Mexican", "Asian", "Italian", "Salads"],
        dietary_targets=["Vegetarian", "Vegan", "Gluten-Free"],
        max_distance_km=8.0,
        repetition_window_days=14,
        min_rating=4.0,
        min_user_ratings_count=50,
    )
    assert profile.company_id == "comp_demo_01"
    assert profile.employee_count == 75
    assert len(profile.delivery_days) == 5
    assert profile.max_distance_km == 8.0


def test_fixture_restaurant_provider_loads_candidates():
    profile = CompanyProfile(
        company_id="comp_demo_01",
        name="Demo Company",
        office_lat=35.9940,
        office_lng=-78.8986,
        employee_count=75,
        subsidy_per_employee=18.0,
        budget_max_per_meal=25.0,
        delivery_days=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
        delivery_time="12:00",
        cuisine_preferences=["Mediterranean", "Mexican", "Asian", "Italian", "Salads"],
        dietary_targets=["Vegetarian", "Vegan", "Gluten-Free"],
        max_distance_km=10.0,
        repetition_window_days=14,
        min_rating=4.0,
        min_user_ratings_count=50,
    )

    provider = FixtureRestaurantProvider()
    candidates = provider.get_candidates(profile)

    assert len(candidates) >= 15
    for c in candidates:
        assert isinstance(c, RestaurantCandidate)
        assert c.place_id.startswith("place_")
        assert c.name
        assert c.cuisine
        assert 1.0 <= c.rating <= 5.0
        assert c.user_ratings_count >= 0
        assert 1 <= c.price_level <= 4
        assert c.distance_km >= 0.0
        assert isinstance(c.dietary_tags, list)
        assert c.source == "fixture"
        assert c.identity_source in ("synthetic_portfolio_fixture", "synthetic_test_case")
        assert c.public_metadata_source in ("synthetic_fixture", "synthetic")
        assert c.operational_attributes_source == "synthetic_portfolio_assumption"


def test_fixture_provider_computes_accurate_distance():
    profile = CompanyProfile(
        company_id="comp_demo_01",
        name="Demo Company",
        office_lat=35.9940,
        office_lng=-78.8986,
        employee_count=50,
        subsidy_per_employee=15.0,
        budget_max_per_meal=20.0,
        delivery_days=["Monday"],
        delivery_time="12:00",
        cuisine_preferences=["Mediterranean"],
        dietary_targets=["Vegetarian"],
        max_distance_km=15.0,
        repetition_window_days=7,
        min_rating=3.5,
        min_user_ratings_count=10,
    )
    provider = FixtureRestaurantProvider()
    candidates = provider.get_candidates(profile)
    # Distance from downtown Durham (35.9940, -78.8986) to nearby Durham venues should be < 6 km
    nearby_candidates = [c for c in candidates if "Bull City" in c.name or "Oak & Grain" in c.name or "Triangle" in c.name]
    assert len(nearby_candidates) > 0
    for c in nearby_candidates:
        assert c.distance_km < 6.0


def test_fixture_restaurant_provider_delivery_statuses():
    profile = CompanyProfile(
        company_id="comp_demo_01",
        name="Demo Company",
        office_lat=35.9940,
        office_lng=-78.8986,
        employee_count=75,
        subsidy_per_employee=18.0,
        budget_max_per_meal=25.0,
        delivery_days=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
        delivery_time="12:00",
        cuisine_preferences=["Mediterranean", "Mexican", "Asian", "Italian", "Salads"],
        dietary_targets=["Vegetarian", "Vegan", "Gluten-Free"],
        max_distance_km=10.0,
        repetition_window_days=14,
        min_rating=4.0,
        min_user_ratings_count=50,
    )
    provider = FixtureRestaurantProvider()
    candidates = provider.get_candidates(profile)
    by_id = {c.place_id: c for c in candidates}

    # Specifically verify the intentionally unavailable fixture candidate
    assert "place_fail_closed_01" in by_id
    unavailable_fixture = by_id["place_fail_closed_01"]
    assert unavailable_fixture.delivery_status == "synthetic_unavailable"
    assert unavailable_fixture.is_open_for_delivery is False

    # Verify normal synthetic fixture candidates are synthetic_eligible
    open_fixtures = [c for c in candidates if c.place_id != "place_fail_closed_01"]
    assert len(open_fixtures) >= 15
    for c in open_fixtures:
        assert c.delivery_status == "synthetic_eligible"
        assert c.is_open_for_delivery is True


def test_company_profile_fixture_json_matches_domain_contract():
    import json

    fixture_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "fixtures", "company_profile.json"
    )
    with open(fixture_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    profile = CompanyProfile(**data)
    assert profile.company_id == "comp_demo_01"
    assert profile.name == "Demo Company"
    assert profile.office_lat == 35.9940
    assert profile.office_lng == -78.8986


def test_load_default_company_profile_reads_fixture_json():
    profile = load_default_company_profile()
    assert isinstance(profile, CompanyProfile)
    assert profile.company_id == "comp_demo_01"
    assert profile.name == "Demo Company"
    assert profile.office_lat == 35.9940
    assert profile.office_lng == -78.8986
    assert profile.employee_count == 85
    assert profile.subsidy_per_employee == 18.0
    assert profile.budget_max_per_meal == 26.0


def test_load_default_company_profile_raises_for_missing_file():
    with pytest.raises(FileNotFoundError):
        load_default_company_profile("/nonexistent/company_profile.json")
