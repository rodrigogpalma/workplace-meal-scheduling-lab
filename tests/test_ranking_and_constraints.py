import pytest
from src.domain.models import CompanyProfile, RestaurantCandidate
from src.scheduling.constraints import ConstraintFilter
from src.ranking.engine import RankingEngine, RankingWeights
from src.explanations.builder import ExplanationBuilder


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


def test_constraint_filter_excludes_failing_candidates(sample_company):
    filter_engine = ConstraintFilter()

    passing_candidate = RestaurantCandidate(
        place_id="c_pass",
        name="Bull City Kitchen",
        cuisine="Mediterranean",
        rating=4.6,
        user_ratings_count=300,
        price_level=2,
        latitude=35.986,
        longitude=-78.906,
        distance_km=1.2,
        dietary_tags=["Vegetarian", "Vegan"],
        is_open_for_delivery=True,
    )

    far_candidate = RestaurantCandidate(
        place_id="c_far",
        name="Distant Diner",
        cuisine="American",
        rating=4.5,
        user_ratings_count=200,
        price_level=2,
        latitude=35.800,
        longitude=-78.800,
        distance_km=18.5,
        dietary_tags=[],
        is_open_for_delivery=True,
    )

    low_rating_candidate = RestaurantCandidate(
        place_id="c_low_rating",
        name="Greasy Spoon",
        cuisine="American",
        rating=3.2,
        user_ratings_count=120,
        price_level=1,
        latitude=35.989,
        longitude=-78.903,
        distance_km=0.5,
        dietary_tags=[],
        is_open_for_delivery=True,
    )

    expensive_candidate = RestaurantCandidate(
        place_id="c_exp",
        name="Luxury Caviar Room",
        cuisine="French",
        rating=4.8,
        user_ratings_count=100,
        price_level=4,
        latitude=35.980,
        longitude=-78.905,
        distance_km=1.0,
        dietary_tags=[],
        is_open_for_delivery=True,
    )

    closed_candidate = RestaurantCandidate(
        place_id="c_closed",
        name="Closed Cafe",
        cuisine="Salads",
        rating=4.6,
        user_ratings_count=150,
        price_level=2,
        latitude=35.980,
        longitude=-78.905,
        distance_km=1.0,
        dietary_tags=[],
        is_open_for_delivery=False,
    )

    candidates = [passing_candidate, far_candidate, low_rating_candidate, expensive_candidate, closed_candidate]
    passed, excluded = filter_engine.filter_candidates(candidates, sample_company)

    assert len(passed) == 1
    assert passed[0].place_id == "c_pass"
    assert len(excluded) == 4

    reasons_by_id = {res.candidate.place_id: res.rejection_reasons for res in excluded}
    assert any("distance" in r.lower() for r in reasons_by_id["c_far"])
    assert any("rating" in r.lower() for r in reasons_by_id["c_low_rating"])
    assert any("price" in r.lower() or "budget" in r.lower() for r in reasons_by_id["c_exp"])
    assert any("closed" in r.lower() or "availability" in r.lower() for r in reasons_by_id["c_closed"])


def test_ranking_engine_computes_transparent_component_scores(sample_company):
    engine = RankingEngine(weights=RankingWeights())

    c1 = RestaurantCandidate(
        place_id="c1",
        name="Prime Kitchen",
        cuisine="Mediterranean",
        rating=4.8,
        user_ratings_count=500,
        price_level=2,
        latitude=35.986,
        longitude=-78.906,
        distance_km=1.0,
        dietary_tags=["Vegetarian", "Vegan", "Gluten-Free"],
        is_open_for_delivery=True,
    )

    c2 = RestaurantCandidate(
        place_id="c2",
        name="Farther Generic Cafe",
        cuisine="Sandwiches",
        rating=4.0,
        user_ratings_count=60,
        price_level=3,
        latitude=35.940,
        longitude=-78.940,
        distance_km=6.0,
        dietary_tags=[],
        is_open_for_delivery=True,
    )

    scored = engine.rank_candidates([c1, c2], sample_company)
    assert len(scored) == 2
    assert scored[0].candidate.place_id == "c1"
    assert scored[0].score > scored[1].score

    # Check transparency of component scores
    for sc in scored:
        assert "distance_fit" in sc.components
        assert "rating_quality" in sc.components
        assert "rating_confidence" in sc.components
        assert "cuisine_preference_fit" in sc.components
        assert "dietary_coverage" in sc.components
        assert "price_fit" in sc.components
        assert 0.0 <= sc.score <= 1.0


def test_explanation_builder_generates_structured_evidence(sample_company):
    engine = RankingEngine()
    builder = ExplanationBuilder()

    candidate = RestaurantCandidate(
        place_id="c_top",
        name="Taqueria El Barrio",
        cuisine="Mexican",
        rating=4.7,
        user_ratings_count=610,
        price_level=2,
        latitude=35.979,
        longitude=-78.926,
        distance_km=2.1,
        dietary_tags=["Vegetarian", "Gluten-Free"],
        is_open_for_delivery=True,
    )

    scored = engine.score_candidate(candidate, sample_company)
    explanation = builder.build_recommendation_explanation(scored, sample_company)

    assert "Mexican" in explanation
    assert "4.7" in explanation
    assert "2.1 km" in explanation
    assert "Vegetarian" in explanation or "dietary" in explanation.lower()


def test_ranking_engine_normalizes_positive_weights_and_avoids_saturation(sample_company):
    # Setup weights that sum to 2.5 (greatly exceeding 1.0)
    oversaturated_weights = RankingWeights(
        distance_fit=0.5,
        rating_quality=0.5,
        rating_confidence=0.3,
        price_fit=0.4,
        cuisine_preference_fit=0.4,
        dietary_coverage=0.4,
        historical_acceptance=0.3,
        diversity_bonus=0.2,
        repetition_penalty=0.25,
    )
    engine = RankingEngine(weights=oversaturated_weights)

    # Perfect candidate where all features are ~1.0
    perfect_candidate = RestaurantCandidate(
        place_id="c_perfect",
        name="Perfect Spot",
        cuisine="Mediterranean",
        rating=5.0,
        user_ratings_count=1000,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=0.0,
        dietary_tags=["Vegetarian", "Vegan", "Gluten-Free"],
        is_open_for_delivery=True,
    )

    scored = engine.score_candidate(perfect_candidate, sample_company)
    # Even with oversaturated raw weights, normalized positive score must be exactly <= 1.0
    assert scored.score <= 1.0001
    assert scored.score >= 0.95

    # Now verify repetition penalty explicitly subtracts from the normalized score
    scored_repeated = engine.score_candidate(
        perfect_candidate,
        sample_company,
        recently_scheduled_place_ids=["c_perfect"],
    )
    # repetition penalty is 0.25, so score should drop by exactly 0.25
    expected_repeated_score = round(scored.score - 0.25, 4)
    assert abs(scored_repeated.score - expected_repeated_score) < 0.01


def test_constraint_filter_delivery_status_semantics(sample_company):
    # Candidate with unverified delivery (like Google Places)
    unverified_candidate = RestaurantCandidate(
        place_id="c_unverified",
        name="Unverified Taqueria",
        cuisine="Mexican",
        rating=4.5,
        user_ratings_count=100,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        dietary_tags=[],
        venue_operational_status="operational",
        delivery_status="unverified",
        is_open_for_delivery=False,
    )

    # Closed venue
    closed_candidate = RestaurantCandidate(
        place_id="c_closed",
        name="Permanently Closed Cafe",
        cuisine="Mexican",
        rating=4.5,
        user_ratings_count=100,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        dietary_tags=[],
        venue_operational_status="closed",
        delivery_status="closed",
        is_open_for_delivery=False,
    )

    # 1. Prototype default: allow_unverified_delivery=True
    filter_default = ConstraintFilter(allow_unverified_delivery=True)
    res_unverified = filter_default.evaluate_candidate(unverified_candidate, sample_company)
    assert res_unverified.passed is True

    res_closed = filter_default.evaluate_candidate(closed_candidate, sample_company)
    assert res_closed.passed is False
    assert any("closed" in r.lower() or "non-operational" in r.lower() for r in res_closed.rejection_reasons)

    # 2. Strict policy: allow_unverified_delivery=False
    filter_strict = ConstraintFilter(allow_unverified_delivery=False)
    res_unverified_strict = filter_strict.evaluate_candidate(unverified_candidate, sample_company)
    assert res_unverified_strict.passed is False
    assert any("unverified" in r.lower() for r in res_unverified_strict.rejection_reasons)

    # 3. Synthetic unavailable candidate rejection
    synth_unavailable = RestaurantCandidate(
        place_id="c_synth_unavail",
        name="Unavailable Synthetic Spot",
        cuisine="Salads",
        rating=4.5,
        user_ratings_count=100,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        dietary_tags=[],
        venue_operational_status="operational",
        delivery_status="synthetic_unavailable",
        is_open_for_delivery=False,
    )
    res_synth_unavail = filter_default.evaluate_candidate(synth_unavailable, sample_company)
    assert res_synth_unavail.passed is False
    assert any("closed or unavailable" in r.lower() for r in res_synth_unavail.rejection_reasons)


def test_ranking_engine_raises_on_non_positive_total_weights():
    zero_weights = RankingWeights(
        distance_fit=0.0,
        rating_quality=0.0,
        rating_confidence=0.0,
        price_fit=0.0,
        cuisine_preference_fit=0.0,
        dietary_coverage=0.0,
        historical_acceptance=0.0,
        diversity_bonus=0.0,
        repetition_penalty=0.20,
    )
    with pytest.raises(ValueError, match="Total positive ranking weight must be positive"):
        zero_weights.normalized_positive_weights()


def test_ranking_engine_tie_breaker_by_place_id(sample_company):
    engine = RankingEngine()

    cand_z = RestaurantCandidate(
        place_id="place_z",
        name="Restaurant Z",
        cuisine="Mexican",
        rating=4.5,
        user_ratings_count=200,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        dietary_tags=[],
        is_open_for_delivery=True,
    )

    cand_a = RestaurantCandidate(
        place_id="place_a",
        name="Restaurant A",
        cuisine="Mexican",
        rating=4.5,
        user_ratings_count=200,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        dietary_tags=[],
        is_open_for_delivery=True,
    )

    # Input in order [cand_z, cand_a]
    ranked = engine.rank_candidates([cand_z, cand_a], sample_company)
    assert len(ranked) == 2
    # Since scores, ratings, and counts are identical, place_id "place_a" must rank before "place_z"
    assert ranked[0].candidate.place_id == "place_a"
    assert ranked[1].candidate.place_id == "place_z"
    assert ranked[0].rank == 1
    assert ranked[1].rank == 2


def test_explanation_builder_provenance_awareness(sample_company):
    from src.explanations.builder import ExplanationBuilder
    from src.ranking.engine import RankingEngine

    engine = RankingEngine()
    builder = ExplanationBuilder()

    # 1. Synthetic Fixture Candidate
    fixture_cand = RestaurantCandidate(
        place_id="c_fixture",
        name="Fixture Cafe",
        cuisine="Mexican",
        rating=4.8,
        user_ratings_count=120,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.5,
        source="fixture",
        is_open_for_delivery=True,
    )
    scored_fix = engine.score_candidate(fixture_cand, sample_company)
    fix_exp = builder.build_recommendation_explanation(scored_fix, sample_company)

    # Must use synthetic/modeled wording, NOT public reviews
    assert "synthetic reviews" in fix_exp
    assert "Modeled rating signal" in fix_exp
    assert "public reviews" not in fix_exp

    # 2. Live Google Places Candidate with observed values
    live_cand = RestaurantCandidate(
        place_id="c_live",
        name="Live Taqueria",
        cuisine="Mexican",
        rating=4.8,
        user_ratings_count=120,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.5,
        source="google_places",
        is_open_for_delivery=True,
    )
    scored_live = engine.score_candidate(live_cand, sample_company)
    live_exp = builder.build_recommendation_explanation(scored_live, sample_company)

    # May use public reviews for actually observed Google data
    assert "public reviews" in live_exp
    assert "Observed customer rating" in live_exp

    # 3. Live Google Places Candidate with missing ratings
    unrated_live = RestaurantCandidate(
        place_id="c_unrated",
        name="Unrated Live Bistro",
        cuisine="Mexican",
        rating=None,
        user_ratings_count=None,
        price_level=None,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.5,
        source="google_places",
        is_open_for_delivery=True,
    )
    scored_unrated = engine.score_candidate(unrated_live, sample_company)
    unrated_exp = builder.build_recommendation_explanation(scored_unrated, sample_company)
    assert "unavailable" in unrated_exp.lower()


def test_constraint_filter_handles_missing_fields_safely(sample_company):
    filter_obj = ConstraintFilter()

    # Candidate with rating=None
    unrated_cand = RestaurantCandidate(
        place_id="c_no_rating",
        name="No Rating Bistro",
        cuisine="Mexican",
        rating=None,
        user_ratings_count=100,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        is_open_for_delivery=True,
    )
    res_rating = filter_obj.evaluate_candidate(unrated_cand, sample_company)
    assert res_rating.passed is False
    assert any("Rating is unavailable" in r for r in res_rating.rejection_reasons)

    # Candidate with user_ratings_count=None
    no_reviews_cand = RestaurantCandidate(
        place_id="c_no_reviews",
        name="No Reviews Bistro",
        cuisine="Mexican",
        rating=4.5,
        user_ratings_count=None,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        is_open_for_delivery=True,
    )
    res_reviews = filter_obj.evaluate_candidate(no_reviews_cand, sample_company)
    assert res_reviews.passed is False
    assert any("Rating count is unavailable" in r for r in res_reviews.rejection_reasons)

    # Candidate with price_level=None (passes budget filter as price is unobserved)
    no_price_cand = RestaurantCandidate(
        place_id="c_no_price",
        name="No Price Bistro",
        cuisine="Mexican",
        rating=4.5,
        user_ratings_count=100,
        price_level=None,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        is_open_for_delivery=True,
    )
    res_price = filter_obj.evaluate_candidate(no_price_cand, sample_company)
    assert res_price.passed is True


def test_ranking_engine_handles_missing_ratings_without_type_error(sample_company):
    engine = RankingEngine()

    rated_cand = RestaurantCandidate(
        place_id="place_rated",
        name="Rated Bistro",
        cuisine="Mediterranean",
        rating=4.5,
        user_ratings_count=200,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        is_open_for_delivery=True,
    )
    unrated_cand = RestaurantCandidate(
        place_id="place_unrated",
        name="Unrated Bistro",
        cuisine="Mediterranean",
        rating=None,
        user_ratings_count=None,
        price_level=2,
        latitude=35.9940,
        longitude=-78.8986,
        distance_km=1.0,
        is_open_for_delivery=True,
    )

    ranked = engine.rank_candidates([unrated_cand, rated_cand], sample_company)
    assert len(ranked) == 2
    assert ranked[0].candidate.place_id == "place_rated"
    assert ranked[1].candidate.place_id == "place_unrated"
