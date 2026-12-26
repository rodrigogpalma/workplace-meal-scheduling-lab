import os
import pytest
from unittest.mock import MagicMock, patch
from src.domain.models import CompanyProfile, RestaurantCandidate
from src.providers.google_places import GooglePlacesRestaurantProvider
from src.classification.adapter import TypeSafeClassifierAdapter, RuleBasedFallbackClassifier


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
        cuisine_preferences=["Mediterranean", "Mexican"],
        dietary_targets=["Vegetarian"],
        max_distance_km=8.0,
        repetition_window_days=14,
        min_rating=4.0,
        min_user_ratings_count=50,
    )


def test_google_places_provider_falls_back_when_no_api_key(sample_company):
    # With no key, should cleanly degrade to fixture provider without crashing
    provider = GooglePlacesRestaurantProvider(api_key=None)
    candidates = provider.get_candidates(sample_company)

    assert len(candidates) > 0
    assert candidates[0].source == "fixture"


def test_google_places_provider_maps_api_response_correctly(sample_company):
    mock_response = {
        "places": [
            {
                "id": "google_place_123",
                "displayName": {"text": "Live Durham Taqueria", "languageCode": "en"},
                "primaryType": "mexican_restaurant",
                "types": ["mexican_restaurant", "restaurant", "food"],
                "rating": 4.6,
                "userRatingCount": 450,
                "priceLevel": "PRICE_LEVEL_MODERATE",
                "location": {
                    "latitude": 35.9890,
                    "longitude": -78.9050,
                },
                "businessStatus": "OPERATIONAL",
            }
        ]
    }

    with patch("httpx.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, json=lambda: mock_response)

        provider = GooglePlacesRestaurantProvider(api_key="mock_secret_key_123")
        candidates = provider.get_candidates(sample_company)

        assert mock_post.call_count == 1
        call_args, call_kwargs = mock_post.call_args
        assert call_args[0] == "https://places.googleapis.com/v1/places:searchNearby"
        assert call_kwargs["headers"]["X-Goog-Api-Key"] == "mock_secret_key_123"
        assert "places.id,places.displayName" in call_kwargs["headers"]["X-Goog-FieldMask"]
        assert call_kwargs["json"]["includedTypes"] == ["restaurant"]
        assert "locationRestriction" in call_kwargs["json"]

        assert len(candidates) == 1
        c = candidates[0]
        assert c.place_id == "google_place_123"
        assert c.name == "Live Durham Taqueria"
        assert c.cuisine == "Mexican"
        assert c.price_level == 2
        assert c.rating == 4.6
        assert c.user_ratings_count == 450
        assert c.source == "google_places"
        # Semantic integrity: operational status maps to operational venue, but delivery status is unverified
        assert c.venue_operational_status == "operational"
        assert c.delivery_status == "unverified"
        assert c.is_open_for_delivery is False
        assert c.distance_km >= 0.0


def test_google_places_provider_delegates_cuisine_normalization_to_classifier(sample_company):
    mock_response = {
        "places": [
            {
                "id": "gp_cls_1",
                "displayName": {"text": "Olive Gardenia", "languageCode": "en"},
                "primaryType": "middle_eastern_restaurant",
                "types": ["middle_eastern_restaurant", "restaurant"],
                "rating": 4.5,
                "userRatingCount": 200,
                "priceLevel": "PRICE_LEVEL_INEXPENSIVE",
                "location": {"latitude": 35.9940, "longitude": -78.8986},
                "businessStatus": "OPERATIONAL",
            }
        ]
    }
    spy_classifier = MagicMock()
    spy_classifier.normalize_cuisine.return_value = "Mediterranean"

    with patch("httpx.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, json=lambda: mock_response)
        provider = GooglePlacesRestaurantProvider(
            api_key="mock_key", classifier=spy_classifier
        )
        candidates = provider.get_candidates(sample_company)

    assert spy_classifier.normalize_cuisine.call_count == 1
    assert candidates[0].cuisine == "Mediterranean"
    assert candidates[0].price_level == 1


def test_google_places_provider_degrades_on_network_failure(sample_company):
    with patch("httpx.post", side_effect=Exception("Connection timed out")):
        provider = GooglePlacesRestaurantProvider(api_key="mock_secret_key_123")
        candidates = provider.get_candidates(sample_company)

        # Successfully degraded to fixture candidates
        assert len(candidates) > 0
        assert candidates[0].source == "fixture"


def test_rule_based_fallback_classifier():
    classifier = RuleBasedFallbackClassifier()

    # Cuisine normalization
    cuisine = classifier.normalize_cuisine(["mexican_restaurant", "food", "establishment"])
    assert cuisine == "Mexican"

    cuisine_asian = classifier.normalize_cuisine(["sushi_bar", "japanese_restaurant"])
    assert cuisine_asian == "Asian"

    cuisine_med = classifier.normalize_cuisine(["middle_eastern_restaurant"])
    assert cuisine_med == "Mediterranean"

    cuisine_salad = classifier.normalize_cuisine(["health_food_restaurant"])
    assert cuisine_salad == "Salads"

    # Dietary suitability
    dietary = classifier.classify_dietary_suitability("We serve plant-based vegan bowls and gluten-free salads")
    assert "Vegan" in dietary
    assert "Gluten-Free" in dietary

    # Override reason
    reason = classifier.classify_override_reason("The team found the previous delivery arrived cold and 40 minutes late")
    assert reason == "operational concern"


def test_typesafe_adapter_never_claims_live_without_actual_api_calls():
    # Without key
    adapter_no_key = TypeSafeClassifierAdapter(api_key=None)
    assert adapter_no_key.is_live is False
    assert adapter_no_key.has_credentials is False

    # With key provided, still reports is_live=False because live network integration is stubbed
    adapter_with_key = TypeSafeClassifierAdapter(api_key="ts_test_key_123")
    assert adapter_with_key.is_live is False
    assert adapter_with_key.has_credentials is True

    # Fallback classification still functions correctly
    cuisine = adapter_with_key.normalize_cuisine(["italian_restaurant", "pizza_restaurant"])
    assert cuisine == "Italian"


def test_google_places_missing_metadata_preserves_none_and_provenance(sample_company):
    mock_response = {
        "places": [
            {
                "id": "google_place_unrated",
                "displayName": {"text": "Unrated New Bistro", "languageCode": "en"},
                "types": ["restaurant", "food"],
                # rating and userRatingCount omitted; priceLevel unspecified
                "priceLevel": "PRICE_LEVEL_UNSPECIFIED",
                "location": {
                    "latitude": 35.9890,
                    "longitude": -78.9050,
                },
                "businessStatus": "OPERATIONAL",
            }
        ]
    }

    with patch("httpx.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, json=lambda: mock_response)

        provider = GooglePlacesRestaurantProvider(api_key="mock_secret_key_123")
        candidates = provider.get_candidates(sample_company)

        assert len(candidates) == 1
        c = candidates[0]
        # Missing values must remain None without fabricating 4.0, 50, or 2
        assert c.rating is None
        assert c.user_ratings_count is None
        assert c.price_level is None

        # Provenance must be tagged accurately to google_places_api
        assert c.source == "google_places"
        assert c.identity_source == "google_places_api"
        assert c.public_metadata_source == "google_places_api"
        assert c.operational_attributes_source == "synthetic_prototype_assumption"
        assert c.delivery_status == "unverified"
        assert c.venue_operational_status == "operational"


def test_google_places_error_logging_never_emits_api_key(sample_company, caplog):
    import logging

    fake_key = "AIzaSySecretFakeApiKey999"
    error_with_key = Exception(f"HTTP 403 Forbidden for X-Goog-Api-Key={fake_key}")

    with patch("httpx.post", side_effect=error_with_key):
        with caplog.at_level(logging.WARNING):
            provider = GooglePlacesRestaurantProvider(api_key=fake_key)
            candidates = provider.get_candidates(sample_company)

            assert len(candidates) > 0  # Degraded to fixtures
            # Verify the secret key marker is NEVER emitted to logs
            assert fake_key not in caplog.text
            # Verify safe structured error type logging was emitted
            assert "Exception" in caplog.text


def test_google_places_request_budget_counter_and_limit(sample_company):
    mock_response = {
        "places": [
            {
                "id": "gp_1",
                "displayName": {"text": "Bistro 1", "languageCode": "en"},
                "types": ["restaurant"],
                "rating": 4.5,
                "userRatingCount": 120,
                "priceLevel": "PRICE_LEVEL_MODERATE",
                "location": {"latitude": 35.9890, "longitude": -78.9050},
                "businessStatus": "OPERATIONAL",
            }
        ]
    }

    with patch("httpx.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, json=lambda: mock_response)

        provider = GooglePlacesRestaurantProvider(api_key="mock_key", max_requests_per_run=2)
        assert provider.request_count == 0
        assert provider.remaining_requests == 2

        # First request
        cands1 = provider.get_candidates(sample_company)
        assert cands1[0].source == "google_places"
        assert provider.request_count == 1
        assert provider.remaining_requests == 1

        # Second request (hits budget max)
        cands2 = provider.get_candidates(sample_company)
        assert cands2[0].source == "google_places"
        assert provider.request_count == 2
        assert provider.remaining_requests == 0

        # Third request: exceeded limit, cleanly degrades to fixtures
        cands3 = provider.get_candidates(sample_company)
        assert cands3[0].source == "fixture"
        assert provider.request_count == 2


def test_google_places_http_transport_redacts_api_key_in_logs(sample_company, caplog):
    import logging
    import httpx

    fake_key = "AIzaSyFakeTransportKey12345"
    captured = {}
    mock_payload = {
        "places": [
            {
                "id": "gp_log_test_1",
                "displayName": {"text": "Log Test Bistro", "languageCode": "en"},
                "types": ["restaurant"],
                "rating": 4.4,
                "userRatingCount": 110,
                "priceLevel": "PRICE_LEVEL_MODERATE",
                "location": {"latitude": 35.9940, "longitude": -78.8986},
                "businessStatus": "OPERATIONAL",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["api_key_header"] = request.headers.get("X-Goog-Api-Key")
        return httpx.Response(200, json=mock_payload)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with caplog.at_level(logging.DEBUG):
            provider = GooglePlacesRestaurantProvider(api_key=fake_key, http_client=client)
            candidates = provider.get_candidates(sample_company)

    assert len(candidates) == 1
    assert candidates[0].source == "google_places"
    assert captured["method"] == "POST"
    assert "key=" not in captured["url"]
    assert captured["api_key_header"] == fake_key
    assert fake_key not in caplog.text
