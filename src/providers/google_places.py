import logging
import os
import re
from typing import List, Optional
import httpx

from src.classification.adapter import CategoryClassifier, TypeSafeClassifierAdapter
from src.domain.models import CompanyProfile, RestaurantCandidate
from src.providers.base import RestaurantProvider
from src.providers.fixture_provider import FixtureRestaurantProvider, haversine_distance_km

logger = logging.getLogger(__name__)

_SECRET_LOG_RE = re.compile(
    r"(key=|x-goog-api-key[=:]\s*)[^&\s\"']+",
    re.IGNORECASE,
)


class _QueryKeyRedactionFilter(logging.Filter):
    """Defense-in-depth filter redacting API keys from HTTP client log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if "key=" in msg.lower() or "x-goog-api-key" in msg.lower():
            record.msg = _SECRET_LOG_RE.sub(r"\1[REDACTED]", msg)
            record.args = ()
        return True


def _install_http_log_redaction() -> None:
    """Attach the key redaction filter idempotently to httpx and httpcore loggers."""
    for logger_name in ("httpx", "httpcore"):
        target_logger = logging.getLogger(logger_name)
        if not any(isinstance(f, _QueryKeyRedactionFilter) for f in target_logger.filters):
            target_logger.addFilter(_QueryKeyRedactionFilter())


class GooglePlacesRestaurantProvider(RestaurantProvider):
    """Retrieves restaurant candidates from Google Places API (New) with fixture fallback and strict request limits."""

    NEARBY_SEARCH_URL = "https://places.googleapis.com/v1/places:searchNearby"
    FIELD_MASK = (
        "places.id,places.displayName,places.types,places.primaryType,"
        "places.rating,places.userRatingCount,places.priceLevel,"
        "places.location,places.businessStatus"
    )
    PRICE_LEVEL_MAP = {
        "PRICE_LEVEL_FREE": 1,
        "PRICE_LEVEL_INEXPENSIVE": 1,
        "PRICE_LEVEL_MODERATE": 2,
        "PRICE_LEVEL_EXPENSIVE": 3,
        "PRICE_LEVEL_VERY_EXPENSIVE": 4,
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_requests_per_run: int = 5,
        fixture_fallback: Optional[FixtureRestaurantProvider] = None,
        http_client: Optional[httpx.Client] = None,
        classifier: Optional[CategoryClassifier] = None,
    ):
        self.api_key = api_key or os.getenv("GOOGLE_PLACES_API_KEY")
        self.max_requests_per_run = max_requests_per_run
        self.fixture_provider = fixture_fallback or FixtureRestaurantProvider()
        self._http_client = http_client
        self.classifier = classifier or TypeSafeClassifierAdapter()
        self._request_count = 0
        _install_http_log_redaction()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    @property
    def request_count(self) -> int:
        return self._request_count

    @property
    def remaining_requests(self) -> int:
        return max(0, self.max_requests_per_run - self._request_count)

    def get_candidates(self, company: CompanyProfile) -> List[RestaurantCandidate]:
        if not self.is_configured:
            logger.info("Google Places API key not configured. Using deterministic fixture provider.")
            return self.fixture_provider.get_candidates(company)

        if self._request_count >= self.max_requests_per_run:
            logger.warning(
                f"Google Places hard request limit ({self.max_requests_per_run}) reached. Falling back to fixtures."
            )
            return self.fixture_provider.get_candidates(company)

        try:
            self._request_count += 1
            radius_meters = max(1.0, min(50000.0, float(company.max_distance_km) * 1000.0))
            headers = {
                "Content-Type": "application/json",
                "X-Goog-Api-Key": self.api_key,
                "X-Goog-FieldMask": self.FIELD_MASK,
            }
            payload = {
                "includedTypes": ["restaurant"],
                "maxResultCount": 20,
                "locationRestriction": {
                    "circle": {
                        "center": {
                            "latitude": company.office_lat,
                            "longitude": company.office_lng,
                        },
                        "radius": radius_meters,
                    }
                },
            }

            if self._http_client is not None:
                resp = self._http_client.post(
                    self.NEARBY_SEARCH_URL,
                    headers=headers,
                    json=payload,
                    timeout=5.0,
                )
            else:
                resp = httpx.post(
                    self.NEARBY_SEARCH_URL,
                    headers=headers,
                    json=payload,
                    timeout=5.0,
                )

            if resp.status_code != 200:
                logger.warning(
                    "Google Places returned status %s. Falling back to fixtures.",
                    resp.status_code,
                )
                return self.fixture_provider.get_candidates(company)

            data = resp.json()
            places = data.get("places") or []
            if not places:
                logger.warning("Google Places returned no places. Falling back to fixtures.")
                return self.fixture_provider.get_candidates(company)

            candidates: List[RestaurantCandidate] = []
            for item in places:
                loc = item.get("location") or {}
                lat = float(loc.get("latitude", 0.0))
                lng = float(loc.get("longitude", 0.0))
                dist_km = haversine_distance_km(company.office_lat, company.office_lng, lat, lng)

                primary_type = item.get("primaryType")
                raw_types = list(item.get("types") or [])
                if primary_type and primary_type not in raw_types:
                    raw_types.insert(0, primary_type)
                cuisine = self.classifier.normalize_cuisine(raw_types)

                # Semantic integrity: Google Places businessStatus indicates whether the physical venue is OPERATIONAL.
                # It does NOT verify workplace catering or corporate delivery availability.
                is_operational = item.get("businessStatus") == "OPERATIONAL"
                venue_status = "operational" if is_operational else "closed"
                delivery_status = "unverified" if is_operational else "closed"

                raw_rating = item.get("rating")
                rating = float(raw_rating) if raw_rating is not None else None

                raw_reviews = item.get("userRatingCount")
                user_ratings_count = int(raw_reviews) if raw_reviews is not None else None

                raw_price_level = item.get("priceLevel")
                price_level = self.PRICE_LEVEL_MAP.get(raw_price_level) if raw_price_level else None

                display_name = item.get("displayName") or {}
                name = display_name.get("text") if isinstance(display_name, dict) else str(display_name)
                if not name:
                    name = "Unknown Restaurant"

                candidates.append(
                    RestaurantCandidate(
                        place_id=item.get("id", f"gp_{len(candidates)}"),
                        name=name,
                        cuisine=cuisine,
                        rating=rating,
                        user_ratings_count=user_ratings_count,
                        price_level=price_level,
                        latitude=lat,
                        longitude=lng,
                        distance_km=dist_km,
                        dietary_tags=[],  # Public Places API does not provide structured catering dietary tags
                        is_open_for_delivery=False,  # Unverified delivery is NOT confirmed
                        venue_operational_status=venue_status,
                        delivery_status=delivery_status,
                        source="google_places",
                        # Explicit synthetic portfolio attributes (Informational / Unverified by public Google API)
                        estimated_prep_time_minutes=30,
                        order_minimum_usd=50.0,
                        cutoff_hours_before=2.0,
                        historical_acceptance_rate=0.80,
                        historical_review_score=float(rating) if rating is not None else 3.0,
                        # Truthful live provenance indicators
                        identity_source="google_places_api",
                        public_metadata_source="google_places_api",
                        operational_attributes_source="synthetic_prototype_assumption",
                    )
                )

            return candidates

        except Exception as e:
            # Safe structured logging: Never log raw exception strings or headers that could leak API keys
            logger.warning(
                "Google Places request failed with error type: %s. Falling back to fixtures.",
                e.__class__.__name__,
            )
            return self.fixture_provider.get_candidates(company)
