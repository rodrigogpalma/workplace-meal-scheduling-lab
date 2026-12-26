import json
import math
import os
from typing import List, Optional

from src.domain.models import CompanyProfile, RestaurantCandidate
from src.providers.base import RestaurantProvider


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle distance between two points on the Earth in kilometers."""
    r = 6371.0  # Earth's radius in km
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return round(r * c, 2)


def load_default_company_profile(profile_path: Optional[str] = None) -> CompanyProfile:
    """Load the default demo CompanyProfile from local JSON fixtures."""
    if profile_path is None:
        base_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "data", "fixtures")
        )
        resolved_path = os.path.join(base_dir, "company_profile.json")
    else:
        resolved_path = profile_path

    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Company profile fixture not found: {resolved_path}")

    with open(resolved_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return CompanyProfile(**data)


class FixtureRestaurantProvider(RestaurantProvider):
    """Loads restaurant candidates from local deterministic JSON fixtures."""

    def __init__(self, fixture_path: Optional[str] = None):
        if fixture_path is None:
            # Default to data/fixtures/restaurants.json relative to repository root
            base_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..", "data", "fixtures")
            )
            self.fixture_path = os.path.join(base_dir, "restaurants.json")
        else:
            self.fixture_path = fixture_path

    def get_candidates(self, company: CompanyProfile) -> List[RestaurantCandidate]:
        if not os.path.exists(self.fixture_path):
            raise FileNotFoundError(f"Fixture file not found: {self.fixture_path}")

        with open(self.fixture_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        candidates: List[RestaurantCandidate] = []
        for item in raw_data:
            lat = item.get("latitude", 0.0)
            lng = item.get("longitude", 0.0)
            dist_km = haversine_distance_km(company.office_lat, company.office_lng, lat, lng)

            is_open = item.get("is_open_for_delivery", True)
            delivery_status = "synthetic_eligible" if is_open else "synthetic_unavailable"

            candidate = RestaurantCandidate(
                place_id=item["place_id"],
                name=item["name"],
                cuisine=item.get("cuisine", "American"),
                rating=float(item.get("rating", 4.0)),
                user_ratings_count=int(item.get("user_ratings_count", 100)),
                price_level=int(item.get("price_level", 2)),
                latitude=lat,
                longitude=lng,
                distance_km=dist_km,
                dietary_tags=item.get("dietary_tags", []),
                is_open_for_delivery=is_open,
                delivery_status=delivery_status,
                source="fixture",
                estimated_prep_time_minutes=item.get("estimated_prep_time_minutes", 30),
                order_minimum_usd=float(item.get("order_minimum_usd", 50.0)),
                cutoff_hours_before=float(item.get("cutoff_hours_before", 2.0)),
                historical_acceptance_rate=float(item.get("historical_acceptance_rate", 0.8)),
                historical_review_score=float(item.get("historical_review_score", 4.3)),
                identity_source=item.get("identity_source", "synthetic_portfolio_fixture"),
                public_metadata_source=item.get("public_metadata_source", "synthetic_fixture"),
                operational_attributes_source=item.get(
                    "operational_attributes_source", "synthetic_portfolio_assumption"
                ),
            )
            candidates.append(candidate)

        return candidates
