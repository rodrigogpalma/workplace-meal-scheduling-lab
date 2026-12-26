from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class AdminDecision(str, Enum):
    ACCEPTED = "accepted"
    REPLACED = "replaced"
    REJECTED = "rejected"


@dataclass
class CompanyProfile:
    company_id: str
    name: str
    office_lat: float
    office_lng: float
    employee_count: int
    subsidy_per_employee: float
    budget_max_per_meal: float
    delivery_days: List[str]
    delivery_time: str
    cuisine_preferences: List[str]
    dietary_targets: List[str]
    max_distance_km: float
    repetition_window_days: int
    min_rating: float
    min_user_ratings_count: int = 50


@dataclass
class RestaurantCandidate:
    place_id: str
    name: str
    cuisine: str
    rating: Optional[float] = None
    user_ratings_count: Optional[int] = None
    price_level: Optional[int] = None  # 1 (cheap) to 4 (expensive)
    latitude: float = 0.0
    longitude: float = 0.0
    distance_km: float = 0.0
    dietary_tags: List[str] = field(default_factory=list)
    is_open_for_delivery: bool = True
    venue_operational_status: str = "operational"  # "operational" vs "closed"
    delivery_status: str = "synthetic_eligible"  # "synthetic_eligible" (fixture), "unverified" (Google Places), "closed"
    source: str = "fixture"  # "fixture" or "google_places"
    # Labeled synthetic portfolio attributes (Informational / Not actively modeled as hard constraints)
    estimated_prep_time_minutes: int = 30
    order_minimum_usd: float = 50.0
    cutoff_hours_before: float = 2.0
    historical_acceptance_rate: float = 0.80
    historical_review_score: float = 4.2
    # Provenance indicators
    identity_source: str = "synthetic_portfolio_fixture"
    public_metadata_source: str = "synthetic_fixture"
    operational_attributes_source: str = "synthetic_portfolio_assumption"



@dataclass
class ConstraintResult:
    candidate: RestaurantCandidate
    passed: bool
    rejection_reasons: List[str] = field(default_factory=list)


@dataclass
class ScoredCandidate:
    candidate: RestaurantCandidate
    score: float
    components: Dict[str, float]
    rank: int = 0
    explanation: str = ""


@dataclass
class ScheduledDay:
    date: str
    day_of_week: str
    recommended: ScoredCandidate
    alternatives: List[ScoredCandidate]
    total_candidates_considered: int
    total_excluded: int
    exclusion_summary: Dict[str, int] = field(default_factory=dict)


@dataclass
class WeeklySchedule:
    company_id: str
    days: List[ScheduledDay]
    diversity_score: float = 0.0
    average_score: float = 0.0
    repetition_rate: float = 0.0


@dataclass
class AdminFeedbackRecord:
    feedback_id: str
    company_id: str
    date: str
    scheduled_place_id: str
    decision: AdminDecision
    replacement_place_id: Optional[str] = None
    reason_code: Optional[str] = None
    notes: Optional[str] = None
    created_at: str = ""


@dataclass
class EmployeeFeedbackSignal:
    company_id: str
    date: str
    place_id: str
    participation_rate: float
    average_rating: float
    dietary_satisfaction: float
    repeat_request: bool


@dataclass
class MetricsSummary:
    admin_acceptance_rate: Optional[float]
    admin_override_rate: Optional[float]
    average_employee_review_score: Optional[float]
    restaurant_diversity_score: Optional[float]
    repetition_rate: Optional[float]
    average_recommendation_score: float
    total_scheduled_meals: int
    total_meals_served: int = 0
