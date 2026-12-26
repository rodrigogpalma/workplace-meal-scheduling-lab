from typing import Dict, List, Optional
from src.domain.models import CompanyProfile, RestaurantCandidate


def compute_normalized_features(
    candidate: RestaurantCandidate,
    company: CompanyProfile,
    recently_scheduled_cuisines: Optional[List[str]] = None,
    recently_scheduled_place_ids: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Computes transparent, bounded [0.0, 1.0] features for a candidate restaurant."""
    recently_scheduled_cuisines = recently_scheduled_cuisines or []
    recently_scheduled_place_ids = recently_scheduled_place_ids or []

    # 1. Distance fit: closer is better (1.0 at 0km, 0.0 at max_distance_km)
    max_dist = max(1.0, company.max_distance_km)
    distance_fit = max(0.0, min(1.0, 1.0 - (candidate.distance_km / max_dist)))

    # 2. Rating quality: normalized from [1.0, 5.0] to [0.0, 1.0] (0.0 if unrated/unavailable)
    if candidate.rating is not None:
        rating_quality = max(0.0, min(1.0, (candidate.rating - 1.0) / 4.0))
    else:
        rating_quality = 0.0

    # 3. Rating confidence: higher review counts reduce uncertainty (0.0 if unavailable)
    if candidate.user_ratings_count is not None:
        rating_confidence = min(1.0, candidate.user_ratings_count / 300.0)
    else:
        rating_confidence = 0.0

    # 4. Price fit: how closely meal estimate matches employee subsidy.
    # Note: When price_level is None (unobserved from provider), ranking applies an internal
    # neutral estimate of US$18.0. This is an internal ranking heuristic only: it is not an
    # observed price, is not supplied by Google Places, and does not overwrite candidate.price_level.
    price_estimates = {1: 12.0, 2: 18.0, 3: 28.0, 4: 48.0}
    est_cost = price_estimates.get(candidate.price_level, 18.0) if candidate.price_level is not None else 18.0
    diff = abs(est_cost - company.subsidy_per_employee)
    price_fit = max(0.0, min(1.0, 1.0 - (diff / max(10.0, company.budget_max_per_meal))))

    # 5. Cuisine preference fit: 1.0 for preferred cuisines, 0.25 otherwise
    if candidate.cuisine.lower() in [c.lower() for c in company.cuisine_preferences]:
        cuisine_preference_fit = 1.0
    else:
        cuisine_preference_fit = 0.25

    # 6. Dietary coverage: proportion of company's dietary targets satisfied
    if not company.dietary_targets:
        dietary_coverage = 1.0
    else:
        matched_targets = set(candidate.dietary_tags).intersection(set(company.dietary_targets))
        dietary_coverage = len(matched_targets) / float(len(company.dietary_targets))

    # 7. Historical acceptance rate (synthetic portfolio feature)
    historical_acceptance = max(0.0, min(1.0, candidate.historical_acceptance_rate))

    # 8. Historical review score (synthetic portfolio feature)
    historical_review_score = max(0.0, min(1.0, (candidate.historical_review_score - 1.0) / 4.0))

    # 9. Diversity bonus: reward cuisines not yet seen this cycle
    if candidate.cuisine in recently_scheduled_cuisines:
        diversity_bonus = 0.0
    else:
        diversity_bonus = 1.0

    # 10. Repetition penalty: penalize places recently scheduled
    if candidate.place_id in recently_scheduled_place_ids:
        repetition_penalty = 1.0
    else:
        repetition_penalty = 0.0

    return {
        "distance_fit": round(distance_fit, 4),
        "rating_quality": round(rating_quality, 4),
        "rating_confidence": round(rating_confidence, 4),
        "price_fit": round(price_fit, 4),
        "cuisine_preference_fit": round(cuisine_preference_fit, 4),
        "dietary_coverage": round(dietary_coverage, 4),
        "historical_acceptance": round(historical_acceptance, 4),
        "historical_review_score": round(historical_review_score, 4),
        "diversity_bonus": round(diversity_bonus, 4),
        "repetition_penalty": round(repetition_penalty, 4),
    }
