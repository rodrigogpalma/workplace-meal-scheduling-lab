from typing import List, Tuple
from src.domain.models import CompanyProfile, ConstraintResult, RestaurantCandidate


class ConstraintFilter:
    """Evaluates candidates against company-level hard operational constraints."""

    PRICE_LEVEL_ESTIMATES = {
        1: 12.0,  # Inexpensive ($)
        2: 18.0,  # Moderate ($$)
        3: 28.0,  # Upscale ($$$)
        4: 48.0,  # Fine dining ($$$$)
    }

    def __init__(self, allow_unverified_delivery: bool = True):
        """
        Args:
            allow_unverified_delivery: When True (prototype default), candidates with
                unknown/unverified delivery status (e.g. from Google Places) are permitted
                to proceed under an explicit prototype assumption.
                When False (strict mode), only confirmed delivery candidates pass.
        """
        self.allow_unverified_delivery = allow_unverified_delivery

    def evaluate_candidate(
        self, candidate: RestaurantCandidate, company: CompanyProfile
    ) -> ConstraintResult:
        rejection_reasons: List[str] = []

        # 1. Operational venue and delivery availability
        if candidate.venue_operational_status == "closed" or candidate.delivery_status == "closed":
            rejection_reasons.append("Restaurant venue is closed or non-operational.")
        elif candidate.delivery_status in ("unverified", "unknown", "synthetic_assumed"):
            if not self.allow_unverified_delivery:
                rejection_reasons.append(
                    "Restaurant delivery availability is unverified (cannot proceed under strict verification policy)."
                )
        elif not candidate.is_open_for_delivery or candidate.delivery_status == "synthetic_unavailable":
            rejection_reasons.append("Restaurant is closed or unavailable for corporate delivery.")

        # 2. Maximum delivery distance
        if candidate.distance_km > company.max_distance_km:
            rejection_reasons.append(
                f"Distance ({candidate.distance_km:.1f} km) exceeds maximum allowed radius ({company.max_distance_km:.1f} km)."
            )

        # 3. Budget / price band fit (evaluated only when public price level is observed)
        # Policy: When price_level is None (e.g. omitted by Google Places), budget filtering is
        # not applied because price information is unavailable. Budget eligibility is not considered
        # verified. Ranking uses an internal neutral estimate ($18) for price_fit without overwriting
        # the missing provider field.
        if candidate.price_level is not None:
            est_cost = self.PRICE_LEVEL_ESTIMATES.get(candidate.price_level, 20.0)
            if est_cost > company.budget_max_per_meal:
                rejection_reasons.append(
                    f"Price level {candidate.price_level} (est. ${est_cost:.0f}) exceeds meal budget max (${company.budget_max_per_meal:.0f})."
                )

        # 4. Minimum quality rating
        if candidate.rating is None:
            rejection_reasons.append(
                f"Rating is unavailable from provider (minimum threshold requires {company.min_rating:.1f}★)."
            )
        elif candidate.rating < company.min_rating:
            rejection_reasons.append(
                f"Rating ({candidate.rating:.1f}★) is below minimum threshold ({company.min_rating:.1f}★)."
            )

        # 5. Minimum rating confidence (review count)
        if candidate.user_ratings_count is None:
            rejection_reasons.append(
                f"Rating count is unavailable from provider (minimum confidence threshold requires {company.min_user_ratings_count})."
            )
        elif candidate.user_ratings_count < company.min_user_ratings_count:
            rejection_reasons.append(
                f"Rating count ({candidate.user_ratings_count}) is below minimum confidence threshold ({company.min_user_ratings_count})."
            )

        passed = len(rejection_reasons) == 0
        return ConstraintResult(
            candidate=candidate, passed=passed, rejection_reasons=rejection_reasons
        )

    def filter_candidates(
        self, candidates: List[RestaurantCandidate], company: CompanyProfile
    ) -> Tuple[List[RestaurantCandidate], List[ConstraintResult]]:
        passed: List[RestaurantCandidate] = []
        excluded: List[ConstraintResult] = []

        for candidate in candidates:
            res = self.evaluate_candidate(candidate, company)
            if res.passed:
                passed.append(candidate)
            else:
                excluded.append(res)

        return passed, excluded
