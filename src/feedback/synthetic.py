import random
from src.domain.models import CompanyProfile, EmployeeFeedbackSignal, RestaurantCandidate


class SyntheticFeedbackGenerator:
    """Generates deterministic synthetic employee ordering and satisfaction signals."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def generate_employee_signal(
        self, candidate: RestaurantCandidate, company: CompanyProfile, date: str
    ) -> EmployeeFeedbackSignal:
        # Create a stable, deterministic seed from candidate place_id and date
        combined_key = f"{self.seed}_{candidate.place_id}_{date}"
        rng = random.Random(combined_key)

        # Baseline participation ~ 75%
        participation = 0.75

        # Boost participation if cuisine is in preferences
        if candidate.cuisine.lower() in [c.lower() for c in company.cuisine_preferences]:
            participation += 0.10
        else:
            participation -= 0.05

        # Distance effect
        if candidate.distance_km > 5.0:
            participation -= 0.08

        # Small bounded jitter [-0.04, 0.04]
        participation += rng.uniform(-0.04, 0.04)
        participation = round(max(0.35, min(0.98, participation)), 2)

        # Average rating centered on candidate's historical rating + noise
        base_rating = candidate.rating if candidate.rating is not None else candidate.historical_review_score
        noise = rng.gauss(0.0, 0.2)
        avg_rating = round(max(1.0, min(5.0, base_rating + noise)), 2)

        # Dietary satisfaction based on matched targets
        if not company.dietary_targets:
            dietary_sat = 0.95
        else:
            matches = set(candidate.dietary_tags).intersection(set(company.dietary_targets))
            dietary_sat = len(matches) / float(len(company.dietary_targets))
            dietary_sat = round(max(0.3, min(1.0, dietary_sat + rng.uniform(-0.05, 0.05))), 2)

        # Repeat request boolean signal
        repeat_request = (avg_rating >= 4.4) and (participation >= 0.75)

        return EmployeeFeedbackSignal(
            company_id=company.company_id,
            date=date,
            place_id=candidate.place_id,
            participation_rate=participation,
            average_rating=avg_rating,
            dietary_satisfaction=dietary_sat,
            repeat_request=repeat_request,
        )
