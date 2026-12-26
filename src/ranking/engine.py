from dataclasses import dataclass, field
from typing import Dict, List, Optional
from src.domain.models import CompanyProfile, RestaurantCandidate, ScoredCandidate
from src.ranking.features import compute_normalized_features


@dataclass
class RankingWeights:
    """Configurable weights for transparent baseline scoring."""
    distance_fit: float = 0.15
    rating_quality: float = 0.20
    rating_confidence: float = 0.10
    price_fit: float = 0.15
    cuisine_preference_fit: float = 0.15
    dietary_coverage: float = 0.15
    historical_acceptance: float = 0.05
    diversity_bonus: float = 0.05
    repetition_penalty: float = 0.20  # Subtracted when place has been recently scheduled

    def get_positive_weights_sum(self) -> float:
        return (
            self.distance_fit
            + self.rating_quality
            + self.rating_confidence
            + self.price_fit
            + self.cuisine_preference_fit
            + self.dietary_coverage
            + self.historical_acceptance
            + self.diversity_bonus
        )

    def normalized_positive_weights(self) -> Dict[str, float]:
        """Returns positive weights normalized to strictly sum to 1.0."""
        total = self.get_positive_weights_sum()
        if total <= 0.0:
            raise ValueError(
                f"Total positive ranking weight must be positive, got {total:.4f}. "
                "At least one positive ranking weight must be greater than zero."
            )
        return {
            "distance_fit": self.distance_fit / total,
            "rating_quality": self.rating_quality / total,
            "rating_confidence": self.rating_confidence / total,
            "price_fit": self.price_fit / total,
            "cuisine_preference_fit": self.cuisine_preference_fit / total,
            "dietary_coverage": self.dietary_coverage / total,
            "historical_acceptance": self.historical_acceptance / total,
            "diversity_bonus": self.diversity_bonus / total,
        }


class RankingEngine:
    """Transparent linear ranking engine scoring candidates using normalized features and explicit weights."""

    def __init__(self, weights: Optional[RankingWeights] = None):
        self.weights = weights or RankingWeights()

    def score_candidate(
        self,
        candidate: RestaurantCandidate,
        company: CompanyProfile,
        recently_scheduled_cuisines: Optional[List[str]] = None,
        recently_scheduled_place_ids: Optional[List[str]] = None,
    ) -> ScoredCandidate:
        features = compute_normalized_features(
            candidate=candidate,
            company=company,
            recently_scheduled_cuisines=recently_scheduled_cuisines,
            recently_scheduled_place_ids=recently_scheduled_place_ids,
        )

        norm_w = self.weights.normalized_positive_weights()
        positive_score = (
            norm_w["distance_fit"] * features["distance_fit"]
            + norm_w["rating_quality"] * features["rating_quality"]
            + norm_w["rating_confidence"] * features["rating_confidence"]
            + norm_w["price_fit"] * features["price_fit"]
            + norm_w["cuisine_preference_fit"] * features["cuisine_preference_fit"]
            + norm_w["dietary_coverage"] * features["dietary_coverage"]
            + norm_w["historical_acceptance"] * features["historical_acceptance"]
            + norm_w["diversity_bonus"] * features["diversity_bonus"]
        )

        # Subtract repetition penalty explicitly from normalized positive score
        penalty = self.weights.repetition_penalty * features["repetition_penalty"]
        total_score = max(0.0, min(1.0, positive_score - penalty))

        return ScoredCandidate(
            candidate=candidate,
            score=round(total_score, 4),
            components=features,
            rank=0,
            explanation="",
        )

    def rank_candidates(
        self,
        candidates: List[RestaurantCandidate],
        company: CompanyProfile,
        recently_scheduled_cuisines: Optional[List[str]] = None,
        recently_scheduled_place_ids: Optional[List[str]] = None,
    ) -> List[ScoredCandidate]:
        scored = [
            self.score_candidate(
                c,
                company,
                recently_scheduled_cuisines=recently_scheduled_cuisines,
                recently_scheduled_place_ids=recently_scheduled_place_ids,
            )
            for c in candidates
        ]

        # Deterministic sorting: sort first by place_id ascending, then stable sort by score, rating, rating count descending
        scored.sort(key=lambda sc: sc.candidate.place_id)
        scored.sort(
            key=lambda sc: (
                sc.score,
                sc.candidate.rating if sc.candidate.rating is not None else -1.0,
                sc.candidate.user_ratings_count if sc.candidate.user_ratings_count is not None else -1,
            ),
            reverse=True,
        )

        for idx, item in enumerate(scored, start=1):
            item.rank = idx

        return scored
