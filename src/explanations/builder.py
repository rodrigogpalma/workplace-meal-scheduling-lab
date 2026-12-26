from typing import List
from src.domain.models import CompanyProfile, ConstraintResult, ScoredCandidate


class ExplanationBuilder:
    """Generates factual, structured explanations derived strictly from feature evidence."""

    def build_recommendation_explanation(
        self, scored: ScoredCandidate, company: CompanyProfile
    ) -> str:
        c = scored.candidate
        comp = scored.components

        points: List[str] = []

        # Cuisine
        if comp.get("cuisine_preference_fit", 0.0) >= 0.8:
            points.append(f"Matches preferred cuisine ({c.cuisine})")
        else:
            points.append(f"Offers alternative cuisine variety ({c.cuisine})")

        # Rating and confidence: provenance-aware narrative
        if c.source == "fixture":
            rating_val = f"{c.rating:.1f}★" if c.rating is not None else "unrated"
            count_val = c.user_ratings_count if c.user_ratings_count is not None else 0
            points.append(
                f"Modeled rating signal of {rating_val} across {count_val} synthetic reviews"
            )
        else:
            if c.rating is not None and c.user_ratings_count is not None:
                points.append(
                    f"Observed customer rating of {c.rating:.1f}★ across {c.user_ratings_count} public reviews"
                )
            elif c.rating is not None:
                points.append(f"Observed customer rating of {c.rating:.1f}★ (public review count unavailable)")
            else:
                points.append("Public rating and review count unavailable from provider")

        # Distance
        points.append(f"Located {c.distance_km:.1f} km from office")

        # Dietary
        matched_dietary = set(c.dietary_tags).intersection(set(company.dietary_targets))
        if matched_dietary:
            points.append(f"Provides dietary options: {', '.join(sorted(matched_dietary))}")

        # Price
        if c.price_level is not None:
            points.append(f"Price level {c.price_level} aligns with employee meal budget")
        else:
            points.append("Price level unavailable from provider (neutral estimate applied)")

        # Diversity
        if comp.get("diversity_bonus", 0.0) > 0.5:
            points.append("Maintains weekly cuisine diversity")

        return "Selected based on structured evidence: " + "; ".join(points) + "."

    def build_alternative_explanation(
        self, alt_scored: ScoredCandidate, primary_scored: ScoredCandidate
    ) -> str:
        c = alt_scored.candidate
        diff = primary_scored.score - alt_scored.score
        rating_str = f"{c.rating:.1f}★" if c.rating is not None else "unrated"
        source_label = "synthetic signal" if c.source == "fixture" else "public data"
        return (
            f"Viable alternative ({c.cuisine}, {rating_str} [{source_label}], {c.distance_km:.1f} km). "
            f"Ranked #{alt_scored.rank} with composite score {alt_scored.score:.2f} "
            f"(-{diff:.2f} vs. recommended)."
        )

    def build_exclusion_explanation(self, result: ConstraintResult) -> str:
        if result.passed:
            return "Eligible for consideration."
        return "Excluded by hard constraints: " + "; ".join(result.rejection_reasons)
