from datetime import datetime, timedelta
from typing import Dict, List, Optional

from src.domain.models import (
    CompanyProfile,
    ConstraintResult,
    RestaurantCandidate,
    ScoredCandidate,
    ScheduledDay,
    WeeklySchedule,
)
from src.explanations.builder import ExplanationBuilder
from src.ranking.engine import RankingEngine
from src.scheduling.constraints import ConstraintFilter


class NoFeasibleCandidatesError(Exception):
    """Raised when no restaurant candidates pass company operational hard constraints."""
    pass


class WeeklyScheduler:
    """Generates multi-day restaurant rotations under hard constraints and diversity targets."""

    def __init__(
        self,
        constraint_filter: Optional[ConstraintFilter] = None,
        ranking_engine: Optional[RankingEngine] = None,
        explanation_builder: Optional[ExplanationBuilder] = None,
    ):
        self.constraint_filter = constraint_filter or ConstraintFilter()
        self.ranking_engine = ranking_engine or RankingEngine()
        self.explanation_builder = explanation_builder or ExplanationBuilder()

    def generate_weekly_schedule(
        self,
        company: CompanyProfile,
        candidates: List[RestaurantCandidate],
        start_date: str = "2026-10-05",
        prior_scheduled_place_ids: Optional[List[str]] = None,
    ) -> WeeklySchedule:
        # 1. Apply company hard constraints
        passed, excluded = self.constraint_filter.filter_candidates(candidates, company)

        # Categorize exclusions for explainability
        exclusion_summary: Dict[str, int] = {
            "Distance Exceeded": 0,
            "Budget / Price Exceeded": 0,
            "Low Rating": 0,
            "Low Rating Count": 0,
            "Closed / Unavailable": 0,
        }
        for res in excluded:
            for reason in res.rejection_reasons:
                r_lower = reason.lower()
                if "distance" in r_lower:
                    exclusion_summary["Distance Exceeded"] += 1
                elif "price" in r_lower or "budget" in r_lower:
                    exclusion_summary["Budget / Price Exceeded"] += 1
                elif "below minimum threshold" in r_lower or "rating is unavailable" in r_lower:
                    exclusion_summary["Low Rating"] += 1
                elif "confidence threshold" in r_lower or "rating count is unavailable" in r_lower:
                    exclusion_summary["Low Rating Count"] += 1
                elif "closed" in r_lower or "unavailable" in r_lower:
                    exclusion_summary["Closed / Unavailable"] += 1

        total_considered = len(candidates)
        total_excluded = len(excluded)

        if not passed:
            raise NoFeasibleCandidatesError(
                f"No candidates satisfied company operational constraints for company '{company.name}'. "
                f"Total considered: {total_considered}, excluded: {total_excluded}. "
                f"Exclusion breakdown: {exclusion_summary}"
            )

        WEEKDAY_MAP = {
            "monday": 0,
            "tuesday": 1,
            "wednesday": 2,
            "thursday": 3,
            "friday": 4,
            "saturday": 5,
            "sunday": 6,
        }

        base_date = datetime.strptime(start_date, "%Y-%m-%d")
        scheduled_days: List[ScheduledDay] = []
        scheduled_place_ids = list(prior_scheduled_place_ids or [])
        scheduled_cuisines: List[str] = []

        delivery_days = company.delivery_days or [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
        ]

        last_date: Optional[datetime] = None
        for day_name in delivery_days:
            # Map configured delivery day to exact calendar date
            target_weekday = WEEKDAY_MAP.get(day_name.lower())
            if target_weekday is not None:
                if last_date is None:
                    # First day: find first date on or after base_date matching target weekday
                    days_ahead = (target_weekday - base_date.weekday()) % 7
                    day_date = base_date + timedelta(days=days_ahead)
                else:
                    # Subsequent days: advance forward to next matching weekday
                    days_ahead = (target_weekday - last_date.weekday()) % 7
                    if days_ahead == 0:
                        days_ahead = 7
                    day_date = last_date + timedelta(days=days_ahead)
            else:
                day_date = (last_date + timedelta(days=1)) if last_date else base_date

            last_date = day_date
            date_str = day_date.strftime("%Y-%m-%d")

            # Candidate Pool Management:
            # During a scheduling run, previously used candidates may re-enter the candidate pool
            # when fewer than four unused eligible candidates remain. Reintroduced candidates
            # retain the repetition penalty.
            eligible_pool = [c for c in passed if c.place_id not in scheduled_place_ids]
            if len(eligible_pool) < 4:
                eligible_pool = passed

            # Rank eligible candidates
            last_cuisine = scheduled_cuisines[-1] if scheduled_cuisines else None
            scored_candidates = self.ranking_engine.rank_candidates(
                candidates=eligible_pool,
                company=company,
                recently_scheduled_cuisines=scheduled_cuisines,
                recently_scheduled_place_ids=scheduled_place_ids,
            )

            # Prevent consecutive cuisine repetition if another candidate is available
            best_idx = 0
            if last_cuisine and len(scored_candidates) > 1:
                if scored_candidates[0].candidate.cuisine.lower() == last_cuisine.lower():
                    # Look for highest ranked alternative with different cuisine
                    for idx, sc in enumerate(scored_candidates[1:], start=1):
                        if sc.candidate.cuisine.lower() != last_cuisine.lower():
                            best_idx = idx
                            break

            recommended = scored_candidates.pop(best_idx)
            recommended.explanation = self.explanation_builder.build_recommendation_explanation(
                recommended, company
            )

            # Pick 3 alternatives
            alternatives: List[ScoredCandidate] = []
            for alt in scored_candidates[:3]:
                alt.explanation = self.explanation_builder.build_alternative_explanation(
                    alt, recommended
                )
                alternatives.append(alt)

            scheduled_days.append(
                ScheduledDay(
                    date=date_str,
                    day_of_week=day_name,
                    recommended=recommended,
                    alternatives=alternatives,
                    total_candidates_considered=total_considered,
                    total_excluded=total_excluded,
                    exclusion_summary=exclusion_summary,
                )
            )

            scheduled_place_ids.append(recommended.candidate.place_id)
            scheduled_cuisines.append(recommended.candidate.cuisine)

        # Weekly aggregate metrics
        diversity_score = (
            round(len(set(scheduled_cuisines)) / float(len(scheduled_cuisines)), 4)
            if scheduled_cuisines
            else 0.0
        )
        repetition_rate = (
            round(
                (len(scheduled_cuisines) - len(set(scheduled_cuisines)))
                / float(len(scheduled_cuisines)),
                4,
            )
            if scheduled_cuisines
            else 0.0
        )
        avg_score = (
            round(
                sum(day.recommended.score for day in scheduled_days) / float(len(scheduled_days)), 4
            )
            if scheduled_days
            else 0.0
        )

        return WeeklySchedule(
            company_id=company.company_id,
            days=scheduled_days,
            diversity_score=diversity_score,
            average_score=avg_score,
            repetition_rate=repetition_rate,
        )
