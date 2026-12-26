from typing import List, Optional
from src.domain.models import AdminDecision, AdminFeedbackRecord, EmployeeFeedbackSignal, MetricsSummary
from src.feedback.repository import FeedbackRepository


class MetricsCalculator:
    """Computes product, system, and guardrail metrics from feedback history."""

    def __init__(self, repository: FeedbackRepository):
        self.repository = repository

    def compute_metrics(
        self, company_id: Optional[str] = None, average_recommendation_score: float = 0.85
    ) -> MetricsSummary:
        admin_records: List[AdminFeedbackRecord] = self.repository.get_admin_feedback(company_id)
        employee_signals: List[EmployeeFeedbackSignal] = self.repository.get_employee_feedback(company_id)

        total_decisions = len(admin_records)

        if total_decisions == 0:
            return MetricsSummary(
                admin_acceptance_rate=None,
                admin_override_rate=None,
                average_employee_review_score=None,
                restaurant_diversity_score=None,
                repetition_rate=None,
                average_recommendation_score=average_recommendation_score,
                total_scheduled_meals=0,
                total_meals_served=0,
            )

        accepted_count = sum(1 for r in admin_records if r.decision == AdminDecision.ACCEPTED)
        override_count = sum(
            1 for r in admin_records if r.decision in (AdminDecision.REPLACED, AdminDecision.REJECTED)
        )
        total_meals_served = sum(
            1 for r in admin_records if r.decision in (AdminDecision.ACCEPTED, AdminDecision.REPLACED)
        )

        admin_acceptance_rate = round(accepted_count / float(total_decisions), 4)
        admin_override_rate = round(override_count / float(total_decisions), 4)

        if employee_signals:
            avg_review = round(
                sum(s.average_rating for s in employee_signals) / float(len(employee_signals)), 2
            )
        else:
            avg_review = None

        # Unique places served vs total served
        if total_meals_served > 0:
            served_places = [
                r.replacement_place_id if r.decision == AdminDecision.REPLACED and r.replacement_place_id else r.scheduled_place_id
                for r in admin_records
                if r.decision != AdminDecision.REJECTED
            ]
            unique_places = len(set(served_places))
            diversity_score = round(unique_places / float(total_meals_served), 4)
            repetition_rate = round((total_meals_served - unique_places) / float(total_meals_served), 4)
        else:
            diversity_score = None
            repetition_rate = None

        return MetricsSummary(
            admin_acceptance_rate=admin_acceptance_rate,
            admin_override_rate=admin_override_rate,
            average_employee_review_score=avg_review,
            restaurant_diversity_score=diversity_score,
            repetition_rate=repetition_rate,
            average_recommendation_score=average_recommendation_score,
            total_scheduled_meals=total_decisions,
            total_meals_served=total_meals_served,
        )
