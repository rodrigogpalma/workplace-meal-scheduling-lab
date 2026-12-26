from abc import ABC, abstractmethod
from typing import List
from src.domain.models import CompanyProfile, RestaurantCandidate


class RestaurantProvider(ABC):
    """Abstract interface for retrieving restaurant candidates for a given company."""

    @abstractmethod
    def get_candidates(self, company: CompanyProfile) -> List[RestaurantCandidate]:
        """Fetch candidate restaurants based on company location and basic constraints."""
        pass
