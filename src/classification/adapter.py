import logging
import os
from abc import ABC, abstractmethod
from typing import List, Optional

logger = logging.getLogger(__name__)


class CategoryClassifier(ABC):
    """Abstract interface for cuisine, dietary, and override reason classification."""

    @abstractmethod
    def normalize_cuisine(self, raw_types: List[str]) -> str:
        """Normalize raw categories/tags into a clean cuisine taxonomy."""
        pass

    @abstractmethod
    def classify_dietary_suitability(self, description: str) -> List[str]:
        """Extract supported dietary options from restaurant menu description."""
        pass

    @abstractmethod
    def classify_override_reason(self, note: str) -> str:
        """Classify free-text Admin override notes into structured reason codes."""
        pass


class RuleBasedFallbackClassifier(CategoryClassifier):
    """Deterministic, rule-based classifier serving as default and fallback."""

    CUISINE_MAPPINGS = {
        "mexican": "Mexican",
        "taco": "Mexican",
        "burrito": "Mexican",
        "italian": "Italian",
        "pizza": "Italian",
        "pasta": "Italian",
        "asian": "Asian",
        "chinese": "Asian",
        "japanese": "Asian",
        "sushi": "Asian",
        "thai": "Asian",
        "vietnamese": "Asian",
        "noodle": "Asian",
        "wok": "Asian",
        "mediterranean": "Mediterranean",
        "greek": "Mediterranean",
        "middle_eastern": "Mediterranean",
        "falafel": "Mediterranean",
        "lebanese": "Mediterranean",
        "salad": "Salads",
        "vegetarian": "Salads",
        "healthy": "Salads",
        "health": "Salads",
        "indian": "Indian",
        "curry": "Indian",
        "burger": "American",
        "sandwich": "American",
        "american": "American",
        "french": "French",
    }

    REASON_KEYWORDS = {
        "cuisine mismatch": ["cuisine", "craving", "style", "type", "tacos", "pizza", "noodles"],
        "too expensive": ["expensive", "cost", "price", "budget", "subsidy", "over priced"],
        "too far": ["far", "distance", "miles", "traffic", "remote"],
        "repetitive": ["repetitive", "again", "too soon", "yesterday", "repeat", "bored"],
        "dietary mismatch": ["dietary", "vegan", "vegetarian", "gluten", "allergy", "celiac", "halal"],
        "operational concern": ["late", "cold", "delay", "service", "slow", "driver", "packaging", "spill"],
        "employee request": ["request", "voted", "team wanted", "asked for"],
    }

    def normalize_cuisine(self, raw_types: List[str]) -> str:
        combined = " ".join(raw_types).lower()
        for key, cuisine in self.CUISINE_MAPPINGS.items():
            if key in combined:
                return cuisine
        return "American"

    def classify_dietary_suitability(self, description: str) -> List[str]:
        desc_lower = description.lower()
        results: List[str] = []
        if "vegan" in desc_lower or "plant-based" in desc_lower:
            results.append("Vegan")
        if "vegetarian" in desc_lower or "veggie" in desc_lower:
            results.append("Vegetarian")
        if "gluten-free" in desc_lower or "gluten free" in desc_lower or "celiac" in desc_lower:
            results.append("Gluten-Free")
        if "halal" in desc_lower:
            results.append("Halal")
        if "dairy-free" in desc_lower or "dairy free" in desc_lower:
            results.append("Dairy-Free")
        return sorted(list(set(results)))

    def classify_override_reason(self, note: str) -> str:
        note_lower = note.lower()
        for reason_code, keywords in self.REASON_KEYWORDS.items():
            if any(k in note_lower for k in keywords):
                return reason_code
        return "other"


class TypeSafeClassifierAdapter(CategoryClassifier):
    """Adapter for TypeSafe / JEV classification.

    Truthful semantic status:
    This adapter delegates entirely to the deterministic RuleBasedFallbackClassifier.
    Live HTTP/SDK calls to external TypeSafe/JEV endpoints are not yet connected.
    Therefore, is_live returns False to prevent false claims of live external integration.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("TYPESAFE_API_KEY") or os.getenv("JEV_API_KEY")
        self.fallback = RuleBasedFallbackClassifier()

    @property
    def is_live(self) -> bool:
        """Always False: live network integration is not yet connected."""
        return False

    @property
    def has_credentials(self) -> bool:
        """Indicates whether API key is present in environment, even if live calls are stubbed."""
        return bool(self.api_key and self.api_key.strip())

    def normalize_cuisine(self, raw_types: List[str]) -> str:
        return self.fallback.normalize_cuisine(raw_types)

    def classify_dietary_suitability(self, description: str) -> List[str]:
        return self.fallback.classify_dietary_suitability(description)

    def classify_override_reason(self, note: str) -> str:
        return self.fallback.classify_override_reason(note)
