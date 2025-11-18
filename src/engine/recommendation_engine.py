"""
Recommendation Engine Module

Provides context-aware suggestions based on detected emotions and objects.
Uses a rule-based system that can be extended with ML models.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import yaml


@dataclass
class Recommendation:
    """Container for a recommendation."""

    text: str
    priority: int
    emotion: str
    matched_objects: List[str]
    confidence: float


@dataclass
class Rule:
    """A recommendation rule."""

    emotion: str
    objects: List[str]
    recommendation: str
    priority: int


class RecommendationEngine:
    """
    Context-aware recommendation engine.

    Matches detected emotions and objects against rules to provide
    relevant suggestions.
    """

    def __init__(self, rules_file: Union[str, Path, None] = None):
        """
        Initialize the recommendation engine.

        Args:
            rules_file: Path to YAML file containing recommendation rules
        """
        self.rules: List[Rule] = []
        self.context_history: List[Dict] = []
        self._context_window = 5  # seconds

        if rules_file:
            self.load_rules(rules_file)

    def load_rules(self, rules_file: Union[str, Path]) -> None:
        """
        Load recommendation rules from a YAML file.

        Args:
            rules_file: Path to the rules YAML file
        """
        rules_path = Path(rules_file)

        if not rules_path.exists():
            print(f"Warning: Rules file not found: {rules_path}")
            return

        with open(rules_path) as f:
            data = yaml.safe_load(f)

        self.rules = []
        for rule_data in data.get("rules", []):
            rule = Rule(
                emotion=rule_data["emotion"],
                objects=rule_data.get("objects", []),
                recommendation=rule_data["recommendation"],
                priority=rule_data.get("priority", 5)
            )
            self.rules.append(rule)

        print(f"Loaded {len(self.rules)} recommendation rules")

    def get_recommendation(
        self,
        emotion: Optional[str],
        detected_objects: List[str]
    ) -> Optional[Recommendation]:
        """
        Get the best recommendation based on current context.

        Args:
            emotion: Detected emotion (or None)
            detected_objects: List of detected object labels

        Returns:
            Best matching Recommendation, or None if no match
        """
        if not emotion:
            return None

        matching_rules: List[Tuple[Rule, int, List[str]]] = []

        for rule in self.rules:
            # Check if emotion matches
            if rule.emotion.lower() != emotion.lower():
                continue

            # Check object matches
            matched_objects = []
            if rule.objects:
                # Find matching objects
                for rule_obj in rule.objects:
                    for detected_obj in detected_objects:
                        if rule_obj.lower() in detected_obj.lower():
                            matched_objects.append(detected_obj)

                # Calculate match score
                if matched_objects:
                    match_score = len(matched_objects)
                else:
                    continue  # Skip if no objects match
            else:
                # Rule doesn't require specific objects
                match_score = 0

            matching_rules.append((rule, match_score, matched_objects))

        if not matching_rules:
            return None

        # Sort by match score (desc) and priority (asc)
        matching_rules.sort(key=lambda x: (-x[1], x[0].priority))

        best_rule, match_score, matched_objects = matching_rules[0]

        # Calculate confidence based on match quality
        if best_rule.objects:
            confidence = match_score / len(best_rule.objects)
        else:
            confidence = 0.5  # Default confidence for emotion-only rules

        return Recommendation(
            text=best_rule.recommendation,
            priority=best_rule.priority,
            emotion=emotion,
            matched_objects=matched_objects,
            confidence=confidence
        )

    def update_context(self, emotion: Optional[str], objects: List[str]) -> None:
        """
        Update the context history with new detection results.

        Args:
            emotion: Current detected emotion
            objects: Current detected objects

        TODO: Implement temporal context tracking for smarter recommendations
        """
        import time

        self.context_history.append({
            "timestamp": time.time(),
            "emotion": emotion,
            "objects": objects
        })

        # Clean old context
        current_time = time.time()
        self.context_history = [
            ctx for ctx in self.context_history
            if current_time - ctx["timestamp"] <= self._context_window
        ]

    def get_emotion_trend(self) -> Optional[str]:
        """
        Analyze emotion trend from context history.

        Returns:
            Most frequent emotion in recent context, or None

        TODO: Implement trend analysis for better recommendations
        """
        if not self.context_history:
            return None

        emotions = [ctx["emotion"] for ctx in self.context_history if ctx["emotion"]]

        if not emotions:
            return None

        # Return most common emotion
        from collections import Counter
        emotion_counts = Counter(emotions)
        return emotion_counts.most_common(1)[0][0]

    def add_rule(
        self,
        emotion: str,
        objects: List[str],
        recommendation: str,
        priority: int = 5
    ) -> None:
        """
        Add a new rule dynamically.

        Args:
            emotion: Target emotion
            objects: List of objects to match
            recommendation: Recommendation text
            priority: Rule priority (lower = higher priority)
        """
        rule = Rule(
            emotion=emotion,
            objects=objects,
            recommendation=recommendation,
            priority=priority
        )
        self.rules.append(rule)

    def clear_context(self) -> None:
        """Clear the context history."""
        self.context_history = []


# Factory function
def create_recommendation_engine(config: dict) -> RecommendationEngine:
    """
    Factory function to create a recommendation engine from config.

    Args:
        config: Configuration dictionary

    Returns:
        Configured RecommendationEngine instance
    """
    engine = RecommendationEngine(
        rules_file=config.get("rules_file", "rules.yaml")
    )
    engine._context_window = config.get("context_window", 5)
    return engine
