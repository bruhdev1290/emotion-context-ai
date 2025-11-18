"""Tests for the recommendation engine."""

import pytest
from src.engine.recommendation_engine import RecommendationEngine, Rule


class TestRecommendationEngine:
    """Test suite for RecommendationEngine."""

    def setup_method(self):
        """Set up test fixtures."""
        self.engine = RecommendationEngine()

        # Add test rules
        self.engine.add_rule(
            emotion="happy",
            objects=["laptop"],
            recommendation="Great time for creative work!",
            priority=1
        )
        self.engine.add_rule(
            emotion="sad",
            objects=["phone"],
            recommendation="Consider calling a friend.",
            priority=1
        )
        self.engine.add_rule(
            emotion="happy",
            objects=[],
            recommendation="Keep up the positive energy!",
            priority=5
        )

    def test_get_recommendation_with_matching_emotion_and_object(self):
        """Test recommendation with matching emotion and object."""
        result = self.engine.get_recommendation("happy", ["laptop"])

        assert result is not None
        assert result.emotion == "happy"
        assert "creative work" in result.text.lower()

    def test_get_recommendation_emotion_only(self):
        """Test recommendation with only emotion match."""
        result = self.engine.get_recommendation("happy", [])

        assert result is not None
        assert result.emotion == "happy"
        assert "positive energy" in result.text.lower()

    def test_get_recommendation_no_match(self):
        """Test no recommendation when no rules match."""
        result = self.engine.get_recommendation("fear", ["book"])

        assert result is None

    def test_get_recommendation_none_emotion(self):
        """Test handling of None emotion."""
        result = self.engine.get_recommendation(None, ["laptop"])

        assert result is None

    def test_add_rule(self):
        """Test adding a new rule."""
        initial_count = len(self.engine.rules)

        self.engine.add_rule(
            emotion="angry",
            objects=["coffee"],
            recommendation="Take a break!",
            priority=2
        )

        assert len(self.engine.rules) == initial_count + 1

    def test_context_history_update(self):
        """Test context history is updated."""
        self.engine.update_context("happy", ["laptop"])
        self.engine.update_context("sad", ["phone"])

        assert len(self.engine.context_history) == 2

    def test_clear_context(self):
        """Test clearing context history."""
        self.engine.update_context("happy", ["laptop"])
        self.engine.clear_context()

        assert len(self.engine.context_history) == 0


class TestRule:
    """Test suite for Rule dataclass."""

    def test_rule_creation(self):
        """Test creating a rule."""
        rule = Rule(
            emotion="happy",
            objects=["book"],
            recommendation="Keep reading!",
            priority=1
        )

        assert rule.emotion == "happy"
        assert rule.objects == ["book"]
        assert rule.recommendation == "Keep reading!"
        assert rule.priority == 1
