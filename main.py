#!/usr/bin/env python3
"""
Emotion & Context-Aware AI System

Main application entry point that orchestrates emotion detection,
object detection, and context-aware recommendations.
"""

import argparse
import sys
from pathlib import Path

import cv2

from src.detectors import EmotionDetector, ObjectDetector, EyeStateDetector
from src.engine import RecommendationEngine
from src.engine.recommendation_engine import Recommendation
from src.utils import Camera, load_config, Visualizer


class EmotionContextSystem:
    """
    Main system class that orchestrates all components.
    """

    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the system.

        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)

        # Initialize components
        self.camera = Camera(**self.config["camera"])
        self.emotion_detector = EmotionDetector(
            model_name=self.config["emotion_detection"]["model"],
            confidence_threshold=self.config["emotion_detection"]["confidence_threshold"]
        )
        self.object_detector = ObjectDetector(
            model_name=self.config["object_detection"]["model"],
            confidence_threshold=self.config["object_detection"]["confidence_threshold"],
            classes=self.config["object_detection"]["classes"]
        )
        # Eye state detector for drowsiness
        self.eye_detector = EyeStateDetector()
        self.recommendation_engine = RecommendationEngine(
            rules_file=self.config["recommendation_engine"]["rules_file"]
        )
        self.visualizer = Visualizer(
            font_scale=self.config["display"]["font_scale"]
        )

        # Display settings
        self.display_config = self.config["display"]

    def initialize(self) -> bool:
        """
        Initialize all components.

        Returns:
            True if initialization successful
        """
        print("Initializing Emotion & Context-Aware AI System...")

        # Load models
        try:
            self.emotion_detector.load_model()
            self.object_detector.load_model()
            # Load eye-state models (Haar cascades)
            self.eye_detector.load_model()
        except Exception as e:
            print(f"Error loading models: {e}")
            return False

        # Open camera
        if not self.camera.open():
            return False

        print("System initialized successfully!")
        return True

    def process_frame(self, frame):
        """
        Process a single frame through all detection pipelines.

        Args:
            frame: Input BGR frame

        Returns:
            Tuple of (emotions, objects, recommendation)
        """
        # Run detections
        emotions = self.emotion_detector.detect(frame)
        objects = self.object_detector.detect(frame)

        # Get dominant emotion
        dominant_emotion = self.emotion_detector.get_dominant_emotion(emotions)

        # Get object labels
        object_labels = self.object_detector.get_detected_labels(objects)

        # Update context and get recommendation
        self.recommendation_engine.update_context(dominant_emotion, object_labels)
        recommendation = self.recommendation_engine.get_recommendation(
            dominant_emotion, object_labels
        )

        # Eye closure heuristic: recommend rest if eyes closed for a while
        eye_state = self.eye_detector.detect(frame)
        if eye_state.drowsy:
            # Override with high-priority drowsiness recommendation
            rec_text = "Eyes appear closed. Consider a short rest or nap."
            recommendation = Recommendation(
                text=rec_text,
                priority=0,
                emotion=dominant_emotion or "neutral",
                matched_objects=[],
                confidence=1.0,
            )

        return emotions, objects, recommendation

    def run(self) -> None:
        """
        Run the main application loop.
        """
        if not self.initialize():
            print("Failed to initialize system")
            sys.exit(1)

        print("\nStarting main loop...")
        print("Press 'q' to quit, 's' to save screenshot")

        try:
            while True:
                # Read frame
                ret, frame = self.camera.read()
                if not ret:
                    print("Failed to read frame")
                    break

                # Process frame
                emotions, objects, recommendation = self.process_frame(frame)

                # Visualize results
                annotated_frame = self.visualizer.draw_all(
                    frame,
                    emotions,
                    objects,
                    recommendation,
                    show_fps=self.display_config["show_fps"],
                    show_emotions=self.display_config["show_emotions"],
                    show_objects=self.display_config["show_objects"],
                    show_recommendations=self.display_config["show_recommendations"]
                )

                # Display frame
                cv2.imshow("Emotion & Context-Aware AI", annotated_frame)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save screenshot
                    screenshot_path = f"screenshot_{int(cv2.getTickCount())}.png"
                    cv2.imwrite(screenshot_path, annotated_frame)
                    print(f"Screenshot saved: {screenshot_path}")

        except KeyboardInterrupt:
            print("\nInterrupted by user")

        finally:
            self.cleanup()

    def cleanup(self) -> None:
        """Clean up resources."""
        print("\nCleaning up...")
        self.camera.release()
        cv2.destroyAllWindows()
        print("System shut down successfully")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Emotion & Context-Aware AI System"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run in test mode with mock data"
    )

    args = parser.parse_args()

    # Create and run system
    system = EmotionContextSystem(config_path=args.config)

    if args.test:
        print("Running in test mode...")
        # TODO: Implement test mode with mock data
        if system.initialize():
            print("Test initialization successful!")
            system.cleanup()
    else:
        system.run()


if __name__ == "__main__":
    main()
