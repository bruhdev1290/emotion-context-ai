"""Configuration loader utility."""

from pathlib import Path
from typing import Union

import yaml


def load_config(config_path: Union[str, Path] = "config.yaml") -> dict:
    """
    Load configuration from a YAML file.

    Args:
        config_path: Path to the configuration file

    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)

    if not config_path.exists():
        print(f"Warning: Config file not found: {config_path}")
        return get_default_config()

    with open(config_path) as f:
        config = yaml.safe_load(f)

    return config


def get_default_config() -> dict:
    """
    Get default configuration.

    Returns:
        Default configuration dictionary
    """
    return {
        "camera": {
            "device_id": 0,
            "width": 640,
            "height": 480,
            "fps": 30
        },
        "emotion_detection": {
            "model": "fer",
            "confidence_threshold": 0.5
        },
        "object_detection": {
            "model": "yolov8n",
            "confidence_threshold": 0.5,
            "classes": None
        },
        "recommendation_engine": {
            "enabled": True,
            "context_window": 5,
            "rules_file": "rules.yaml"
        },
        "display": {
            "show_fps": True,
            "show_emotions": True,
            "show_objects": True,
            "show_recommendations": True,
            "font_scale": 0.6
        }
    }
