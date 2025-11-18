# Emotion & Context-Aware AI System

Build an intelligent camera system capable of detecting human emotions, recognizing nearby objects, and providing adaptive recommendations based on the detected scene

## Features

- **Emotion Detection** - Recognizes facial expressions and emotional states using FER or DeepFace
- **Object Detection** - Identifies objects in the camera frame using YOLOv8
- **Recommendation Engine** - Provides context-aware suggestions based on detected emotions and objects

## Project Structure

```
emotionContext/
├── main.py                    # Main application entry point
├── config.yaml                # System configuration
├── rules.yaml                 # Recommendation rules
├── requirements.txt           # Python dependencies
├── src/
│   ├── __init__.py
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── emotion_detector.py    # Emotion detection module
│   │   └── object_detector.py     # Object detection module
│   ├── engine/
│   │   ├── __init__.py
│   │   └── recommendation_engine.py  # Recommendation engine
│   └── utils/
│       ├── __init__.py
│       ├── camera.py              # Camera handling
│       ├── config_loader.py       # Configuration utilities
│       └── visualizer.py          # Visualization utilities
└── tests/
    ├── __init__.py
    └── test_recommendation_engine.py
```

## Installation

### Prerequisites

- Python 3.10+
- Webcam
- (Optional) NVIDIA GPU with CUDA for faster inference

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd [your folder name]
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
   On Windows
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the System

```bash
python main.py
```

### Command Line Options

```bash
python main.py --config custom_config.yaml  # Use custom config
python main.py --test                        # Run in test mode
```

### Controls

- Press `q` to quit
- Press `s` to save a screenshot

## Configuration

Edit `config.yaml` to customize:

- Camera settings (device, resolution, FPS)
- Emotion detection model and threshold
- Object detection model and classes
- Display options

## Customizing Recommendations

Edit `rules.yaml` to add custom recommendation rules:

```yaml
rules:
  - emotion: happy
    objects: [book]
    recommendation: "Great mood for learning!"
    priority: 1
```

## Development

### Running Tests

```bash
pytest tests/
```

### TODO Items for Workshop

The skeleton code has `TODO` comments marking areas that need implementation:

1. **Emotion Detection** (`src/detectors/emotion_detector.py`)
   - Implement actual FER/DeepFace model loading
   - Implement detection logic

2. **Object Detection** (`src/detectors/object_detector.py`)
   - Implement YOLOv8 model loading
   - Implement detection logic

3. **Recommendation Engine** (`src/engine/recommendation_engine.py`)
   - Enhance temporal context analysis
   - Add ML-based recommendations

4. **Main Application** (`main.py`)
   - Implement test mode with mock data
   - Add logging

## Team Contributions

- **Team Member**: Emotion detection
- **Team Member**: Object detection
- **Team Member**: Recommendation engine
- **Team Member**: Integration & UI

## License

MIT License
