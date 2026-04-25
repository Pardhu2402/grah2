# 🎯 Multi-Target Detection & Tracking System

AI-enabled multi-target detection and tracking system for aerial surveillance under various environmental conditions. Designed for FPGA deployment.

## ✨ Features

| Feature | Specification |
|---------|--------------|
| **Multi-Target Tracking** | 250+ simultaneous targets |
| **Target Types** | Extended (vehicles, aircraft) & Point (drones, missiles) |
| **Occlusion Handling** | 10+ seconds recovery |
| **Target Speed** | Up to 100 pixels/frame |
| **Video Formats** | Full HD (1920×1080), HD (1280×720), 4K |
| **Environmental** | Day, Night, Foggy conditions |
| **IR Simulation** | RGB to thermal video conversion |

## 🚀 Quick Start

### Installation

```bash
# Navigate to project directory
cd multi_target_tracker

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Demo

```bash
# Run demo with synthetic targets (no video file needed)
python main.py --demo

# Run with IR simulation mode
python main.py --demo --ir-mode
```

### Running on Video

```bash
# Process a video file
python main.py --video path/to/video.mp4

# With IR simulation
python main.py --video surveillance.mp4 --ir-mode

# Export tracks to JSON
python main.py --video test.mp4 --export tracks.json
```

### Running on Webcam

```bash
# Use default camera
python main.py --camera 0
```

## 📁 Project Structure

```
multi_target_tracker/
├── main.py                 # Application entry point
├── requirements.txt        # Python dependencies
├── config/
│   └── default.yaml       # Default configuration
├── src/
│   ├── config.py          # Configuration management
│   ├── pipeline.py        # Main processing pipeline
│   ├── video/             # Video I/O modules
│   │   ├── video_input.py     # Multi-resolution input
│   │   ├── rgb_to_ir.py       # IR simulation
│   │   ├── preprocessor.py    # Frame preprocessing
│   │   └── video_logger.py    # Video recording
│   ├── detection/         # Detection algorithms
│   │   ├── background_subtractor.py  # MOG2/KNN
│   │   ├── motion_detector.py        # Optical flow
│   │   ├── centernet_lite.py         # Lightweight CNN
│   │   └── detector_fusion.py        # Multi-detector fusion
│   └── tracking/          # Tracking algorithms
│       ├── kalman_filter.py      # State estimation
│       ├── hungarian.py          # Optimal assignment
│       ├── byte_tracker.py       # Multi-object tracker
│       ├── occlusion_handler.py  # Occlusion recovery
│       └── track_manager.py      # Track management
├── models/                # Trained model weights
├── data/
│   ├── sample_videos/    # Test videos
│   └── logs/             # Video recordings
└── tests/                # Unit tests
```

## 🎮 Keyboard Controls

| Key | Action |
|-----|--------|
| `q` | Quit application |
| `p` | Pause/Resume |
| `s` | Save screenshot |

## ⚙️ Configuration

Edit `config/default.yaml` to customize:

```yaml
# Detection thresholds
detection:
  background_subtraction:
    enabled: true
    method: "MOG2"
  cnn:
    enabled: true
    confidence_threshold: 0.3

# Tracking parameters  
tracking:
  max_tracks: 300      # Support 250+ targets
  association:
    max_age: 300       # 10 seconds at 30fps

# Performance
performance:
  device: "mps"        # Use Apple Metal on M4
```

## 📊 Technical Specifications

### Detection Methods
- **Background Subtraction (MOG2/KNN)**: Fast moving object detection
- **Optical Flow (Farneback)**: Motion vector analysis
- **CenterNet-Lite**: Lightweight anchor-free detection
- **Fusion**: Weighted combination of all methods

### Tracking Algorithm
- **Kalman Filter**: State estimation with constant velocity model
- **Hungarian Algorithm**: Optimal detection-to-track assignment
- **ByteTrack**: Two-stage association for robust tracking

### FPGA Compatibility
- INT8 quantization support
- ONNX export: `detector.export_onnx("model.onnx")`
- Minimal floating-point operations

## 🔧 API Usage

```python
from src.pipeline import MultiTargetPipeline

# Create pipeline
pipeline = MultiTargetPipeline()

# Load video
pipeline.load_video("surveillance.mp4")

# Process frames
for result in pipeline.run():
    # Access detections and tracks
    print(f"Tracks: {len(result.tracks)}")
    print(f"FPS: {result.fps:.1f}")
    
    # Draw on frame
    from src.pipeline import draw_tracks
    display = draw_tracks(result.frame, result.tracks)

# Export data
pipeline.export_tracks("tracks.json")
```

## 📈 Performance (MacBook Air M4)

| Metric | Value |
|--------|-------|
| Processing FPS | 25-30 FPS at 1080p |
| Detection Latency | ~30ms per frame |
| Memory Usage | ~500MB |
| Max Tracks | 300+ targets |

## 🛠️ Requirements

- Python 3.10+
- OpenCV 4.8+
- PyTorch 2.1+ (for CNN detector)
- NumPy, SciPy
- PyQt5 (for GUI - future)

## 📜 License

This project is for research and development purposes.

## 🙏 Acknowledgments

- ByteTrack: [https://arxiv.org/abs/2110.06864](https://arxiv.org/abs/2110.06864)
- CenterNet: [https://arxiv.org/abs/1904.07850](https://arxiv.org/abs/1904.07850)
