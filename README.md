# Road Monitoring Pipeline

A modular computer vision pipeline for processing dual camera feeds on Raspberry Pi, designed for road monitoring with object detection (back camera) and defect detection (front camera). This pipeline handles frame extraction, similarity detection, and intelligent frame selection to minimize redundant model inference.

## Features

- **Dual Camera Support**: Process two camera streams simultaneously (back and front cameras)
- **Intelligent Frame Selection**: Uses similarity detection to avoid redundant classifications
  - Skip similar frames (scene hasn't changed)
  - Confirm detections when similar frames persist
  - Detect scene changes for new classifications
- **Flexible Embedding Methods**:
  - Perceptual hashing (fast, lightweight)
  - CNN features (accurate, requires TensorFlow)
  - Hybrid approach
- **Raspberry Pi Ready**: Structure supports Pi Camera Module 3 (PiCamera2)
- **Configurable**: All parameters in YAML config file
- **Modular Design**: Easy to integrate your trained models

## Project Structure

```
cameras/
├── config.yaml                 # Configuration file
├── camera_capture.py          # Video/camera capture module
├── embedding_extractor.py     # Embedding extraction (hash/CNN)
├── similarity_detector.py     # Similarity detection & frame selection
├── pipeline.py                # Main pipeline orchestration
├── example_usage.py           # Example scripts
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── test_videos/               # (Create this) Test video files
│   ├── back_camera.mp4
│   └── front_camera.mp4
└── selected_frames/           # (Auto-created) Output directory
    ├── back_camera/
    ├── front_camera/
    └── metadata.json
```

## Installation

### Basic Installation (For Testing with Video Files)

```bash
# Clone or navigate to project directory
cd cameras

# Install dependencies
pip install -r requirements.txt
```

### Raspberry Pi Installation

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install Python dependencies
pip install opencv-python numpy PyYAML imagehash Pillow

# Install PiCamera2 (for Raspberry Pi Camera Module 3)
sudo apt install -y python3-picamera2

# Optional: Install TensorFlow Lite for CNN features
pip install tflite-runtime
# OR for full TensorFlow (larger):
pip install tensorflow-aarch64
```

## Configuration

Edit `config.yaml` to configure the pipeline:

### Key Parameters

```yaml
# Camera sources (video files for testing, camera index for Pi)
cameras:
  back_camera:
    source: "test_videos/back_camera.mp4"  # Or 0 for Pi camera
    detection_classes: ["Bicycle", "Bus", "Car", "Motorbike", "Person", "Sign", "Truck"]

  front_camera:
    source: "test_videos/front_camera.mp4"  # Or 1 for second camera
    detection_classes: ["Bumps", "Potholes", "Cracks"]

# Frame extraction rate
frame_processing:
  extraction_fps: 5  # Extract 5 frames per second

# Embedding method
embedding:
  method: "perceptual_hash"  # Options: "perceptual_hash", "cnn_features", "hybrid"
  hash_size: 16

# Similarity detection
similarity:
  threshold: 0.85  # Skip inference if similarity > 0.85
  persistence_frames: 3  # Confirm detection after 3 similar frames
  sliding_window_size: 5
```

### Raspberry Pi Specific

When deploying to Raspberry Pi:

1. Update camera sources in `config.yaml`:
```yaml
cameras:
  back_camera:
    source: 0  # Use camera index instead of video file
```

2. Enable PiCamera2:
```yaml
raspberry_pi:
  use_picamera2: true
```

3. Uncomment PiCamera2 code in `camera_capture.py` (lines 111-130)

## Usage

### Quick Start

```bash
# Run with default settings (Example 1)
python example_usage.py --example 1

# Run with visualization (Example 3)
python example_usage.py --example 3

# Run with statistics monitoring (Example 5)
python example_usage.py --example 5
```

### Basic Usage in Your Code

```python
from pipeline import RoadMonitoringPipeline

# Initialize pipeline
with RoadMonitoringPipeline('config.yaml') as pipeline:

    while True:
        # Get next frame that needs classification
        frame_for_classification = pipeline.get_next_frame_for_classification(timeout=1.0)

        if frame_for_classification:
            frame_data = frame_for_classification.frame_data
            analysis = frame_for_classification.analysis

            # Access frame and metadata
            frame = frame_data.frame  # numpy array (BGR)
            camera_name = frame_data.camera_name  # "back_camera" or "front_camera"

            # PLUG IN YOUR MODEL HERE
            if camera_name == "back_camera":
                detections = your_back_camera_model.predict(frame)
                print(f"Detected: {detections}")

            elif camera_name == "front_camera":
                defects = your_front_camera_model.predict(frame)
                print(f"Defects: {defects}")
```

### Integration with Your Models

The pipeline provides frames that need classification through `get_next_frame_for_classification()`. Each frame includes:

- `frame_data.frame`: The actual image (numpy array, BGR format)
- `frame_data.camera_name`: Which camera ("back_camera" or "front_camera")
- `frame_data.frame_number`: Frame sequence number
- `frame_data.timestamp`: Capture timestamp
- `analysis.reason`: Why this frame was selected ("scene_change", "confirmed_detection", "first_frame")
- `analysis.similarity_score`: Similarity to previous frame (0-1)

```python
# Example integration
frame_for_classification = pipeline.get_next_frame_for_classification()

if frame_for_classification:
    frame = frame_for_classification.frame_data.frame
    camera = frame_for_classification.frame_data.camera_name

    # Route to appropriate model
    if camera == "back_camera":
        # Your back camera model (objects: Bicycle, Bus, Car, etc.)
        predictions = back_model.predict(frame)

    elif camera == "front_camera":
        # Your front camera model (defects: Bumps, Potholes, Cracks)
        predictions = front_model.predict(frame)
```

## Testing with Video Files

1. **Create test videos directory**:
```bash
mkdir test_videos
```

2. **Add your test videos**:
   - Place `back_camera.mp4` and `front_camera.mp4` in `test_videos/`
   - Or update paths in `config.yaml`

3. **Run the pipeline**:
```bash
python example_usage.py --example 3
```

4. **Check outputs**:
   - Selected frames: `selected_frames/back_camera/` and `selected_frames/front_camera/`
   - Metadata: `selected_frames/metadata.json`

## Testing Individual Modules

### Test Camera Capture
```bash
python camera_capture.py test_videos/back_camera.mp4
```

### Test Embedding Extraction
```bash
# Requires a test image
python embedding_extractor.py test_image.jpg
```

### Test Similarity Detection
```bash
python similarity_detector.py
```

## Performance Optimization

### Frame Reduction
The pipeline typically reduces frames needing classification by **70-90%** depending on:
- Video content (static vs dynamic scenes)
- `similarity_threshold` (higher = more aggressive filtering)
- `persistence_frames` (higher = fewer confirmations)

### Tuning Parameters

**For faster processing (fewer classifications)**:
```yaml
similarity:
  threshold: 0.90  # Higher threshold
  persistence_frames: 5  # More frames needed to confirm
```

**For better detection (more classifications)**:
```yaml
similarity:
  threshold: 0.75  # Lower threshold
  persistence_frames: 2  # Fewer frames to confirm
```

### Raspberry Pi Optimization

1. **Use perceptual hashing** (avoid CNN features on Pi):
```yaml
embedding:
  method: "perceptual_hash"
```

2. **Reduce resolution** if needed:
```yaml
frame_processing:
  camera_resolution:
    width: 320
    height: 240
```

3. **Lower extraction FPS**:
```yaml
frame_processing:
  extraction_fps: 3  # Instead of 5
```

## Output

### Selected Frames
Frames that need classification are saved to `selected_frames/`:
```
selected_frames/
├── back_camera/
│   ├── frame_000000_first_frame.jpg
│   ├── frame_000015_scene_change.jpg
│   └── frame_000032_confirmed_detection.jpg
└── front_camera/
    └── ...
```

### Metadata
Complete processing metadata in `selected_frames/metadata.json`:
```json
[
  {
    "frame_number": 0,
    "camera_name": "back_camera",
    "timestamp": 1234567890.12,
    "similarity_score": null,
    "should_classify": true,
    "persistence_count": 0,
    "reason": "first_frame"
  },
  {
    "frame_number": 15,
    "camera_name": "back_camera",
    "timestamp": 1234567893.12,
    "similarity_score": 0.62,
    "should_classify": true,
    "persistence_count": 0,
    "reason": "scene_change"
  }
]
```

## Architecture

### Frame Processing Flow

```
Camera Feed → Frame Extraction (at target FPS)
                    ↓
            Embedding Extraction
            (Perceptual Hash / CNN)
                    ↓
            Similarity Comparison
            (with sliding window)
                    ↓
            Decision Logic:
            - Scene changed? → Classify
            - Similar frames persist? → Classify (confirm)
            - Otherwise → Skip
                    ↓
        [Queue of frames for classification]
                    ↓
            YOUR MODEL INFERENCE
```

### Key Components

1. **CameraCapture** (`camera_capture.py`):
   - Captures frames from video file or camera
   - Threaded capture at configurable FPS
   - Pi Camera Module 3 ready

2. **EmbeddingExtractor** (`embedding_extractor.py`):
   - Perceptual hashing (imagehash)
   - CNN features (TensorFlow/Keras)
   - Hybrid approach

3. **SimilarityDetector** (`similarity_detector.py`):
   - Compares frame embeddings
   - Tracks similarity in sliding window
   - Implements frame selection logic

4. **RoadMonitoringPipeline** (`pipeline.py`):
   - Orchestrates all components
   - Manages dual camera streams
   - Provides classification queue

## Troubleshooting

### "Failed to open video source"
- Check video file path in `config.yaml`
- Ensure video files exist in `test_videos/`
- For cameras, verify camera index (0, 1, etc.)

### "TensorFlow not available"
- If using CNN features, install TensorFlow:
  ```bash
  pip install tensorflow
  ```
- Or switch to perceptual hash in `config.yaml`:
  ```yaml
  embedding:
    method: "perceptual_hash"
  ```

### Low frame reduction rate
- Increase `similarity_threshold` (e.g., 0.90)
- Increase `persistence_frames` (e.g., 5)
- Check if video has rapidly changing scenes

### High memory usage
- Reduce `sliding_window_size`
- Reduce `max_queue_size`
- Use perceptual hash instead of CNN features

## Raspberry Pi Deployment

### Hardware Setup
1. Connect Pi Camera Module 3 to CSI port
2. Enable camera: `sudo raspi-config` → Interface Options → Camera

### Software Setup
```bash
# Install system dependencies
sudo apt update
sudo apt install -y python3-opencv python3-numpy python3-picamera2

# Install Python packages
pip3 install PyYAML imagehash Pillow
```

### Configuration
1. Update `config.yaml`:
   - Set `use_picamera2: true`
   - Set camera sources to indices (0, 1)

2. Uncomment PiCamera2 code in `camera_capture.py`

### Run on Pi
```bash
python3 pipeline.py config.yaml
```

## Examples Included

Run examples with: `python example_usage.py --example <number>`

1. **Basic Usage**: Simple frame processing and classification queue
2. **Context Manager**: Using `with` statement (recommended)
3. **Visualization**: Display selected frames with OpenCV
4. **Model Integration**: Stub showing where to plug in your models
5. **Statistics Monitoring**: Real-time statistics display

## Next Steps

1. **Test with your videos**:
   - Add test videos to `test_videos/`
   - Run example 3 to visualize selected frames
   - Adjust parameters in `config.yaml`

2. **Integrate your models**:
   - Use example 4 as a template
   - Replace stub code with your model inference
   - Handle back camera (objects) and front camera (defects) separately

3. **Deploy to Raspberry Pi**:
   - Follow Pi deployment instructions above
   - Test with Pi cameras
   - Optimize parameters for real-time performance
