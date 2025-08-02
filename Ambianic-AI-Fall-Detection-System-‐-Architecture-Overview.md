## 🏗️ System Architecture

The fall detection system is built as a modular pipeline that processes consecutive video frames to detect falls by analyzing pose changes. Here's the complete system architecture:

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   User Scripts  │    │  Main Interface  │    │  Core Pipeline  │
│                 │    │                  │    │                 │
│ • demo-fall-    │───▶│ • fall_prediction│───▶│ • FallDetector  │
│   detection.py  │    │   .py            │    │ • TFInference   │
│ • demo-fall-    │    │                  │    │   Engine        │
│   detection-    │    │                  │    │ • PoseEngine    │
│   cmd.py        │    │                  │    │                 │
│ • Demo.ipynb    │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                       ┌──────────────────┐    ┌─────────────────┐
                       │   AI Models      │    │   Data Flow     │
                       │                  │    │                 │
                       │ • PoseNet TFLite │    │ • Image Input   │
                       │ • EdgeTPU Models │    │ • Keypoint      │
                       │ • Labels         │    │   Detection     │
                       │                  │    │ • Pose Analysis │
                       │                  │    │ • Fall Detection│
                       └──────────────────┘    └─────────────────┘
```

## 📁 File Structure and Module Connections

### 1. **Entry Points** (User Interface Layer)
- **`demo-fall-detection.py`**: Simple example script
- **`demo-fall-detection-cmd.py`**: Command-line interface
- **`Demo.ipynb`**: Jupyter notebook for experimentation

### 2. **Main Interface** (API Layer)
- **`fall_prediction.py`**: Primary API function `Fall_prediction()`

### 3. **Core Pipeline** (Processing Layer)
- **`src/pipeline/fall_detect.py`**: `FallDetector` class
- **`src/pipeline/inference.py`**: `TFInferenceEngine` class
- **`src/pipeline/pose_engine.py`**: `PoseEngine` class
- **`src/pipeline/posenet_model.py`**: PoseNet model wrapper
- **`src/pipeline/movenet_model.py`**: MoveNet model wrapper

### 4. **AI Models** (Model Layer)
- **`ai_models/posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite`**: Main PoseNet model
- **`ai_models/posenet_mobilenet_v1_075_721_1281_quant_decoder_edgetpu.tflite`**: EdgeTPU optimized model
- **`ai_models/pose_labels.txt`**: Keypoint labels

## 🔄 Data Flow and Execution Sequence

### **Step 1: User Input**
```python
# User calls the main function with 2-3 consecutive images
response = Fall_prediction(img1, img2, img3)
```

### **Step 2: Configuration Setup**
```python
# _fall_detect_config() loads model paths and parameters
config = {
    'model': {
        'tflite': 'path/to/posenet_model.tflite',
        'edgetpu': 'path/to/edgetpu_model.tflite'
    },
    'labels': 'ai_models/pose_labels.txt',
    'confidence_threshold': 0.6,
    'model_name': 'mobilenet'
}
```

### **Step 3: FallDetector Initialization**
```python
# Creates instances of:
# - TFInferenceEngine: Handles TensorFlow model inference
# - PoseEngine: Handles pose estimation and keypoint detection
fall_detector = FallDetector(**config)
```

### **Step 4: Image Processing Pipeline**
For each image, the following sequence occurs:

```
Image Input
    ↓
FallDetector.process_sample()
    ↓
FallDetector.fall_detect()
    ↓
PoseEngine.detect_poses()
    ↓
TFInferenceEngine.infer()
    ↓
PoseNet Model Inference
    ↓
Keypoint Extraction
    ↓
Pose Analysis
    ↓
Fall Detection Logic
    ↓
Result Output
```

## 🔧 Key Components Explained

### **1. FallDetector Class** (`src/pipeline/fall_detect.py`)

**Purpose**: Core fall detection logic that compares poses between frames.

**Key Methods**:
- `process_sample()`: Main entry point for processing images
- `fall_detect()`: Core fall detection algorithm
- `find_keypoints()`: Extracts keypoints using PoseEngine
- `calculate_angle()`: Calculates angles between body parts
- `find_changes_in_angle()`: Detects significant pose changes

**Fall Detection Algorithm**:
1. Extract keypoints (shoulders, hips) from current frame
2. Compare with previous frame's keypoints
3. Calculate angle changes between shoulder-hip lines
4. Apply heuristics to determine if changes indicate a fall
5. Return fall detection result with confidence score

### **2. TFInferenceEngine Class** (`src/pipeline/inference.py`)

**Purpose**: Wrapper around TensorFlow Lite for model inference.

**Key Features**:
- Supports both TFLite and EdgeTPU models
- Handles model loading and tensor operations
- Provides unified interface for different model types

**Methods**:
- `infer()`: Runs model inference
- `set_tensor()`: Sets input tensors
- `get_tensor()`: Gets output tensors

### **3. PoseEngine Class** (`src/pipeline/pose_engine.py`)

**Purpose**: High-level interface for pose estimation.

**Key Methods**:
- `detect_poses()`: Detects poses in images
- `get_result()`: Returns pose detection results
- `draw_kps()`: Draws keypoints on images

**Supported Models**:
- PoseNet MobileNet
- MoveNet

## 📊 Data Structures

### **Keypoint Detection Result**
```python
class Keypoint:
    k: str          # Keypoint name (e.g., 'left shoulder')
    yx: tuple       # (y, x) coordinates
    score: float    # Confidence score

class Pose:
    keypoints: List[Keypoint]  # List of 17 keypoints
    score: float               # Overall pose confidence
```

### **Fall Detection Result**
```python
{
    'category': 'FALL',           # Detection category
    'confidence': 0.85,           # Confidence score (0-1)
    'angle': 75.2,               # Angle of body change (degrees)
    'keypoint_corr': {...}        # Keypoint coordinates
}
```

## ⚙️ Configuration Parameters

### **Model Configuration**
- **confidence_threshold**: 0.6 (minimum confidence for fall detection)
- **top_k**: 3 (number of top detections to consider)
- **model_name**: 'mobilenet' (PoseNet MobileNet)

### **Timing Parameters**
- **min_time_between_frames**: 1 second (minimum time between frames)
- **max_time_between_frames**: 10 seconds (maximum time between frames)

### **Fall Detection Parameters**
- **_fall_factor**: 60 degrees (angle threshold for fall detection)

## 🔍 Keypoint Detection

The system detects 17 keypoints per person:
```
nose, left eye, right eye, left ear, right ear,
left shoulder, right shoulder, left elbow, right elbow,
left wrist, right wrist, left hip, right hip,
left knee, right knee, left ankle, right ankle
```

For fall detection, it focuses on:
- **Left shoulder** and **Left hip**
- **Right shoulder** and **Right hip**

## 🎯 Fall Detection Logic

1. **Pose Extraction**: Extract keypoints from current frame
2. **Angle Calculation**: Calculate angles between shoulder-hip lines
3. **Motion Analysis**: Check if body motion is downward
4. **Change Detection**: Compare angles with previous frames
5. **Fall Scoring**: Apply heuristics to determine fall probability
6. **Threshold Check**: Compare score against confidence threshold

## 🚀 Usage Examples

### **Basic Usage**
```python
from PIL import Image
from fall_prediction import Fall_prediction

# Load images
img1 = Image.open("frame1.png")
img2 = Image.open("frame2.png")
img3 = Image.open("frame3.png")

# Detect fall
result = Fall_prediction(img1, img2, img3)

if result:
    print(f"Fall detected! Confidence: {result['confidence']}")
else:
    print("No fall detected")
```

### **Command Line Usage**
```bash
python demo-fall-detection-cmd.py \
    --image_1 frame1.png \
    --image_2 frame2.png \
    --image_3 frame3.png
```

## 🔧 Testing and Validation

### **Test Files**
- **`tests/test_fall_prediction.py`**: Unit tests for main function
- **`tests/pipeline/test_fall_detect_*.py`**: Pipeline component tests
- **`tests/run-tests.sh`**: Test runner script

### **Sample Data**
- **`Images/`**: Sample images for testing
- **`videos/`**: Sample videos for frame extraction
- **`fall_dataset/`**: Training and validation datasets

## 📈 Performance Considerations

1. **Model Selection**: EdgeTPU models for faster inference on compatible hardware
2. **Frame Timing**: Minimum 1-second intervals between frames for meaningful pose changes
3. **Confidence Thresholds**: Adjustable based on application requirements
4. **Memory Usage**: Efficient tensor operations and image processing

This architecture provides a robust, modular system for fall detection that can be easily extended, tested, and deployed in various environments. 



🎯 Key Insights About the System

Main Entry Point: fall_prediction.py
Primary Function: Fall_prediction(img_1, img_2, img_3=None)
Purpose: Takes 2-3 consecutive images and detects falls
Returns: Dictionary with fall detection results or None


Execution Flow:
Configuration Setup → Loads model paths and parameters
FallDetector Initialization → Creates inference and pose engines
Image Processing → Sequential processing with time delays
Fall Detection → Pose comparison and heuristic analysis
Result Output → Returns detection results


Key Modules:
FallDetector (src/pipeline/fall_detect.py): Core fall detection logic
TFInferenceEngine (src/pipeline/inference.py): TensorFlow model inference
PoseEngine (src/pipeline/pose_engine.py): Pose estimation and keypoint detection


Data Flow:
Images → FallDetector → PoseEngine → TFInferenceEngine → PoseNet Model → Keypoints → Fall Analysis → Results