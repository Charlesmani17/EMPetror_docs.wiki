# Fall Detection Structure Guide

## 🎯 Main Entry Point

**`fall_detection.py`** is the **primary entry point** for the fall detection application. This is the file you run when you want to process images or videos for fall detection.

### How to Run:
```bash
# Process images
python fall_detection.py --images ./test_images

# Process video
python fall_detection.py --video ./test_video/fall_6.mp4

# Process with both models for comparison
python fall_detection.py --images ./test_images --model both

# Save results to CSV
python fall_detection.py --images ./test_images --output results.csv
```

## 📁 Repository Structure & Data Flow

```
fall_detection_env/
├── 📄 fall_detection.py          ← MAIN ENTRY POINT
├── 📄 demo-fall-detection.py     ← Simple demo script
├── 📄 demo-fall-detection-cmd.py ← Command-line demo
├── 📄 fall_detect.py             ← Legacy fall detection
├── 
├── 📁 ai_models/                 ← AI Model Files
│   ├── lite-model_movenet_singlepose_thunder_3.tflite
│   ├── posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite
│   └── pose_labels.txt
│
├── 📁 src/pipeline/              ← Core Pipeline Modules
│   ├── fall_detect.py            ← Main fall detection logic
│   ├── pose_engine.py            ← Pose estimation engine
│   ├── inference.py              ← TensorFlow inference
│   ├── movenet_model.py          ← MoveNet model wrapper
│   ├── posenet_model.py          ← PoseNet model wrapper
│   └── pose_base.py              ← Base pose classes
│
├── 📁 test_images/               ← Test Images
├── 📁 test_video/                ← Test Videos
├── 📁 fall_dataset/              ← Training Dataset
└── 📁 tests/                     ← Unit Tests
```

## 🔄 Execution Flow

### 1. **Command Line Entry** (`fall_detection.py`)
```
User Command → Argument Parser → Pipeline Initialization
```

### 2. **Pipeline Initialization**
```
FallDetectionPipeline.__init__()
├── Create ModelCache
├── Load ModelConfigs (MoveNet & PoseNet)
├── Validate model files exist
└── Set up parallel processing workers
```

### 3. **Image Processing Flow**
```
Image Directory → File Discovery → Parallel Processing → Results Collection
     ↓                ↓                    ↓                    ↓
  PIL Loading → Model Selection → Pose Estimation → DataFrame Output
```

### 4. **Video Processing Flow**
```
Video File → Frame Extraction → BGR→RGB Conversion → Pose Estimation → Results
     ↓              ↓                    ↓                    ↓              ↓
  OpenCV Read → Frame Skip → PIL Conversion → Model Inference → Visualization
```

## 🔗 Key Connections Between Files

### **Main Entry Point Connections:**
- **`fall_detection.py`** → **`src/pipeline/fall_detect.py`** (FallDetector class)
- **`fall_detection.py`** → **`src/pipeline/pose_engine.py`** (PoseEngine class)
- **`fall_detection.py`** → **`ai_models/`** (TensorFlow Lite models)

### **Pipeline Module Connections:**
- **`src/pipeline/fall_detect.py`** → **`src/pipeline/pose_engine.py`** (uses PoseEngine)
- **`src/pipeline/pose_engine.py`** → **`src/pipeline/movenet_model.py`** (MoveNet wrapper)
- **`src/pipeline/pose_engine.py`** → **`src/pipeline/posenet_model.py`** (PoseNet wrapper)
- **`src/pipeline/inference.py`** → **`ai_models/`** (loads TensorFlow Lite models)

## 📊 Data Flow Architecture

### **Image Processing Data Flow:**
```
Input Images → PIL Loading → Model Selection → Pose Estimation → Fall Detection → Results
     ↓              ↓              ↓              ↓              ↓              ↓
  File System → Image Objects → Model Cache → Keypoints → Angle Analysis → CSV/Visualization
```

### **Video Processing Data Flow:**
```
Video File → OpenCV Read → Frame Extraction → BGR→RGB → Pose Estimation → Batch Results
     ↓            ↓              ↓              ↓        ↓              ↓
  File System → VideoCapture → Frame Arrays → PIL Images → Keypoints → Visualization
```

## 🎯 Key Functions and Their Purposes

### **In `fall_detection.py` (Main Entry Point):**

1. **`main()`** - Orchestrates the entire pipeline
2. **`FallDetectionPipeline.process_images_parallel()`** - Parallel image processing
3. **`FallDetectionPipeline.process_video_streaming()`** - Memory-efficient video processing
4. **`ModelCache.get_or_create()`** - Caches models for performance
5. **`_process_single_image()`** - Processes individual images

### **In `src/pipeline/fall_detect.py` (Core Logic):**
1. **`FallDetector.fall_detect()`** - Main fall detection algorithm
2. **`FallDetector.find_keypoints()`** - Extracts pose keypoints
3. **`FallDetector.calculate_angle()`** - Calculates body angles
4. **`FallDetector.is_body_line_motion_downward()`** - Detects falling motion

### **In `src/pipeline/pose_engine.py` (Pose Estimation):**
1. **`PoseEngine.get_result()`** - Main pose estimation interface
2. **`PoseEngine.detect_poses()`** - Detects poses in images
3. **`PoseEngine.draw_kps()`** - Draws keypoints on images

## 🔧 Model Files and Their Purposes

### **AI Models Directory (`ai_models/`):**
- **`lite-model_movenet_singlepose_thunder_3.tflite`** - Google's MoveNet (faster, more accurate)
- **`posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite`** - TensorFlow's PoseNet (legacy)
- **`pose_labels.txt`** - Keypoint labels for pose estimation

### **Model Selection:**
- **MoveNet**: Recommended for most use cases (faster, more accurate)
- **PoseNet**: Legacy model, still supported for comparison

## 📈 Performance Features

### **Parallel Processing:**
- Uses `ThreadPoolExecutor` for concurrent image processing
- Configurable number of workers (default: 4)
- Thread-safe model caching

### **Memory Management:**
- Optional output image storage (saves memory)
- Streaming video processing (processes frames one by one)
- Garbage collection after processing
- Batch processing for videos (keeps only last N frames)

### **Caching:**
- Model instances cached in `ModelCache`
- Avoids reloading models for each image
- Thread-safe cache operations

## 🎨 Visualization and Output

### **Image Processing Output:**
- Side-by-side comparisons of different models
- Pose keypoints overlaid on images
- Performance metrics (inference time, success rate)

### **Video Processing Output:**
- Last few processed frames displayed
- Real-time processing feedback
- Batch results visualization

### **Data Export:**
- CSV format for detailed results
- Logging to both console and file
- Summary statistics

## 🧪 Testing and Development

### **Test Files:**
- **`tests/test_fall_prediction.py`** - Unit tests
- **`tests/run-tests.sh`** - Test runner script
- **`Demo.ipynb`** - Jupyter notebook demo

### **Demo Scripts:**
- **`demo-fall-detection.py`** - Simple image demo
- **`demo-fall-detection-cmd.py`** - Command-line demo

## 🚀 Getting Started

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Image Processing:**
   ```bash
   python fall_detection.py --images ./test_images
   ```

3. **Run Video Processing:**
   ```bash
   python fall_detection.py --video ./test_video/fall_6.mp4
   ```

4. **Compare Models:**
   ```bash
   python fall_detection.py --images ./test_images --model both
   ```

## 🔍 Debugging and Logging

- **Log Level Control:** Use `--log-level DEBUG` for detailed output
- **Log Files:** Check `fall_detection.log` for detailed logs
- **Error Handling:** Comprehensive error handling with detailed error messages
- **Performance Monitoring:** Inference time and processing time tracking

This repository provides a complete, production-ready fall detection system with high performance, memory efficiency, and comprehensive error handling. 

------------------------------------------------------------------------------------------------------------------------------------------------------

# Main Entry Point Reference Card

## 🎯 `fall_detection.py` - The Main Entry Point

This is the **primary file** you run to start the fall detection application.

## 🚀 Quick Start Commands

```bash
# Process images in a directory
python fall_detection.py --images ./test_images

# Process a video file
python fall_detection.py --video ./test_video/fall_6.mp4

# Compare both models (MoveNet vs PoseNet)
python fall_detection.py --images ./test_images --model both

# Save results to CSV
python fall_detection.py --images ./test_images --output results.csv

# Process with custom settings
python fall_detection.py --video ./test_video/fall_6.mp4 --model movenet --frame-skip 2 --batch-size 10
```

## 📋 Execution Flow Summary

### **Step 1: Command Line Parsing**
```python
# Lines 826-835: Parse arguments and validate inputs
parser = create_argument_parser()
args: Namespace = parser.parse_args()
```

### **Step 2: Pipeline Initialization**
```python
# Lines 720-722: Create the main pipeline
pipeline = FallDetectionPipeline(max_workers=args.workers)
```

### **Step 3: Image Processing (if --images specified)**
```python
# Lines 724-755: Process images in parallel
comparison_df = pipeline.process_images_parallel(args.images, ...)
```

### **Step 4: Video Processing (if --video specified)**
```python
# Lines 757-790: Process video with streaming
frames, scores = pipeline.process_single_model_video(args.video, ...)
```

### **Step 5: Cleanup and Exit**
```python
# Lines 792-811: Clean up resources
del pipeline
gc.collect()
```

## 🔗 Key Function Connections

### **Main Orchestrator Functions:**

1. **`main()`** (Lines 826-811)
   - **Purpose**: Main entry point that orchestrates everything
   - **Calls**: `FallDetectionPipeline`, `process_images_parallel()`, `process_single_model_video()`
   - **Output**: Console results, CSV files, visualizations

2. **`FallDetectionPipeline.__init__()`** (Lines 233-247)
   - **Purpose**: Initialize the pipeline with models and workers
   - **Calls**: `ModelCache`, `_get_model_configs()`
   - **Connects to**: `src/pipeline/fall_detect.py` and `src/pipeline/pose_engine.py`

3. **`process_images_parallel()`** (Lines 357-449)
   - **Purpose**: Process multiple images with multiple models in parallel
   - **Calls**: `_process_single_image()` for each image
   - **Uses**: `ThreadPoolExecutor` for parallel processing
   - **Output**: Pandas DataFrame with results

4. **`process_video_streaming()`** (Lines 532-611)
   - **Purpose**: Process video frames one by one (memory efficient)
   - **Calls**: `PoseEngine.get_result()` for each frame
   - **Uses**: OpenCV for video reading, PIL for image conversion
   - **Output**: Generator yielding (frame, scores, frame_number)

## 📊 Data Flow Through the Pipeline

### **For Images:**
```
Command Line → Argument Parser → Pipeline Init → Parallel Processing → Results DataFrame
     ↓              ↓                ↓                ↓                    ↓
  --images      → validate()    → ModelCache    → ThreadPoolExecutor → CSV/Console
```

### **For Videos:**
```
Command Line → Argument Parser → Pipeline Init → Video Streaming → Batch Results
     ↓              ↓                ↓                ↓                ↓
  --video       → validate()    → ModelCache    → OpenCV + PIL    → Visualization
```

## 🎯 Key Classes and Their Roles

### **`FallDetectionPipeline`** (Lines 221-727)
- **Role**: Main orchestrator class
- **Key Methods**:
  - `process_images_parallel()` - Parallel image processing
  - `process_video_streaming()` - Memory-efficient video processing
  - `process_single_model_video()` - Single model video processing

### **`ModelCache`** (Lines 162-220)
- **Role**: Thread-safe model caching
- **Key Methods**:
  - `get_or_create()` - Get cached model or create new one
  - `clear()` - Clean up cached models

### **`ModelConfig`** (Lines 106-136)
- **Role**: Configuration container for models
- **Connects to**: `ai_models/` directory
- **Key Methods**:
  - `validate()` - Check model files exist

## 🔧 Model Connections

### **Model Files Used:**
- **MoveNet**: `ai_models/lite-model_movenet_singlepose_thunder_3.tflite`
- **PoseNet**: `ai_models/posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite`
- **Labels**: `ai_models/pose_labels.txt`

### **Pipeline Module Connections:**
- **`src/pipeline/fall_detect.py`** ← `FallDetector` class (fall detection logic)
- **`src/pipeline/pose_engine.py`** ← `PoseEngine` class (pose estimation)
- **`src/pipeline/inference.py`** ← `TFInferenceEngine` (TensorFlow Lite loading)

## 📈 Performance Features

### **Parallel Processing:**
- Uses `ThreadPoolExecutor` for concurrent image processing
- Configurable workers (default: 4, max: CPU cores)
- Thread-safe model caching

### **Memory Management:**
- Optional output image storage (saves memory)
- Streaming video processing (processes frames one by one)
- Garbage collection after processing

### **Caching:**
- Model instances cached in `ModelCache`
- Avoids reloading models for each image
- Thread-safe cache operations

## 🎨 Output and Visualization

### **Console Output:**
- Processing progress and timing
- Success/failure statistics
- Performance metrics

### **File Output:**
- **CSV**: Detailed results with `--output` flag
- **Logs**: `fall_detection.log` for debugging
- **Visualizations**: Matplotlib plots (optional)

### **Visualization Features:**
- Side-by-side model comparisons
- Pose keypoints overlaid on images
- Video frame sequences

## 🚨 Error Handling

### **Comprehensive Error Handling:**
- File validation (images, videos, models)
- Model loading errors
- Processing failures
- Memory management
- Graceful cleanup

### **Logging Levels:**
- **INFO**: Default level with progress updates
- **DEBUG**: Detailed debugging information
- **WARNING**: Non-critical issues
- **ERROR**: Critical failures

## 🔍 Debugging Tips

### **Enable Debug Logging:**
```bash
python fall_detection.py --images ./test_images --log-level DEBUG
```

### **Check Log Files:**
```bash
tail -f fall_detection.log
```

### **Monitor Performance:**
- Watch inference time in output
- Check memory usage during video processing
- Use `--frame-skip` for faster video processing

This main entry point provides a complete, production-ready interface to the fall detection system with comprehensive error handling, performance optimization, and flexible output options. 