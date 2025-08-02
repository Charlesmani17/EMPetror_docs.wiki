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