"""
MAIN ENTRY POINT FOR FALL DETECTION SYSTEM
==========================================

This file serves as the primary interface for the Ambianic AI fall detection system.
It provides a high-level function that takes 2-3 consecutive images and determines
if a fall has occurred by analyzing pose changes between frames.

EXECUTION FLOW:
1. User calls Fall_prediction() with 2-3 PIL Image objects
2. Configuration is loaded (_fall_detect_config())
3. FallDetector is instantiated with model and parameters
4. Images are processed sequentially with time delays
5. Results are returned as a dictionary or None

CONNECTIONS TO OTHER MODULES:
- src/pipeline/fall_detect.py: Core fall detection logic (FallDetector class)
- src/pipeline/inference.py: TensorFlow model inference (TFInferenceEngine)
- src/pipeline/pose_engine.py: Pose estimation and keypoint detection
- ai_models/: Pre-trained PoseNet models and labels
"""

import os
import time

# Import the main fall detection class from the pipeline module
from src.pipeline.fall_detect import FallDetector


def _fall_detect_config():
    """
    CONFIGURATION SETUP FUNCTION
    ===========================
    
    This function sets up the configuration dictionary that initializes the
    FallDetector with the correct model paths and parameters.
    
    RETURNS:
        dict: Configuration containing:
            - model: Paths to TFLite and EdgeTPU models
            - labels: Path to pose labels file
            - top_k: Number of top detections to consider
            - confidence_threshold: Minimum confidence for fall detection
            - model_name: Type of model ('mobilenet' for PoseNet)
    
    MODEL FILES:
        - posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite: Main PoseNet model
        - posenet_mobilenet_v1_075_721_1281_quant_decoder_edgetpu.tflite: EdgeTPU optimized model
        - pose_labels.txt: Keypoint labels (nose, shoulders, hips, etc.)
    """
    
    # Get the directory where this script is located
    _dir = os.path.dirname(os.path.abspath(__file__))
    
    # Define paths to the AI models
    _good_tflite_model = os.path.join(
        _dir,
        'ai_models/posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite'
        )
    _good_edgetpu_model = os.path.join(
        _dir,
        'ai_models/posenet_mobilenet_v1_075_721_1281_quant_decoder_edgetpu.tflite'
        )
    _good_labels = 'ai_models/pose_labels.txt'
    
    # Create configuration dictionary
    config = {
        'model': {
            'tflite': _good_tflite_model,      # Standard TFLite model
            'edgetpu': _good_edgetpu_model,    # EdgeTPU optimized model (if available)
            },
        'labels': _good_labels,                # Keypoint labels file
        'top_k': 3,                           # Number of top detections
        'confidence_threshold': 0.6,           # Minimum confidence for fall detection
        'model_name':'mobilenet'              # Model type (PoseNet MobileNet)
    }
    return config


def Fall_prediction(img_1, img_2, img_3=None):
    """
    MAIN FALL DETECTION FUNCTION
    ============================
    
    This is the primary entry point for fall detection. It takes 2-3 consecutive
    images and analyzes pose changes to detect falls.
    
    PARAMETERS:
        img_1 (PIL.Image): First image in the sequence
        img_2 (PIL.Image): Second image in the sequence  
        img_3 (PIL.Image, optional): Third image in the sequence
    
    EXECUTION FLOW:
        1. Load configuration and initialize FallDetector
        2. Process first image (img_1)
        3. Wait for minimum time between frames (1 second)
        4. Process second image (img_2)
        5. If fall detected, return results
        6. If no fall and img_3 provided, process third image
        7. Return results or None if no fall detected
    
    RETURNS:
        dict or None: If fall detected, returns dictionary with:
            - category: 'FALL'
            - confidence: Confidence score (0-1)
            - angle: Angle of body change in degrees
            - keypoint_corr: Keypoint coordinates
        None: If no fall detected
    
    CALLS TO OTHER MODULES:
        - FallDetector.process_sample(): Processes each image
        - FallDetector.fall_detect(): Core fall detection logic
        - TFInferenceEngine: Runs PoseNet model inference
        - PoseEngine: Extracts keypoints from images
    """
    
    # Load configuration for the fall detector
    config = _fall_detect_config()
    result = None
    
    # Initialize the FallDetector with configuration
    # This creates instances of TFInferenceEngine and PoseEngine internally
    fall_detector = FallDetector(**config)

    def process_response(response):
        """
        HELPER FUNCTION: Process Response from FallDetector
        ==================================================
        
        This function extracts the inference result from the generator
        returned by FallDetector.process_sample().
        
        The response is a generator that yields dictionaries containing:
            - image: Original image
            - thumbnail: Annotated image with keypoints
            - inference_result: List of detections (falls)
            - inference_meta: Metadata about the detection
        """
        nonlocal result
        for res in response:
            result = res['inference_result']

    # PROCESS FIRST IMAGE
    # Calls: FallDetector.process_sample() -> FallDetector.fall_detect() -> 
    #        PoseEngine.detect_poses() -> TFInferenceEngine.infer()
    process_response(fall_detector.process_sample(image=img_1))
        
    # Wait for minimum time between frames (1 second)
    # This ensures enough time has passed for meaningful pose changes
    time.sleep(fall_detector.min_time_between_frames)
    
    # PROCESS SECOND IMAGE
    # This is where fall detection actually happens by comparing poses
    process_response(fall_detector.process_sample(image=img_2))
    
    # Check if fall was detected in the first two images
    if len(result) == 1:
        # Extract fall detection results
        category = result[0]['label']           # Should be 'FALL'
        confidence = result[0]['confidence']    # Confidence score (0-1)
        angle = result[0]['leaning_angle']      # Angle of body change
        keypoint_corr = result[0]['keypoint_corr']  # Keypoint coordinates

        # Create result dictionary
        dict_res = {}
        dict_res["category"] = category
        dict_res["confidence"] = confidence
        dict_res["angle"] = angle
        dict_res["keypoint_corr"] = keypoint_corr
        return dict_res

    else:
        # No fall detected in first two images, try with third image if provided
        if img_3:
            
            # Wait for minimum time between frames
            time.sleep(fall_detector.min_time_between_frames)
            
            # PROCESS THIRD IMAGE
            process_response(fall_detector.process_sample(image=img_3))

            # Check if fall was detected with the third image
            if len(result) == 1:

                # Extract fall detection results
                category = result[0]['label']
                confidence = result[0]['confidence']
                angle = result[0]['leaning_angle']
                keypoint_corr = result[0]['keypoint_corr']
                
                # Create result dictionary
                dict_res = {}
                dict_res["category"] = category
                dict_res["confidence"] = confidence
                dict_res["angle"] = angle
                dict_res["keypoint_corr"] = keypoint_corr
                return dict_res
        
    # No fall detected in any of the images
    return None
