20250726_0915

"""
Fall Detection using MoveNet and PoseNet models.

This module provides high-performance functionality to process images and videos 
for fall detection using pose estimation models with improved memory management,
caching, and parallel processing capabilities.
"""

import argparse
import concurrent.futures
import functools
import gc
import logging
import os
import time
import threading
from argparse import ArgumentParser, Namespace
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple, Union, Iterator

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# Local imports with better error handling
try:
    from src.pipeline.fall_detect import FallDetector
    from src.pipeline.pose_engine import PoseEngine
except ImportError as e:
    logging.error(f"Failed to import local modules: {e}")
    logging.error("Please ensure the src.pipeline modules are available in your Python path")
    raise

# Configure logging with better formatting
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('fall_detection.log', mode='a')
    ]
)
logger = logging.getLogger(__name__)

# Suppress TensorFlow and other verbose logs
os.environ.update({
    'TF_CPP_MIN_LOG_LEVEL': '3',
    'TF_ENABLE_ONEDNN_OPTS': '0'
})

# Constants
SUPPORTED_IMAGE_FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
SUPPORTED_VIDEO_FORMATS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv'}
DEFAULT_CONFIDENCE_THRESHOLD = 0.6
MAX_CONCURRENT_WORKERS = 4


class ModelType(Enum):
   
    MOVENET = "movenet"
    POSENET = "posenet"


@dataclass(frozen=True)
class ModelConfig:
    """configuration for pose estimation models."""
    model_path: str
    labels_path: str = 'ai_models/pose_labels.txt'
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    model_name: str = field(init=False)
    
    def __post_init__(self):
       
        if 'movenet' in self.model_path.lower():
            model_name = ModelType.MOVENET.value
        else:
            model_name = 'mobilenet'  
        object.__setattr__(self, 'model_name', model_name)
    
    def validate(self) -> None:
        """Validate model configuration."""
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        if not Path(self.labels_path).exists():
            logger.warning(f"Labels file not found: {self.labels_path}")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0.0 and 1.0")


@dataclass
class ProcessingResult:
    """Enhanced result of pose estimation processing."""
    image_path: str
    output_image: Optional[np.ndarray]  # Made optional to save memory
    scores: Dict[str, float]
    inference_time: float
    processing_time: float
    success: bool = True
    error_message: Optional[str] = None
    
    def __post_init__(self):
        """Add computed metrics."""
        if self.success and self.scores:
            self.scores['inference_time'] = self.inference_time
            self.scores['total_processing_time'] = self.processing_time


class ModelCache:
    """Thread-safe cache for model instances."""
    def __init__(self):
        self._cache: Dict[ModelType, Tuple[PoseEngine, FallDetector]] = {}
        self._lock = threading.Lock()

    def get_or_create(
        self, 
        model_type: ModelType, 
        config: ModelConfig
    ) -> Tuple[PoseEngine, FallDetector]:
        """Get cached model or create new one."""
        with self._lock:
            if model_type not in self._cache:
                logger.info(f"Initializing {model_type.value} model...")
                self._cache[model_type] = self._create_model(config)
                logger.info(f"{model_type.value} model cached successfully")
            return self._cache[model_type]
    
    @staticmethod
    def _create_model(config: ModelConfig) -> Tuple[PoseEngine, FallDetector]:
        """Create model instances."""
        fall_detector = FallDetector(
            model={'tflite': config.model_path},
            labels=config.labels_path,
            confidence_threshold=config.confidence_threshold,
            model_name=config.model_name
        )
        pose_engine = PoseEngine(fall_detector._tfengine, config.model_name)
        return pose_engine, fall_detector
    
    def clear(self) -> None:
        """Clear cache and free memory."""
        with self._lock:
            for pose_engine, fall_detector in self._cache.values():
                # Properly cleanup model resources
                try:
                    del pose_engine
                    del fall_detector
                except:
                    pass
            self._cache.clear()
            gc.collect()


class FallDetectionPipeline:
    """pipeline for fall detection processing with caching and parallel processing."""
    
    def __init__(self, max_workers: int = MAX_CONCURRENT_WORKERS):
        self._model_cache = ModelCache()
        self._max_workers = min(max_workers, os.cpu_count() or 1)
        self._configs = self._get_model_configs()
        
        # Validate configurations
        for config in self._configs.values():
            config.validate()
    
    def _get_model_configs(self) -> Dict[ModelType, ModelConfig]:
        """config for all supported models."""
        return {
            ModelType.MOVENET: ModelConfig(
                model_path='ai_models/lite-model_movenet_singlepose_thunder_3.tflite'
            ),
            ModelType.POSENET: ModelConfig(
                model_path='ai_models/posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite'
            )
        }
    
    @contextmanager
    def _video_capture(self, video_path: Union[str, Path]):
        """context manager for video capture with error handling."""
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        if video_path.suffix.lower() not in SUPPORTED_VIDEO_FORMATS:
            raise ValueError(f"Unsupported video format: {video_path.suffix}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Set buffer size for better performance
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        try:
            yield cap
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    def _process_single_image(
        self, 
        image_path: Path, 
        model_type: ModelType,
        save_output_image: bool = True
    ) -> ProcessingResult:
        """Process a single image with enhanced error handling and memory management."""
        start_total_time = time.perf_counter()
        
        try:
            # Validate image format
            if image_path.suffix.lower() not in SUPPORTED_IMAGE_FORMATS:
                raise ValueError(f"Unsupported image format: {image_path.suffix}")
            
            # Load image efficiently
            with Image.open(image_path) as image_src:
                # Get cached model
                config = self._configs[model_type]
                pose_engine, _ = self._model_cache.get_or_create(model_type, config)
                
                # Process image
                start_inference = time.perf_counter()
                _, output_image, scores, inference_time = pose_engine.get_result(image_src)
                actual_inference_time = time.perf_counter() - start_inference
                
                total_processing_time = time.perf_counter() - start_total_time
                
                return ProcessingResult(
                    image_path=image_path.name,
                    output_image=output_image if save_output_image else None,
                    scores=scores or {},
                    inference_time=actual_inference_time,
                    processing_time=total_processing_time,
                    success=True
                )
                
        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            return ProcessingResult(
                image_path=image_path.name,
                output_image=None,
                scores={},
                inference_time=0.0,
                processing_time=time.perf_counter() - start_total_time,
                success=False,
                error_message=str(e)
            )
    
    def _get_image_files(self, image_dir: Path) -> List[Path]:
        """Get all supported image files from directory."""
        image_files = [
            f for f in image_dir.iterdir() 
            if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_FORMATS
        ]
        return sorted(image_files)  # Sort for consistent processing order
    
    def process_images_parallel(
        self, 
        image_dir: Union[str, Path],
        save_output_images: bool = False
    ) -> pd.DataFrame:
        """
        Process images in parallel for better performance.
        
        Args:
            image_dir: Path to dir containing images
            save_output_images: Whether to save output images in memory
            
        Returns:
            df with results for all models and images
        """
        image_dir = Path(image_dir)
        if not image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        
        image_files = self._get_image_files(image_dir)
        if not image_files:
            logger.warning(f"No supported image files found in {image_dir}")
            return pd.DataFrame()
        
        logger.info(f"Processing {len(image_files)} images with {len(self._configs)} models...")
        
        comparison_data = []
        successful_results = {}
        
        # Create tasks for parallel processing
        tasks = [
            (image_path, model_type, save_output_images)
            for image_path in image_files
            for model_type in self._configs.keys()
        ]
        
        # Process in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            future_to_task = {
                executor.submit(self._process_single_image, *task): task
                for task in tasks
            }
            
            for future in concurrent.futures.as_completed(future_to_task):
                image_path, model_type, _ = future_to_task[future]
                
                try:
                    result = future.result()
                    
                    if result.success:
                        # Store for visualization
                        key = (image_path.name, model_type)
                        successful_results[key] = result
                        
                        # Add to comparison data
                        comparison_data.append({
                            'image': result.image_path,
                            'model': model_type.value,
                            'success': True,
                            **result.scores
                        })
                    else:
                        comparison_data.append({
                            'image': result.image_path,
                            'model': model_type.value,
                            'success': False,
                            'error': result.error_message
                        })
                        
                except Exception as e:
                    logger.error(f"Task failed for {image_path} with {model_type}: {e}")
        
        # Create visualizations for successful results
        if save_output_images:
            self._create_comparison_visualizations(successful_results)
        
        df = pd.DataFrame(comparison_data) if comparison_data else pd.DataFrame()
        self._log_processing_summary(df)
        
        return df
    
    def _create_comparison_visualizations(
        self, 
        results: Dict[Tuple[str, ModelType], ProcessingResult]
    ) -> None:
        """Create comparison visualizations for successful results."""
        # Group results by image
        image_results = {}
        for (image_name, model_type), result in results.items():
            if image_name not in image_results:
                image_results[image_name] = {}
            image_results[image_name][model_type] = result
        
        # Create visualizations for images with multiple model results
        for image_name, model_results in image_results.items():
            if len(model_results) > 1:
                self._visualize_single_image_comparison(image_name, model_results)
    
    def _visualize_single_image_comparison(
        self, 
        image_name: str, 
        results: Dict[ModelType, ProcessingResult]
    ) -> None:
        """Create visualization for a single image processed by multiple models."""
        try:
            num_models = len(results)
            fig, axes = plt.subplots(1, num_models + 1, figsize=(5 * (num_models + 1), 5))
            
            if num_models == 1:
                axes = [axes]
            
            # Load and show original image
           
            axes[0].text(0.5, 0.5, f"Original\n{image_name}", 
                        ha='center', va='center', transform=axes[0].transAxes)
            axes[0].set_title("Original Image")
            axes[0].axis("off")
            
            # Show model results
            for idx, (model_type, result) in enumerate(results.items(), 1):
                if result.output_image is not None:
                    axes[idx].imshow(result.output_image)
                    axes[idx].set_title(f"{model_type.value.title()}\n"
                                      f"Time: {result.inference_time:.3f}s")
                else:
                    axes[idx].text(0.5, 0.5, "No output\navailable", 
                                 ha='center', va='center', transform=axes[idx].transAxes)
                    axes[idx].set_title(f"{model_type.value.title()}")
                axes[idx].axis("off")
            
            plt.tight_layout()
            
            # FIX: Use block=True to prevent automatic re-running
            plt.show(block=True)
            plt.close(fig)  # Ensure figure is properly closed
            
        except Exception as e:
            logger.error(f"Error creating visualization for {image_name}: {e}")
    
    def _log_processing_summary(self, df: pd.DataFrame) -> None:
        """Log processing summary statistics."""
        if df.empty:
            logger.warning("No processing results to summarize")
            return
        
        total_processed = len(df)
        successful = df['success'].sum() if 'success' in df else total_processed
        failed = total_processed - successful
        
        logger.info(f"Processing Summary:")
        logger.info(f"  Total processed: {total_processed}")
        logger.info(f"  Successful: {successful}")
        logger.info(f"  Failed: {failed}")
        
        if 'inference_time' in df.columns and not df['inference_time'].isna().all():
            avg_inference_time = df['inference_time'].mean()
            logger.info(f"  Average inference time: {avg_inference_time:.3f}s")
    
    def process_video_streaming(
        self, 
        video_path: Union[str, Path], 
        model_type: ModelType = ModelType.MOVENET,
        frame_skip: int = 1,
        max_frames: Optional[int] = None
    ) -> Generator[Tuple[np.ndarray, Dict[str, float], int], None, None]:
        """
        Process video with streaming/generator approach for memory efficiency.
        
        Args:
            video_path: Path to video file
            model_type: Model to use for processing
            frame_skip: Process every Nth frame
            max_frames: Maximum frames to process (None for all)
            
        Yields:
            Tuple of (output_frame, scores, frame_number)
        """
        video_path = Path(video_path)
        
        if model_type not in self._configs:
            raise ValueError(f"Model {model_type} not available")
        
        config = self._configs[model_type]
        pose_engine, _ = self._model_cache.get_or_create(model_type, config)
        
        logger.info(f"Starting streaming video processing with {model_type.value}...")
        
        with self._video_capture(video_path) as cap:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            logger.info(f"Video info: {total_frames} frames, {fps:.2f} FPS")
            
            frame_count = 0
            processed_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Skip frames if specified
                if (frame_count - 1) % frame_skip != 0:
                    continue
                
                # Check max frames limit
                if max_frames and processed_count >= max_frames:
                    break
                
                try:
                    # Convert BGR to RGB for PIL
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_pil = Image.fromarray(frame_rgb)
                    
                    _, output_frame, scores, inference_time = pose_engine.get_result(frame_pil)
                    
                    processed_count += 1
                    
                    if processed_count % 10 == 0:
                        logger.info(f"Processed {processed_count} frames "
                                  f"({frame_count}/{total_frames} total frames)")
                    
                    yield output_frame, scores or {}, frame_count
                    
                except Exception as e:
                    logger.warning(f"Error processing frame {frame_count}: {e}")
                    continue
        
        logger.info(f"Video processing complete. Processed {processed_count} frames "
                   f"out of {total_frames} total frames.")
    
    def process_video_batch(
        self, 
        video_path: Union[str, Path], 
        model_type: ModelType = ModelType.MOVENET,
        batch_size: int = 10,
        frame_skip: int = 1
    ) -> Tuple[List[np.ndarray], List[Dict[str, float]]]:
        """
        Process video in batches for balanced memory usage and performance.
        
        Args:
            video_path: Path to video file
            model_type: Model to use for processing
            batch_size: Number of frames to keep in memory
            frame_skip: Process every Nth frame
            
        Returns:
            Tuple of (last batch of frames, corresponding scores)
        """
        frames = []
        scores = []
        
        for output_frame, frame_scores, frame_num in self.process_video_streaming(
            video_path, model_type, frame_skip
        ):
            frames.append(output_frame)
            scores.append(frame_scores)
            
            # Keep only last batch_size frames
            if len(frames) > batch_size:
                frames.pop(0)
                scores.pop(0)
        
        return frames, scores
    
    def process_single_model_video(
        self,
        video_path: Union[str, Path],
        model_type: ModelType,
        batch_size: int = 20,
        frame_skip: int = 1,
        show_visualization: bool = True
    ) -> Tuple[List[np.ndarray], List[Dict[str, float]]]:
        """
        Process video with a single model (optimized for single model use).
        
        Args:
            video_path: Path to video file
            model_type: Model to use for processing
            batch_size: Number of frames to keep in memory
            frame_skip: Process every Nth frame
            show_visualization: Whether to show visualization
            
        Returns:
            Tuple of (frames, scores)
        """
        logger.info(f"Processing video with {model_type.value}...")
        
        frames, scores = self.process_video_batch(
            video_path, 
            model_type,
            batch_size=batch_size,
            frame_skip=frame_skip
        )
        
        logger.info(f"{model_type.value} processing completed. "
                   f"Final batch contains {len(frames)} frames")
        
        # Show results if visualization enabled
        if show_visualization and frames:
            self._display_video_results(frames, model_type)
        
        return frames, scores
    
    def _display_video_results(self, frames: List[np.ndarray], model_type: ModelType) -> None:
        """Display video processing results with proper matplotlib handling."""
        try:
            # Simple display of last few frames
            display_count = min(6, len(frames))
            
            # Create figure with proper size
            fig, axes = plt.subplots(1, display_count, figsize=(15, 3))
            fig.suptitle(f'Video Processing Results - {model_type.value.title()}', fontsize=16)
            
            if display_count == 1:
                axes = [axes]
            
            for i in range(display_count):
                idx = len(frames) - display_count + i
                if frames[idx] is not None:
                    axes[i].imshow(frames[idx])
                    axes[i].set_title(f"Frame {idx + 1}")
                else:
                    axes[i].text(0.5, 0.5, "No frame", ha='center', va='center')
                    axes[i].set_title(f"Frame {idx + 1} (Error)")
                axes[i].axis("off")
            
            plt.tight_layout()
            
            # FIX: Use block=True and proper cleanup to prevent re-running
            plt.show(block=True)
            plt.close(fig)
            
            # Additional cleanup
            plt.clf()
            gc.collect()
            
        except Exception as e:
            logger.error(f"Error displaying video results: {e}")
    
    def __del__(self):
        """Cleanup resources."""
        try:
            if hasattr(self, '_model_cache'):
                self._model_cache.clear()
        except:
            pass


def create_argument_parser() -> ArgumentParser:
    """Create and configure enhanced argument parser."""
    parser = ArgumentParser(
        description="Optimized Fall Detection using MoveNet and PoseNet",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process images in parallel
    python fall_detection.py --images ./test_images --parallel
    
    # Process video with single model (recommended)
    python fall_detection.py --video ./test_video.mp4 --model movenet
    
    # Process video with frame skipping
    python fall_detection.py --video ./test_video.mp4 --frame-skip 2
    
    # Save results and enable debug logging
    python fall_detection.py --images ./test_images --output results.csv --log-level DEBUG
    
    # Process with specific number of workers
    python fall_detection.py --images ./test_images --workers 8
        """
    )
    
    parser.add_argument(
        "--images", 
        type=Path,
        help="Directory containing images to process"
    )
    
    parser.add_argument(
        "--video", 
        type=Path,
        help="Path to video file to process"
    )
    
    parser.add_argument(
        "--model",
        choices=['movenet', 'posenet', 'both'],
        default='movenet',
        help="Model to use for processing (default: movenet). Use 'both' for comparison."
    )
    
    parser.add_argument(
        "--output", 
        type=Path,
        help="Path to save results (CSV format)"
    )
    
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_CONCURRENT_WORKERS,
        help=f"Number of parallel workers (default: {MAX_CONCURRENT_WORKERS})"
    )
    
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=1,
        help="Process every Nth frame in video (default: 1)"
    )
    
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Maximum number of video frames to process"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Number of frames to keep in memory for video processing (default: 20)"
    )
    
    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="Disable visualization output"
    )
    
    parser.add_argument(
        "--log-level",
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help="Set logging level (default: INFO)"
    )
    
    return parser


# Remove the cached pipeline function that was causing issues
def main() -> None:
    """Main function with enhanced error handling and logging."""
    parser = create_argument_parser()
    args: Namespace = parser.parse_args()
    
    # Configure logging
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    
    if not args.images and not args.video:
        parser.error("At least one of --images or --video must be specified")
    
    start_time = time.perf_counter()
    pipeline = None
    
    try:
        # Initialize pipeline
        logger.info("Initializing optimized Fall Detection Pipeline...")
        pipeline = FallDetectionPipeline(max_workers=args.workers)
        
        # Process images if specified
        if args.images:
            logger.info("Processing images...")
            
            comparison_df = pipeline.process_images_parallel(
                args.images,
                save_output_images=not args.no_visualization
            )
            
            if not comparison_df.empty:
                print("\n" + "="*60)
                print("IMAGE PROCESSING RESULTS")
                print("="*60)
                
                # Display summary statistics
                if 'success' in comparison_df:
                    success_rate = comparison_df['success'].mean() * 100
                    print(f"Success Rate: {success_rate:.1f}%")
                
                if 'inference_time' in comparison_df:
                    avg_time = comparison_df['inference_time'].mean()
                    print(f"Average Inference Time: {avg_time:.3f}s")
                
                print("\nDetailed Results:")
                print(comparison_df.to_string(index=False))
                
                # Save results
                if args.output:
                    comparison_df.to_csv(args.output, index=False)
                    logger.info(f"Results saved to {args.output}")
            else:
                logger.warning("No image processing results to display")
        
        # Process video if specified
        if args.video:
            logger.info("Processing video...")
            
            # FIX: Process based on model selection
            if args.model == 'both':
                # Process with both models
                for model_type in ModelType:
                    try:
                        frames, scores = pipeline.process_single_model_video(
                            args.video,
                            model_type,
                            batch_size=args.batch_size,
                            frame_skip=args.frame_skip,
                            show_visualization=not args.no_visualization
                        )
                    except Exception as e:
                        logger.error(f"Error processing video with {model_type.value}: {e}")
            else:
                # Process with single model
                model_type = ModelType.MOVENET if args.model == 'movenet' else ModelType.POSENET
                try:
                    frames, scores = pipeline.process_single_model_video(
                        args.video,
                        model_type,
                        batch_size=args.batch_size,
                        frame_skip=args.frame_skip,
                        show_visualization=not args.no_visualization
                    )
                except Exception as e:
                    logger.error(f"Error processing video with {model_type.value}: {e}")
        
        total_time = time.perf_counter() - start_time
        logger.info(f"Pipeline completed successfully in {total_time:.2f} seconds")
        
    except KeyboardInterrupt:
        logger.info("Process interrupted by user")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        raise
    finally:
        # Cleanup
        if pipeline:
            try:
                del pipeline
                gc.collect()
            except:
                pass
        
        # Ensure all matplotlib figures are closed
        plt.close('all')


if __name__ == "__main__":
    main()