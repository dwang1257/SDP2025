"""
Road Monitoring Pipeline
Orchestrates the complete dual-camera frame processing pipeline.
"""

import cv2
import numpy as np
import yaml
import json
import time
import threading
from pathlib import Path
from typing import Dict, Optional, List
from queue import Queue, Empty
from dataclasses import asdict
import logging

from camera_capture import CameraCapture, FrameData
from embedding_extractor import create_extractor, EmbeddingExtractor
from similarity_detector import MultiCameraSimilarityDetector, FrameAnalysis

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FrameForClassification:
    """Container for frames that should be sent to classification model"""

    def __init__(self, frame_data: FrameData, analysis: FrameAnalysis):
        self.frame_data = frame_data
        self.analysis = analysis

    def __repr__(self):
        return (
            f"FrameForClassification("
            f"camera={self.frame_data.camera_name}, "
            f"frame={self.frame_data.frame_number}, "
            f"reason={self.analysis.reason})"
        )


class RoadMonitoringPipeline:
    """
    Main pipeline for dual-camera road monitoring.
    Processes frames, extracts embeddings, and selects frames for classification.
    """

    def __init__(self, config_path: str):
        """
        Initialize pipeline from configuration file.

        Args:
            config_path: Path to YAML configuration file
        """
        self.config_path = config_path
        self.config = self._load_config(config_path)

        # Create output directory
        self.output_dir = Path(self.config['output']['output_directory'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.cameras: Dict[str, CameraCapture] = {}
        self.extractors: Dict[str, EmbeddingExtractor] = {}
        self.similarity_detector = MultiCameraSimilarityDetector(self.config)

        # Queues for frames that need classification
        self.classification_queue: Queue[FrameForClassification] = Queue(maxsize=100)

        # Metadata storage
        self.metadata_log: List[Dict] = []

        # Processing state
        self.is_running = False
        self.processing_threads: List[threading.Thread] = []

        # Statistics
        self.stats = {
            'frames_captured': {},
            'frames_processed': {},
            'frames_for_classification': {},
            'start_time': None,
            'end_time': None
        }

        self._initialize_cameras()
        self._initialize_extractors()

        logger.info("Road Monitoring Pipeline initialized")

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration from {config_path}")
        return config

    def _initialize_cameras(self):
        """Initialize camera captures"""
        camera_configs = self.config['cameras']
        frame_config = self.config['frame_processing']

        for camera_name, camera_conf in camera_configs.items():
            if not camera_conf.get('enabled', True):
                logger.info(f"Skipping disabled camera: {camera_name}")
                continue

            self.cameras[camera_name] = CameraCapture(
                camera_name=camera_name,
                source=camera_conf['source'],
                target_fps=frame_config['extraction_fps'],
                resolution=(
                    frame_config['camera_resolution']['width'],
                    frame_config['camera_resolution']['height']
                ),
                use_picamera2=self.config['raspberry_pi']['use_picamera2'],
                max_queue_size=self.config['performance']['max_queue_size']
            )

            self.stats['frames_captured'][camera_name] = 0
            self.stats['frames_processed'][camera_name] = 0
            self.stats['frames_for_classification'][camera_name] = 0

        logger.info(f"Initialized {len(self.cameras)} cameras")

    def _initialize_extractors(self):
        """Initialize embedding extractors for each camera"""
        embedding_config = self.config['embedding']

        for camera_name in self.cameras.keys():
            self.extractors[camera_name] = create_extractor(embedding_config)

        logger.info(f"Initialized {len(self.extractors)} embedding extractors")

    def start(self):
        """Start the pipeline"""
        if self.is_running:
            logger.warning("Pipeline already running")
            return

        self.is_running = True
        self.stats['start_time'] = time.time()

        # Start all cameras
        for camera in self.cameras.values():
            camera.start()

        # Start processing threads for each camera
        for camera_name in self.cameras.keys():
            thread = threading.Thread(
                target=self._process_camera_stream,
                args=(camera_name,),
                daemon=True,
                name=f"Process-{camera_name}"
            )
            thread.start()
            self.processing_threads.append(thread)

        logger.info("Pipeline started")

    def stop(self):
        """Stop the pipeline"""
        if not self.is_running:
            return

        logger.info("Stopping pipeline...")
        self.is_running = False

        # Stop all cameras
        for camera in self.cameras.values():
            camera.stop()

        # Wait for processing threads
        for thread in self.processing_threads:
            thread.join(timeout=5.0)

        self.processing_threads.clear()
        self.stats['end_time'] = time.time()

        # Save metadata
        self._save_metadata()

        logger.info("Pipeline stopped")
        self._print_statistics()

    def _process_camera_stream(self, camera_name: str):
        """
        Process frames from a camera stream.
        Runs in separate thread for each camera.
        """
        camera = self.cameras[camera_name]
        extractor = self.extractors[camera_name]

        logger.info(f"Started processing thread for {camera_name}")

        while self.is_running:
            # Get next frame
            frame_data = camera.get_frame(timeout=1.0)

            if frame_data is None:
                continue

            self.stats['frames_captured'][camera_name] += 1

            # Extract embedding
            try:
                embedding = extractor.extract(frame_data.frame)

                # Handle dict output (from hybrid extractor)
                if isinstance(embedding, dict):
                    embedding = embedding['hash']  # Use hash for similarity comparison

                # Analyze similarity
                analysis = self.similarity_detector.process_frame(
                    camera_name=camera_name,
                    frame_number=frame_data.frame_number,
                    timestamp=frame_data.timestamp,
                    embedding=embedding
                )

                self.stats['frames_processed'][camera_name] += 1

                # Log metadata
                if self.config['output']['save_metadata']:
                    metadata_entry = analysis.to_dict()
                    metadata_entry['frame_shape'] = frame_data.frame.shape
                    self.metadata_log.append(metadata_entry)

                # If frame should be classified, add to queue
                if analysis.should_classify:
                    frame_for_classification = FrameForClassification(frame_data, analysis)

                    try:
                        self.classification_queue.put(frame_for_classification, block=False)
                        self.stats['frames_for_classification'][camera_name] += 1

                        logger.info(
                            f"{camera_name} - Frame {frame_data.frame_number}: "
                            f"CLASSIFY ({analysis.reason})"
                        )

                        # Save frame if configured
                        if self.config['output']['save_selected_frames']:
                            self._save_frame(frame_data, analysis)

                    except Exception as e:
                        logger.warning(f"Failed to queue frame for classification: {e}")

            except Exception as e:
                logger.error(f"Error processing frame {frame_data.frame_number} from {camera_name}: {e}")
                continue

        logger.info(f"Processing thread for {camera_name} ended")

    def _save_frame(self, frame_data: FrameData, analysis: FrameAnalysis):
        """Save frame to disk"""
        camera_dir = self.output_dir / frame_data.camera_name
        camera_dir.mkdir(exist_ok=True)

        filename = f"frame_{frame_data.frame_number:06d}_{analysis.reason}.jpg"
        filepath = camera_dir / filename

        cv2.imwrite(str(filepath), frame_data.frame)

    def _save_metadata(self):
        """Save metadata log to file"""
        if not self.config['output']['save_metadata']:
            return

        metadata_format = self.config['output']['metadata_format']
        metadata_file = self.output_dir / f"metadata.{metadata_format}"

        if metadata_format == 'json':
            with open(metadata_file, 'w') as f:
                json.dump(self.metadata_log, f, indent=2)
        elif metadata_format == 'csv':
            import csv
            if self.metadata_log:
                with open(metadata_file, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=self.metadata_log[0].keys())
                    writer.writeheader()
                    writer.writerows(self.metadata_log)

        logger.info(f"Saved metadata to {metadata_file}")

    def get_next_frame_for_classification(self, timeout: float = 1.0) -> Optional[FrameForClassification]:
        """
        Get next frame that needs classification.
        This is where you would plug in your trained models.

        Args:
            timeout: Maximum time to wait

        Returns:
            FrameForClassification or None
        """
        try:
            return self.classification_queue.get(timeout=timeout)
        except Empty:
            return None

    def get_classification_queue_size(self) -> int:
        """Get number of frames waiting for classification"""
        return self.classification_queue.qsize()

    def _print_statistics(self):
        """Print pipeline statistics"""
        duration = self.stats['end_time'] - self.stats['start_time']

        print("\n" + "="*60)
        print("PIPELINE STATISTICS")
        print("="*60)
        print(f"Duration: {duration:.2f} seconds")
        print()

        for camera_name in self.cameras.keys():
            print(f"{camera_name}:")
            print(f"  Frames captured: {self.stats['frames_captured'][camera_name]}")
            print(f"  Frames processed: {self.stats['frames_processed'][camera_name]}")
            print(f"  Frames for classification: {self.stats['frames_for_classification'][camera_name]}")

            if self.stats['frames_captured'][camera_name] > 0:
                reduction = (
                    1 - self.stats['frames_for_classification'][camera_name] /
                    self.stats['frames_captured'][camera_name]
                ) * 100
                print(f"  Reduction: {reduction:.1f}%")
            print()

        # Similarity detector statistics
        print("Similarity Detection:")
        detector_stats = self.similarity_detector.get_statistics()
        for camera_name, stats in detector_stats.items():
            print(f"  {camera_name}:")
            print(f"    Scene changes: {stats['scene_changes']}")
            print(f"    Confirmed detections: {stats['confirmed_detections']}")
            print(f"    Avg similarity: {stats['average_similarity']:.4f}" if stats['average_similarity'] else "    Avg similarity: N/A")

        print("="*60 + "\n")

    def get_statistics(self) -> Dict:
        """Get current pipeline statistics"""
        stats = self.stats.copy()
        stats['similarity_detector'] = self.similarity_detector.get_statistics()
        return stats

    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pipeline.py <config.yaml>")
        sys.exit(1)

    config_path = sys.argv[1]

    # Run pipeline
    with RoadMonitoringPipeline(config_path) as pipeline:
        print("Pipeline running... Press Ctrl+C to stop\n")

        try:
            # Example: Process frames for classification
            while True:
                frame_for_classification = pipeline.get_next_frame_for_classification(timeout=1.0)

                if frame_for_classification:
                    print(f"[READY FOR CLASSIFICATION] {frame_for_classification}")

                    # THIS IS WHERE YOU WOULD CALL YOUR TRAINED MODEL
                    # Example:
                    # frame = frame_for_classification.frame_data.frame
                    # camera = frame_for_classification.frame_data.camera_name
                    #
                    # if camera == "back_camera":
                    #     predictions = back_camera_model.predict(frame)
                    # elif camera == "front_camera":
                    #     predictions = front_camera_model.predict(frame)

                # Check if cameras are still running
                if not pipeline.is_running:
                    break

        except KeyboardInterrupt:
            print("\n\nStopping pipeline...")

    print("Done!")
