"""
Similarity Detector Module
Compares frame embeddings and determines which frames should be sent for classification.
"""

import numpy as np
from collections import deque
from typing import Optional, List, Dict, Union
from dataclasses import dataclass, field
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FrameAnalysis:
    """Results of frame similarity analysis"""
    frame_number: int
    camera_name: str
    timestamp: float
    embedding: np.ndarray
    similarity_score: Optional[float] = None
    should_classify: bool = False
    persistence_count: int = 0
    reason: str = ""
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            'frame_number': self.frame_number,
            'camera_name': self.camera_name,
            'timestamp': self.timestamp,
            'similarity_score': float(self.similarity_score) if self.similarity_score is not None else None,
            'should_classify': self.should_classify,
            'persistence_count': self.persistence_count,
            'reason': self.reason,
            'metadata': self.metadata
        }


class SimilarityDetector:
    """
    Detects similarity between consecutive frames and determines which frames need classification.

    Logic:
    1. Compare each frame with recent frames in sliding window
    2. If similarity drops below threshold -> scene changed -> classify
    3. If frames remain similar for N consecutive frames -> confirmed detection -> classify
    """

    def __init__(
        self,
        similarity_threshold: float = 0.85,
        persistence_frames: int = 3,
        sliding_window_size: int = 5,
        distance_metric: str = "cosine",
        confirm_on_persistence: bool = True,
        classify_on_scene_change: bool = True
    ):
        """
        Initialize similarity detector.

        Args:
            similarity_threshold: Similarity threshold (0-1). Above this = similar frames
            persistence_frames: Consecutive similar frames needed to confirm detection
            sliding_window_size: Number of recent frames to track
            distance_metric: "cosine", "euclidean", or "hamming"
            confirm_on_persistence: Classify when similar frames persist
            classify_on_scene_change: Classify when scene changes (similarity drops)
        """
        self.similarity_threshold = similarity_threshold
        self.persistence_frames = persistence_frames
        self.sliding_window_size = sliding_window_size
        self.distance_metric = distance_metric
        self.confirm_on_persistence = confirm_on_persistence
        self.classify_on_scene_change = classify_on_scene_change

        # Sliding window of recent embeddings
        self.embedding_window: deque = deque(maxlen=sliding_window_size)

        # Track consecutive similar frames
        self.consecutive_similar_count = 0
        self.last_classified_frame = -1

        # Statistics
        self.total_frames = 0
        self.frames_classified = 0
        self.scene_changes = 0
        self.confirmed_detections = 0

        logger.info("Initialized SimilarityDetector")
        logger.info(f"  Similarity threshold: {similarity_threshold}")
        logger.info(f"  Persistence frames: {persistence_frames}")
        logger.info(f"  Window size: {sliding_window_size}")
        logger.info(f"  Distance metric: {distance_metric}")

    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute similarity between two embeddings.

        Args:
            embedding1: First embedding
            embedding2: Second embedding

        Returns:
            Similarity score (0-1, higher = more similar)
        """
        if self.distance_metric == "cosine":
            return self._cosine_similarity(embedding1, embedding2)
        elif self.distance_metric == "euclidean":
            return self._euclidean_similarity(embedding1, embedding2)
        elif self.distance_metric == "hamming":
            return self._hamming_similarity(embedding1, embedding2)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")

    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Cosine similarity (normalized dot product)"""
        # Normalize vectors
        v1_norm = v1 / (np.linalg.norm(v1) + 1e-10)
        v2_norm = v2 / (np.linalg.norm(v2) + 1e-10)

        # Compute cosine similarity
        similarity = np.dot(v1_norm, v2_norm)

        # Clip to [0, 1] range (similarity can be negative for opposite directions)
        return float(np.clip((similarity + 1) / 2, 0, 1))

    def _euclidean_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Euclidean distance converted to similarity"""
        distance = np.linalg.norm(v1 - v2)

        # Convert distance to similarity (using exponential decay)
        # Closer = higher similarity
        similarity = np.exp(-distance / (np.linalg.norm(v1) + np.linalg.norm(v2) + 1e-10))

        return float(similarity)

    def _hamming_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Hamming similarity (for binary hashes)"""
        # Number of matching bits / total bits
        matches = np.sum(v1 == v2)
        total = len(v1)

        return float(matches / total)

    def process_frame(
        self,
        frame_number: int,
        camera_name: str,
        timestamp: float,
        embedding: np.ndarray,
        metadata: Optional[Dict] = None
    ) -> FrameAnalysis:
        """
        Process a new frame and determine if it should be classified.

        Args:
            frame_number: Frame number
            camera_name: Camera identifier
            timestamp: Frame timestamp
            embedding: Frame embedding vector
            metadata: Additional metadata

        Returns:
            FrameAnalysis with decision and reasoning
        """
        self.total_frames += 1

        # Initialize analysis result
        analysis = FrameAnalysis(
            frame_number=frame_number,
            camera_name=camera_name,
            timestamp=timestamp,
            embedding=embedding,
            metadata=metadata or {}
        )

        # First frame - always classify
        if len(self.embedding_window) == 0:
            analysis.should_classify = True
            analysis.reason = "first_frame"
            self.embedding_window.append(embedding)
            self.frames_classified += 1
            self.last_classified_frame = frame_number
            return analysis

        # Compare with most recent frame
        recent_embedding = self.embedding_window[-1]
        similarity = self.compute_similarity(embedding, recent_embedding)
        analysis.similarity_score = similarity

        # Determine if frames are similar
        is_similar = similarity >= self.similarity_threshold

        if is_similar:
            # Frames are similar - increment persistence counter
            self.consecutive_similar_count += 1
            analysis.persistence_count = self.consecutive_similar_count

            # Check if we've reached persistence threshold
            if (self.confirm_on_persistence and
                self.consecutive_similar_count == self.persistence_frames):
                analysis.should_classify = True
                analysis.reason = f"confirmed_detection (persistence={self.consecutive_similar_count})"
                self.frames_classified += 1
                self.confirmed_detections += 1
                self.last_classified_frame = frame_number

        else:
            # Frames are dissimilar - scene changed
            analysis.persistence_count = 0

            if self.classify_on_scene_change:
                analysis.should_classify = True
                analysis.reason = f"scene_change (similarity={similarity:.3f} < {self.similarity_threshold})"
                self.frames_classified += 1
                self.scene_changes += 1
                self.last_classified_frame = frame_number

            # Reset persistence counter
            self.consecutive_similar_count = 0

        # Add to sliding window
        self.embedding_window.append(embedding)

        return analysis

    def get_average_similarity(self) -> Optional[float]:
        """
        Compute average similarity across sliding window.

        Returns:
            Average similarity or None if insufficient frames
        """
        if len(self.embedding_window) < 2:
            return None

        # Compute similarities between consecutive frames in window
        similarities = []
        for i in range(1, len(self.embedding_window)):
            sim = self.compute_similarity(
                self.embedding_window[i-1],
                self.embedding_window[i]
            )
            similarities.append(sim)

        return float(np.mean(similarities))

    def get_statistics(self) -> Dict:
        """Get detector statistics"""
        classification_rate = (
            self.frames_classified / self.total_frames
            if self.total_frames > 0 else 0
        )

        return {
            'total_frames': self.total_frames,
            'frames_classified': self.frames_classified,
            'classification_rate': classification_rate,
            'scene_changes': self.scene_changes,
            'confirmed_detections': self.confirmed_detections,
            'average_similarity': self.get_average_similarity(),
            'consecutive_similar': self.consecutive_similar_count
        }

    def reset(self):
        """Reset detector state"""
        self.embedding_window.clear()
        self.consecutive_similar_count = 0
        self.last_classified_frame = -1
        self.total_frames = 0
        self.frames_classified = 0
        self.scene_changes = 0
        self.confirmed_detections = 0

        logger.info("Detector state reset")


class MultiCameraSimilarityDetector:
    """Manages separate similarity detectors for multiple cameras"""

    def __init__(self, config: Dict):
        """
        Initialize multi-camera detector.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.detectors: Dict[str, SimilarityDetector] = {}

        # Extract similarity config
        sim_config = config.get('similarity', {})

        self.default_detector_config = {
            'similarity_threshold': sim_config.get('threshold', 0.85),
            'persistence_frames': sim_config.get('persistence_frames', 3),
            'sliding_window_size': sim_config.get('sliding_window_size', 5),
            'distance_metric': sim_config.get('distance_metric', 'cosine'),
            'confirm_on_persistence': config.get('frame_selection', {}).get('confirm_on_persistence', True),
            'classify_on_scene_change': config.get('frame_selection', {}).get('classify_on_scene_change', True)
        }

        logger.info("Initialized MultiCameraSimilarityDetector")

    def get_detector(self, camera_name: str) -> SimilarityDetector:
        """Get or create detector for camera"""
        if camera_name not in self.detectors:
            self.detectors[camera_name] = SimilarityDetector(**self.default_detector_config)
            logger.info(f"Created detector for camera: {camera_name}")

        return self.detectors[camera_name]

    def process_frame(
        self,
        camera_name: str,
        frame_number: int,
        timestamp: float,
        embedding: np.ndarray,
        metadata: Optional[Dict] = None
    ) -> FrameAnalysis:
        """Process frame for specific camera"""
        detector = self.get_detector(camera_name)
        return detector.process_frame(frame_number, camera_name, timestamp, embedding, metadata)

    def get_statistics(self, camera_name: Optional[str] = None) -> Dict:
        """
        Get statistics for one or all cameras.

        Args:
            camera_name: Specific camera or None for all cameras

        Returns:
            Statistics dictionary
        """
        if camera_name:
            if camera_name in self.detectors:
                return {camera_name: self.detectors[camera_name].get_statistics()}
            else:
                return {}
        else:
            return {
                name: detector.get_statistics()
                for name, detector in self.detectors.items()
            }

    def reset(self, camera_name: Optional[str] = None):
        """Reset one or all detectors"""
        if camera_name:
            if camera_name in self.detectors:
                self.detectors[camera_name].reset()
        else:
            for detector in self.detectors.values():
                detector.reset()


if __name__ == "__main__":
    # Test similarity detector
    print("=== Testing Similarity Detector ===\n")

    detector = SimilarityDetector(
        similarity_threshold=0.85,
        persistence_frames=3,
        sliding_window_size=5,
        distance_metric="cosine"
    )

    # Simulate frame embeddings
    np.random.seed(42)

    # Create base embedding
    base_embedding = np.random.randn(128).astype(np.float32)

    frames = [
        ("Frame 0", base_embedding),  # First frame
        ("Frame 1", base_embedding + np.random.randn(128) * 0.1),  # Very similar
        ("Frame 2", base_embedding + np.random.randn(128) * 0.1),  # Similar
        ("Frame 3", base_embedding + np.random.randn(128) * 0.1),  # Similar (should trigger persistence)
        ("Frame 4", base_embedding + np.random.randn(128) * 0.1),  # Similar
        ("Frame 5", np.random.randn(128).astype(np.float32)),  # Different (scene change)
        ("Frame 6", np.random.randn(128).astype(np.float32)),  # Different
    ]

    for i, (name, embedding) in enumerate(frames):
        analysis = detector.process_frame(
            frame_number=i,
            camera_name="test_camera",
            timestamp=i * 0.2,
            embedding=embedding
        )

        print(f"{name}:")
        print(f"  Similarity: {analysis.similarity_score:.4f}" if analysis.similarity_score else "  Similarity: N/A")
        print(f"  Should classify: {analysis.should_classify}")
        print(f"  Reason: {analysis.reason}")
        print(f"  Persistence: {analysis.persistence_count}")
        print()

    # Print statistics
    print("=== Statistics ===")
    stats = detector.get_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")
