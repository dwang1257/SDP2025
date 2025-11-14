"""
Embedding Extractor Module
Extracts lightweight embeddings from frames for similarity comparison.
Supports perceptual hashing and CNN-based features.
"""

import cv2
import numpy as np
import imagehash
from PIL import Image
from typing import Union, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingExtractor:
    """Base class for embedding extractors"""

    def extract(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract embedding from frame.

        Args:
            frame: Input image as numpy array (BGR or RGB)

        Returns:
            Embedding as numpy array
        """
        raise NotImplementedError


class PerceptualHashExtractor(EmbeddingExtractor):
    """
    Extracts perceptual hash from images.
    Fast and lightweight, good for scene change detection.
    """

    def __init__(self, hash_size: int = 16, hash_type: str = "average"):
        """
        Initialize perceptual hash extractor.

        Args:
            hash_size: Size of the hash (e.g., 16 for 16x16 = 256 bits)
            hash_type: Type of hash - "average", "perceptual", "difference", "wavelet"
        """
        self.hash_size = hash_size
        self.hash_type = hash_type

        # Map hash types to imagehash functions
        self.hash_functions = {
            "average": imagehash.average_hash,
            "perceptual": imagehash.phash,
            "difference": imagehash.dhash,
            "wavelet": imagehash.whash
        }

        if hash_type not in self.hash_functions:
            raise ValueError(f"Unknown hash type: {hash_type}. Choose from {list(self.hash_functions.keys())}")

        self.hash_func = self.hash_functions[hash_type]
        logger.info(f"Initialized PerceptualHashExtractor: {hash_type} hash, size {hash_size}")

    def extract(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract perceptual hash from frame.

        Args:
            frame: Input image as numpy array (BGR format from OpenCV)

        Returns:
            Hash as numpy array (flattened binary array)
        """
        # Convert BGR to RGB
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = frame

        # Convert to PIL Image
        pil_image = Image.fromarray(frame_rgb)

        # Compute hash
        hash_obj = self.hash_func(pil_image, hash_size=self.hash_size)

        # Convert hash to numpy array
        hash_array = np.array(hash_obj.hash).flatten().astype(np.float32)

        return hash_array


class CNNFeatureExtractor(EmbeddingExtractor):
    """
    Extracts CNN features from images using pre-trained models.
    More accurate but slower than perceptual hashing.
    """

    def __init__(
        self,
        model_name: str = "mobilenet",
        layer_name: str = "avg_pool",
        input_size: Tuple[int, int] = (224, 224)
    ):
        """
        Initialize CNN feature extractor.

        Args:
            model_name: Pre-trained model to use ("mobilenet" or "resnet")
            layer_name: Layer to extract features from
            input_size: Input size for the model
        """
        self.model_name = model_name
        self.layer_name = layer_name
        self.input_size = input_size

        try:
            import tensorflow as tf
            from tensorflow.keras.applications import MobileNetV2, ResNet50
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
            from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

            # Suppress TensorFlow warnings
            tf.get_logger().setLevel('ERROR')

            # Load pre-trained model
            if model_name == "mobilenet":
                base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
                self.preprocess_func = mobilenet_preprocess
            elif model_name == "resnet":
                base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
                self.preprocess_func = resnet_preprocess
            else:
                raise ValueError(f"Unknown model: {model_name}. Choose 'mobilenet' or 'resnet'")

            self.model = base_model
            self.tf_available = True

            logger.info(f"Initialized CNNFeatureExtractor: {model_name}")
            logger.info(f"  Input size: {input_size}")
            logger.info(f"  Output shape: {self.model.output_shape}")

        except ImportError:
            logger.warning("TensorFlow not available. CNNFeatureExtractor will not work.")
            logger.warning("Install with: pip install tensorflow")
            self.tf_available = False
            self.model = None

    def extract(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract CNN features from frame.

        Args:
            frame: Input image as numpy array (BGR format from OpenCV)

        Returns:
            Feature vector as numpy array
        """
        if not self.tf_available or self.model is None:
            raise RuntimeError("TensorFlow not available. Cannot extract CNN features.")

        # Resize to model input size
        frame_resized = cv2.resize(frame, self.input_size)

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

        # Expand dimensions for batch processing
        frame_batch = np.expand_dims(frame_rgb, axis=0)

        # Preprocess
        frame_preprocessed = self.preprocess_func(frame_batch)

        # Extract features
        features = self.model.predict(frame_preprocessed, verbose=0)

        # Flatten and return
        return features.flatten().astype(np.float32)


class HybridExtractor(EmbeddingExtractor):
    """
    Combines perceptual hash and CNN features for robust similarity detection.
    Uses fast perceptual hash for initial filtering, CNN features for refinement.
    """

    def __init__(
        self,
        hash_size: int = 16,
        hash_type: str = "average",
        cnn_model: str = "mobilenet",
        use_cnn: bool = True
    ):
        """
        Initialize hybrid extractor.

        Args:
            hash_size: Size for perceptual hash
            hash_type: Type of perceptual hash
            cnn_model: CNN model to use
            use_cnn: Whether to include CNN features (requires TensorFlow)
        """
        self.perceptual_extractor = PerceptualHashExtractor(hash_size, hash_type)

        self.use_cnn = use_cnn
        if use_cnn:
            try:
                self.cnn_extractor = CNNFeatureExtractor(model_name=cnn_model)
            except Exception as e:
                logger.warning(f"Failed to initialize CNN extractor: {e}")
                logger.warning("Falling back to perceptual hash only")
                self.use_cnn = False

        logger.info(f"Initialized HybridExtractor (CNN: {self.use_cnn})")

    def extract(self, frame: np.ndarray) -> dict:
        """
        Extract both perceptual hash and CNN features.

        Args:
            frame: Input image as numpy array

        Returns:
            Dictionary with 'hash' and optionally 'cnn' embeddings
        """
        embeddings = {}

        # Always extract perceptual hash (fast)
        embeddings['hash'] = self.perceptual_extractor.extract(frame)

        # Optionally extract CNN features (slower)
        if self.use_cnn:
            embeddings['cnn'] = self.cnn_extractor.extract(frame)

        return embeddings


def create_extractor(config: dict) -> EmbeddingExtractor:
    """
    Factory function to create embedding extractor from config.

    Args:
        config: Configuration dictionary

    Returns:
        EmbeddingExtractor instance
    """
    method = config.get('method', 'perceptual_hash')

    if method == 'perceptual_hash':
        return PerceptualHashExtractor(
            hash_size=config.get('hash_size', 16),
            hash_type=config.get('hash_type', 'average')
        )

    elif method == 'cnn_features':
        return CNNFeatureExtractor(
            model_name=config.get('cnn_model', 'mobilenet'),
            layer_name=config.get('cnn_layer', 'avg_pool')
        )

    elif method == 'hybrid':
        return HybridExtractor(
            hash_size=config.get('hash_size', 16),
            hash_type=config.get('hash_type', 'average'),
            cnn_model=config.get('cnn_model', 'mobilenet'),
            use_cnn=config.get('use_cnn', True)
        )

    else:
        raise ValueError(f"Unknown embedding method: {method}")


if __name__ == "__main__":
    # Test with a sample image
    import sys

    if len(sys.argv) < 2:
        print("Usage: python embedding_extractor.py <image_file>")
        sys.exit(1)

    # Load test image
    image_path = sys.argv[1]
    frame = cv2.imread(image_path)

    if frame is None:
        print(f"Failed to load image: {image_path}")
        sys.exit(1)

    print(f"Loaded image: {frame.shape}")

    # Test perceptual hash
    print("\n=== Testing Perceptual Hash ===")
    phash_extractor = PerceptualHashExtractor(hash_size=16, hash_type="average")
    hash_embedding = phash_extractor.extract(frame)
    print(f"Hash shape: {hash_embedding.shape}")
    print(f"Hash (first 20 values): {hash_embedding[:20]}")

    # Test CNN features (if TensorFlow available)
    print("\n=== Testing CNN Features ===")
    try:
        cnn_extractor = CNNFeatureExtractor(model_name="mobilenet")
        cnn_embedding = cnn_extractor.extract(frame)
        print(f"CNN features shape: {cnn_embedding.shape}")
        print(f"CNN features (first 10 values): {cnn_embedding[:10]}")
    except Exception as e:
        print(f"CNN feature extraction failed: {e}")

    # Test similarity between image and slightly modified version
    print("\n=== Testing Similarity ===")
    # Add some noise
    noisy_frame = frame.copy()
    noise = np.random.randint(-20, 20, frame.shape, dtype=np.int16)
    noisy_frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    hash1 = phash_extractor.extract(frame)
    hash2 = phash_extractor.extract(noisy_frame)

    # Hamming distance for perceptual hash
    hamming_dist = np.sum(hash1 != hash2) / len(hash1)
    similarity = 1 - hamming_dist

    print(f"Original vs Noisy:")
    print(f"  Hamming distance: {hamming_dist:.4f}")
    print(f"  Similarity: {similarity:.4f}")
