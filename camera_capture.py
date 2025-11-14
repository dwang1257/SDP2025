"""
Camera Capture Module
Handles video/camera feed capture with support for both file-based testing and live Pi camera feeds.
"""

import cv2
import time
import threading
import queue
from pathlib import Path
from typing import Optional, Tuple, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FrameData:
    """Container for frame data and metadata"""
    def __init__(self, frame, timestamp: float, frame_number: int, camera_name: str):
        self.frame = frame
        self.timestamp = timestamp
        self.frame_number = frame_number
        self.camera_name = camera_name
        self.metadata = {}

    def __repr__(self):
        return f"FrameData(camera={self.camera_name}, frame={self.frame_number}, timestamp={self.timestamp:.2f})"


class CameraCapture:
    """
    Captures frames from video file or camera feed at specified FPS.
    Designed to be Pi-camera compatible.
    """

    def __init__(
        self,
        camera_name: str,
        source: str,
        target_fps: int = 5,
        resolution: Tuple[int, int] = (640, 480),
        use_picamera2: bool = False,
        max_queue_size: int = 30
    ):
        """
        Initialize camera capture.

        Args:
            camera_name: Identifier for this camera (e.g., "back_camera", "front_camera")
            source: Video file path or camera index (0, 1, etc.)
            target_fps: Target frame extraction rate
            resolution: Desired frame resolution (width, height)
            use_picamera2: Whether to use PiCamera2 library (for Raspberry Pi)
            max_queue_size: Maximum frames to buffer in queue
        """
        self.camera_name = camera_name
        self.source = source
        self.target_fps = target_fps
        self.resolution = resolution
        self.use_picamera2 = use_picamera2
        self.max_queue_size = max_queue_size

        self.frame_queue = queue.Queue(maxsize=max_queue_size)
        self.capture = None
        self.picamera = None
        self.is_running = False
        self.capture_thread = None
        self.frame_count = 0

        self._initialize_capture()

    def _initialize_capture(self):
        """Initialize the video capture source"""
        if self.use_picamera2:
            self._initialize_picamera()
        else:
            self._initialize_opencv_capture()

    def _initialize_opencv_capture(self):
        """Initialize OpenCV VideoCapture (for video files or USB cameras)"""
        # Try to parse source as integer (camera index) or use as file path
        try:
            source = int(self.source)
        except ValueError:
            source = self.source

        self.capture = cv2.VideoCapture(source)

        if not self.capture.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

        # Set resolution if using live camera
        if isinstance(source, int):
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

        # Get actual resolution
        width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = self.capture.get(cv2.CAP_PROP_FPS)

        logger.info(f"{self.camera_name}: Initialized OpenCV capture")
        logger.info(f"  Source: {self.source}")
        logger.info(f"  Resolution: {width}x{height}")
        logger.info(f"  Source FPS: {source_fps:.2f}, Target FPS: {self.target_fps}")

    def _initialize_picamera(self):
        """
        Initialize PiCamera2 (Raspberry Pi Camera Module 3).
        This is a placeholder - actual implementation requires picamera2 library.
        """
        # NOTE: Uncomment and modify when running on Raspberry Pi
        # from picamera2 import Picamera2
        #
        # self.picamera = Picamera2()
        # config = self.picamera.create_video_configuration(
        #     main={"size": self.resolution, "format": "RGB888"},
        #     buffer_count=4,
        #     queue=True
        # )
        # self.picamera.configure(config)
        # self.picamera.start()
        # logger.info(f"{self.camera_name}: Initialized PiCamera2")
        # logger.info(f"  Resolution: {self.resolution[0]}x{self.resolution[1]}")

        raise NotImplementedError(
            "PiCamera2 support requires picamera2 library. "
            "Install with: pip install picamera2\n"
            "Uncomment the implementation in _initialize_picamera() method."
        )

    def start(self):
        """Start capturing frames in a separate thread"""
        if self.is_running:
            logger.warning(f"{self.camera_name}: Already running")
            return

        self.is_running = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        logger.info(f"{self.camera_name}: Started capture thread")

    def stop(self):
        """Stop capturing frames"""
        self.is_running = False

        if self.capture_thread:
            self.capture_thread.join(timeout=2.0)

        if self.capture:
            self.capture.release()

        if self.picamera:
            # NOTE: Uncomment when using PiCamera2
            # self.picamera.stop()
            pass

        logger.info(f"{self.camera_name}: Stopped capture")

    def _capture_loop(self):
        """Main capture loop running in separate thread"""
        frame_interval = 1.0 / self.target_fps if self.target_fps > 0 else 0
        last_capture_time = 0

        while self.is_running:
            current_time = time.time()

            # Check if enough time has passed to capture next frame
            if current_time - last_capture_time < frame_interval:
                time.sleep(0.01)  # Small sleep to prevent busy waiting
                continue

            # Capture frame
            if self.use_picamera2:
                frame = self._capture_picamera_frame()
            else:
                frame = self._capture_opencv_frame()

            if frame is None:
                logger.warning(f"{self.camera_name}: Failed to capture frame")
                if not self.use_picamera2:
                    # End of video file or camera disconnected
                    break
                continue

            # Resize if needed
            if frame.shape[1] != self.resolution[0] or frame.shape[0] != self.resolution[1]:
                frame = cv2.resize(frame, self.resolution)

            # Create FrameData object
            frame_data = FrameData(
                frame=frame,
                timestamp=current_time,
                frame_number=self.frame_count,
                camera_name=self.camera_name
            )

            # Add to queue (non-blocking)
            try:
                self.frame_queue.put(frame_data, block=False)
                self.frame_count += 1
                last_capture_time = current_time
            except queue.Full:
                logger.warning(f"{self.camera_name}: Frame queue full, dropping frame")

        logger.info(f"{self.camera_name}: Capture loop ended")

    def _capture_opencv_frame(self) -> Optional[cv2.Mat]:
        """Capture a frame using OpenCV"""
        ret, frame = self.capture.read()
        return frame if ret else None

    def _capture_picamera_frame(self) -> Optional[cv2.Mat]:
        """Capture a frame using PiCamera2"""
        # NOTE: Uncomment when using PiCamera2
        # frame = self.picamera.capture_array()
        # return frame
        return None

    def get_frame(self, timeout: float = 1.0) -> Optional[FrameData]:
        """
        Get next frame from queue.

        Args:
            timeout: Maximum time to wait for frame

        Returns:
            FrameData object or None if timeout
        """
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_queue_size(self) -> int:
        """Get current number of frames in queue"""
        return self.frame_queue.qsize()

    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()


class DualCameraCapture:
    """Manages two camera captures simultaneously"""

    def __init__(self, back_camera_config: Dict, front_camera_config: Dict):
        """
        Initialize dual camera capture.

        Args:
            back_camera_config: Configuration dict for back camera
            front_camera_config: Configuration dict for front camera
        """
        self.back_camera = None
        self.front_camera = None

        if back_camera_config.get('enabled', True):
            self.back_camera = CameraCapture(**back_camera_config)

        if front_camera_config.get('enabled', True):
            self.front_camera = CameraCapture(**front_camera_config)

    def start(self):
        """Start both cameras"""
        if self.back_camera:
            self.back_camera.start()
        if self.front_camera:
            self.front_camera.start()

        logger.info("Dual camera capture started")

    def stop(self):
        """Stop both cameras"""
        if self.back_camera:
            self.back_camera.stop()
        if self.front_camera:
            self.front_camera.stop()

        logger.info("Dual camera capture stopped")

    def get_frames(self, timeout: float = 1.0) -> Dict[str, Optional[FrameData]]:
        """
        Get frames from both cameras.

        Returns:
            Dict with camera names as keys and FrameData as values
        """
        frames = {}

        if self.back_camera:
            frames['back_camera'] = self.back_camera.get_frame(timeout=timeout)

        if self.front_camera:
            frames['front_camera'] = self.front_camera.get_frame(timeout=timeout)

        return frames

    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()


if __name__ == "__main__":
    # Simple test
    import sys

    if len(sys.argv) < 2:
        print("Usage: python camera_capture.py <video_file>")
        sys.exit(1)

    config = {
        'camera_name': 'test_camera',
        'source': sys.argv[1],
        'target_fps': 5,
        'resolution': (640, 480),
        'use_picamera2': False,
        'max_queue_size': 10
    }

    with CameraCapture(**config) as camera:
        print("Capturing frames... Press Ctrl+C to stop")
        try:
            while True:
                frame_data = camera.get_frame(timeout=2.0)
                if frame_data:
                    print(f"Got frame: {frame_data}")
                    # Display frame
                    cv2.imshow('Frame', frame_data.frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                else:
                    print("No more frames")
                    break
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            cv2.destroyAllWindows()
