import asyncio
import base64
import cv2
import numpy as np


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _decode_and_prepare_sync(image_bytes: bytes, target_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decodes raw uploaded image bytes using OpenCV, converts to RGB, resizes to
    (target_size, target_size), and produces:
      1. normalized_nchw: float32 tensor shaped (1, 3, H, W)
      2. rgb_resized: uint8 array shaped (H, W, 3) for Grad-CAM overlay
      3. bgr_resized: uint8 array shaped (H, W, 3) for PNG encoding
    """
    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr_img = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if bgr_img is None or bgr_img.size == 0:
        raise ValueError("Unable to decode image bytes. Provide a valid PNG, JPEG, or BMP scan image.")

    bgr_resized = cv2.resize(bgr_img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    rgb_resized = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2RGB)

    # Modal-aware contrast normalization for medical grayscale/pseudo-color scans
    gray_like = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(gray_like)
    enhanced_rgb = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)

    # Blend 70% original RGB preserving any scan tint with 30% CLAHE contrast enhancement
    blended_rgb = cv2.addWeighted(rgb_resized, 0.7, enhanced_rgb, 0.3, 0.0)

    float_img = blended_rgb.astype(np.float32) / 255.0
    normalized_hwc = (float_img - IMAGENET_MEAN) / IMAGENET_STD
    normalized_nchw = np.transpose(normalized_hwc, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    return normalized_nchw, rgb_resized, bgr_resized


def _encode_png_base64_sync(bgr_image: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", bgr_image, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    if not success:
        raise RuntimeError("Failed to encode image as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


async def preprocess_scan_async(image_bytes: bytes, target_size: int = 224) -> tuple[np.ndarray, np.ndarray, str, float]:
    """Asynchronously executes OpenCV decoding, CLAHE enhancement, and tensor normalization."""
    loop = asyncio.get_running_loop()
    start = loop.time()

    tensor_nchw, rgb_resized, bgr_resized = await loop.run_in_executor(
        None, _decode_and_prepare_sync, image_bytes, target_size
    )
    original_b64 = await loop.run_in_executor(None, _encode_png_base64_sync, bgr_resized)

    elapsed_ms = (loop.time() - start) * 1000.0
    return tensor_nchw, rgb_resized, original_b64, round(elapsed_ms, 2)