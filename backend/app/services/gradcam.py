import asyncio
import base64
import cv2
import numpy as np


def _describe_peak_region(cam_2d: np.ndarray) -> str:
    """Determines anatomical/spatial quadrant of peak Grad-CAM activation."""
    h, w = cam_2d.shape
    max_idx = int(np.argmax(cam_2d))
    y_idx, x_idx = divmod(max_idx, w)

    vertical = "Superior / Upper" if y_idx < h * 0.38 else ("Central / Mid-Field" if y_idx < h * 0.68 else "Inferior / Lower")
    horizontal = "Left Hemisphere / Field" if x_idx < w * 0.45 else ("Right Hemisphere / Field" if x_idx > w * 0.55 else "Midline / Bilateral")
    peak_val = float(cam_2d[y_idx, x_idx]) * 100.0
    return f"{vertical} — {horizontal} (Peak saliency: {peak_val:.1f}%)"


def _build_overlays_sync(
    rgb_resized: np.ndarray,
    cam_2d: np.ndarray,
    alpha: float,
) -> tuple[str, str, str]:
    """
    Generates:
      1. Colorized JET heatmap PNG (base64)
      2. Blended scan + Grad-CAM overlay PNG (base64)
      3. Spatial focus region summary string
    """
    h, w, _ = rgb_resized.shape
    cam_resized = cv2.resize(cam_2d.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_min = float(np.min(cam_resized))
    cam_max = float(np.max(cam_resized))
    if cam_max - cam_min > 1e-8:
        cam_norm = (cam_resized - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = np.zeros_like(cam_resized, dtype=np.float32)

    heatmap_u8 = np.uint8(255.0 * cam_norm)
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)

    scan_bgr = cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2BGR)
    overlay_bgr = cv2.addWeighted(scan_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0.0)

    # Contour highlight around top 20% salient activation pixels
    high_mask = np.uint8((cam_norm >= 0.80) * 255)
    contours, _ = cv2.findContours(high_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(overlay_bgr, contours, -1, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    ok_hm, hm_png = cv2.imencode(".png", heatmap_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    ok_ov, ov_png = cv2.imencode(".png", overlay_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    if not (ok_hm and ok_ov):
        raise RuntimeError("Failed to encode Grad-CAM PNG images.")

    region_text = _describe_peak_region(cam_norm)
    return (
        base64.b64encode(ov_png.tobytes()).decode("ascii"),
        base64.b64encode(hm_png.tobytes()).decode("ascii"),
        region_text,
    )


async def generate_gradcam_overlays_async(
    rgb_resized: np.ndarray,
    cam_list: list[list[float]],
    alpha: float = 0.45,
) -> tuple[str, str, str, float]:
    """Asynchronously renders Grad-CAM heatmap and overlay images."""
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    cam_array = np.asarray(cam_list, dtype=np.float32)

    overlay_b64, heatmap_b64, region_summary = await loop.run_in_executor(
        None, _build_overlays_sync, rgb_resized, cam_array, alpha
    )
    elapsed_ms = (loop.time() - t0) * 1000.0
    return overlay_b64, heatmap_b64, region_summary, round(elapsed_ms, 2)