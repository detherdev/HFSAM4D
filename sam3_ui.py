# sam3_ui.py
# UI glue only (drawing + Gradio helpers)
# NO SAM logic, NO model calls

import gradio as gr
from PIL import Image, ImageDraw
import numpy as np
import torch
import matplotlib

# =============================================================================
# Drawing helpers
# =============================================================================

def draw_points_on_image(image, points):
    """Draw red points on image for visual feedback."""
    if image is None:
        return image

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)

    for x, y in points or []:
        r = 5
        draw.ellipse((x - r, y - r, x + r, y + r), fill="red", outline="white")

    return draw_img


def draw_boxes_on_image(image, boxes):
    """Draw blue rectangles on image for visual feedback."""
    if image is None:
        return image

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)

    for x1, y1, x2, y2 in boxes or []:
        draw.rectangle([x1, y1, x2, y2], outline="blue", width=2)

    return draw_img


def overlay_masks(image, masks, alpha=0.5):
    """
    Overlay segmentation masks on image.

    Expected mask shape:
      - list[np.ndarray(H,W)]
      - np.ndarray(N,H,W)
      - torch.Tensor(N,H,W)
    """
    if image is None or masks is None:
        return image

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    image = image.convert("RGBA")

    # Normalize masks to list of 2D arrays
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().cpu().numpy()

    if isinstance(masks, np.ndarray):
        if masks.ndim == 2:
            masks = [masks]
        elif masks.ndim == 3:
            masks = [m for m in masks]
        else:
            raise ValueError(f"Unexpected mask shape: {masks.shape}")

    if not masks:
        return image.convert("RGB")

    n_masks = len(masks)

    # Color map
    cmap = matplotlib.colormaps["rainbow"].resampled(max(n_masks, 1))
    colors = [
        tuple(int(c * 255) for c in cmap(i)[:3])
        for i in range(n_masks)
    ]

    overlay_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))

    for mask, color in zip(masks, colors):
        mask_img = Image.fromarray((mask > 0).astype(np.uint8) * 255)

        if mask_img.size != image.size:
            mask_img = mask_img.resize(image.size, Image.NEAREST)

        color_layer = Image.new("RGBA", image.size, color + (0,))
        mask_alpha = mask_img.point(lambda v: int(v * alpha) if v > 0 else 0)
        color_layer.putalpha(mask_alpha)

        overlay_layer = Image.alpha_composite(overlay_layer, color_layer)

    return Image.alpha_composite(image, overlay_layer).convert("RGB")

# =============================================================================
# UI state helpers (pure glue)
# =============================================================================

def ui_image_click(image, evt, points, labels):
    """Handle image click event."""
    if image is None or evt is None:
        return image, points or [], labels or []

    x, y = evt.index

    new_points = list(points or [])
    new_labels = list(labels or [])

    new_points.append([x, y])
    new_labels.append(1)

    preview_img = draw_points_on_image(image, new_points)
    return preview_img, new_points, new_labels


def ui_video_upload(video_path):
    """Extract first frame from uploaded video."""
    import cv2

    if not video_path:
        return None, [], []

    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None, [], []

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame_rgb, [], []


def ui_reset_points():
    return [], []


def ui_reset_all():
    return None, [], []
