# sam3_ui.py
# UI glue only (SelectData, ImageEditor) - no SAM logic
import gradio as gr
from PIL import Image, ImageDraw
import numpy as np

# ============================================================================
# UI Helper Functions
# ============================================================================

def draw_points_on_image(image, points):
    """Draw red points on image for visual feedback."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)
    
    for pt in points:
        x, y = pt
        r = 5
        draw.ellipse((x-r, y-r, x+r, y+r), fill="red", outline="white")
    
    return draw_img

def draw_boxes_on_image(image, boxes):
    """Draw blue rectangles on image for visual feedback."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)
    
    for box in boxes:
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="blue", width=2)
    
    return draw_img

def overlay_masks(image, masks, alpha=0.5):
    """Overlay masks on image with colors."""
    import matplotlib
    import torch
    
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image = image.convert("RGBA")
    
    if masks is None or len(masks) == 0:
        return image
    
    if isinstance(masks, torch.Tensor):
        masks = masks.cpu().numpy()
    
    masks = masks.astype(np.uint8)
    if masks.ndim == 4:
        masks = masks[0]
    if masks.ndim == 3 and masks.shape[0] == 1:
        masks = masks[0]
    
    n_masks = masks.shape[0] if masks.ndim == 3 else 1
    if masks.ndim == 2:
        masks = [masks]
        n_masks = 1
    
    try:
        cmap = matplotlib.colormaps["rainbow"].resampled(max(n_masks, 1))
    except AttributeError:
        import matplotlib.cm as cm
        cmap = cm.get_cmap("rainbow").resampled(max(n_masks, 1))
    
    colors = [tuple(int(c * 255) for c in cmap(i)[:3]) for i in range(n_masks)]
    overlay_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    
    for i, mask in enumerate(masks):
        mask_img = Image.fromarray((mask * 255).astype(np.uint8))
        if mask_img.size != image.size:
            mask_img = mask_img.resize(image.size, resample=Image.NEAREST)
        color = colors[i]
        color_layer = Image.new("RGBA", image.size, color + (0,))
        mask_alpha = mask_img.point(lambda v: int(v * alpha) if v > 0 else 0)
        color_layer.putalpha(mask_alpha)
        overlay_layer = Image.alpha_composite(overlay_layer, color_layer)
    
    return Image.alpha_composite(image, overlay_layer).convert("RGB")

# ============================================================================
# UI Event Handlers (Pure Glue - No SAM Logic)
# ============================================================================

def ui_image_click(image, evt, points, labels):
    """Handle image click event - adds point to state."""
    if evt is None or image is None:
        return image, points, labels
    
    x, y = evt.index
    if points is None:
        points = []
    if labels is None:
        labels = []
    
    points.append([x, y])
    labels.append(1)  # Default to foreground
    
    # Draw points on image for feedback
    preview_img = draw_points_on_image(image, points)
    
    return preview_img, points, labels

def ui_video_upload(video_path):
    """Handle video upload - extract first frame."""
    import cv2
    
    if not video_path:
        return None, [], []
    
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame_rgb, [], []
    
    return None, [], []

def ui_reset_points():
    """Reset points and labels."""
    return [], []

def ui_reset_all():
    """Reset everything."""
    return None, [], []

