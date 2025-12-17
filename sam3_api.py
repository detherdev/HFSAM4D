# sam3_api.py
# API endpoints (Gradio-safe, ZeroGPU-ready)
import torch
import numpy as np
import cv2
from PIL import Image
import tempfile
from sam3_core import get_model, device

# ============================================================================
# ✅ Unified Image Segmentation API
# ============================================================================

def image_segment_api(
    image,
    text=None,
    points=None,
    point_labels=None,
    boxes=None,
    box_labels=None,
    multimask=False,
    threshold=0.5,
    mask_threshold=0.5,
    return_semantic=False
):
    """
    Unified image segmentation API.
    Supports: text, points (+/-), boxes (+/-), mixed prompts, instance + semantic masks.
    
    Args:
        image: PIL Image or numpy array
        text: Text prompt (optional)
        points: List of [x, y] coordinates (optional)
        point_labels: List of labels (1=foreground, 0=background) (optional)
        boxes: List of [x1, y1, x2, y2] boxes (optional)
        box_labels: List of box labels (optional)
        multimask: Whether to return multiple masks
        threshold: Confidence threshold
        mask_threshold: Mask binarization threshold
        return_semantic: Whether to return semantic segmentation mask
    
    Returns:
        dict with keys: masks, boxes, scores, (semantic_mask if requested)
    """
    use_tracker = bool(points or boxes)
    model, processor = get_model("image_tracker" if use_tracker else "image_text")

    # Format inputs
    input_points = [[points]] if points else None
    input_labels = [[point_labels]] if point_labels else None
    input_boxes = [[boxes]] if boxes else None
    input_boxes_labels = [[box_labels]] if box_labels else None

    inputs = processor(
        images=image,
        text=text,
        input_points=input_points,
        input_labels=input_labels,
        input_boxes=input_boxes,
        input_boxes_labels=input_boxes_labels,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs, multimask_output=multimask)

    # Handle multimask selection
    if multimask and hasattr(outputs, 'iou_scores') and outputs.iou_scores is not None:
        # Select best mask based on IoU scores
        scores = outputs.iou_scores.cpu().numpy()[0, 0]
        best_idx = np.argmax(scores)
    else:
        best_idx = None

    result = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=inputs["original_sizes"].tolist()
    )[0]

    # Select best mask if multimask was used
    if best_idx is not None and result["masks"].shape[0] > 1:
        result["masks"] = result["masks"][best_idx:best_idx+1]
        if result.get("scores") is not None:
            result["scores"] = result["scores"][best_idx:best_idx+1]

    response = {
        "masks": result["masks"],
        "boxes": result.get("boxes"),
        "scores": result.get("scores"),
    }

    if return_semantic and hasattr(outputs, "semantic_seg"):
        response["semantic_mask"] = outputs.semantic_seg

    return response

# ============================================================================
# ✅ Batch Image API
# ============================================================================

def image_segment_batch_api(images, texts, threshold=0.5, mask_threshold=0.5):
    """
    Batch image segmentation API.
    
    Args:
        images: List of PIL Images or numpy arrays
        texts: List of text prompts (one per image)
        threshold: Confidence threshold
        mask_threshold: Mask binarization threshold
    
    Returns:
        List of result dictionaries
    """
    model, processor = get_model("image_text")

    inputs = processor(images=images, text=texts, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=inputs["original_sizes"].tolist()
    )

    return results

# ============================================================================
# ✅ Video APIs
# ============================================================================

def video_track_text_api(video_frames, text, max_frames=50):
    """
    Text-based video tracking (PCS - Promptable Class Segmentation).
    
    Args:
        video_frames: List of frames (numpy arrays or PIL Images)
        text: Text prompt describing objects to track
        max_frames: Maximum number of frames to process
    
    Returns:
        dict mapping frame_idx to processed outputs
    """
    model, processor = get_model("video_text")

    session = processor.init_video_session(
        video=video_frames,
        inference_device=device,
        dtype=torch.bfloat16,
    )

    session = processor.add_text_prompt(session, text=text)

    outputs = {}
    for out in model.propagate_in_video_iterator(session, max_frame_num_to_track=max_frames):
        outputs[out.frame_idx] = processor.postprocess_outputs(session, out)

    return outputs

def video_track_points_api(video_frames, objects, max_frames=None):
    """
    Multi-object visual video tracking (PVS - Promptable Video Segmentation).
    
    Args:
        video_frames: List of frames (numpy arrays or PIL Images)
        objects: List of objects, each with:
            - id: object ID
            - points: List of [x, y] coordinates
            - labels: List of labels (1=foreground, 0=background)
        max_frames: Maximum number of frames to process (None = all frames)
    
    Returns:
        dict mapping frame_idx to masks
    """
    model, processor = get_model("video_tracker")

    session = processor.init_video_session(
        video=video_frames,
        inference_device=device,
        dtype=torch.bfloat16,
    )

    # Add all objects to the session
    for obj in objects:
        processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=obj["id"],
            input_points=[[obj["points"]]],
            input_labels=[[obj["labels"]]],
        )

    # Process first frame
    model(session, frame_idx=0)

    # Track through video
    results = {}
    for out in model.propagate_in_video_iterator(session):
        masks = processor.post_process_masks(
            [out.pred_masks],
            original_sizes=[[session.video_height, session.video_width]],
            binarize=True
        )[0]
        results[out.frame_idx] = masks
        
        if max_frames and out.frame_idx >= max_frames - 1:
            break

    return results

def video_track_text_to_file(video_path, text, max_frames=50, output_path=None):
    """
    Text-based video tracking that outputs a video file.
    
    Args:
        video_path: Path to input video file
        text: Text prompt
        max_frames: Maximum frames to process
        output_path: Output video path (optional, creates temp file if None)
    
    Returns:
        Path to output video file
    """
    from PIL import Image
    from sam3_ui import overlay_masks
    
    # Load video frames
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    frames = []
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or (max_frames > 0 and frame_count >= max_frames):
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_count += 1
    cap.release()
    
    # Process with API
    outputs = video_track_text_api(frames, text, max_frames)
    
    # Create output video
    if output_path is None:
        output_path = tempfile.mktemp(suffix=".mp4")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame_idx, frame in enumerate(frames):
        if frame_idx in outputs:
            processed = outputs[frame_idx]
            if 'masks' in processed:
                masks = processed['masks']
                if masks.ndim == 4:
                    masks = masks.squeeze(1)
                frame_img = Image.fromarray(frame)
                res_frame = overlay_masks(frame_img, masks)
                frame = np.array(res_frame)
        
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    
    out.release()
    return output_path
