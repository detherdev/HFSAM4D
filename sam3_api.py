# sam3_api.py
# Clean, deterministic SAM3 API layer (image + video)
# No UI dependencies, no SelectData, no unstable helpers
#
# NAMING CONVENTIONS (to prevent variable shadowing bugs):
#   input_*  → User-provided prompts (input_boxes, input_points, input_text)
#   pred_*   → Model predictions (pred_masks, pred_boxes, pred_scores)
#   track_*  → Temporal tracking state (for video, future use)
#
# Never reuse parameter names for output variables!

import torch
import numpy as np
import logging
import cv2
from PIL import Image
from sam3_core import get_model, device

logger = logging.getLogger(__name__)

# =============================================================================
# IMAGE APIs
# =============================================================================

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
    return_semantic=False,
):
    """
    Unified image segmentation API (PCS + PVS).

    Supports:
      - text prompts
      - point prompts (+ / -)
      - box prompts (+ / -)
      - mixed prompts
      - instance masks
      - optional semantic segmentation

    Returns:
      {
        "masks": Tensor[N, H, W],
        "boxes": Tensor[N, 4] | None,
        "scores": Tensor[N] | None,
        "semantic_mask": Tensor[H, W] | None
      }
    """
    
    # Preserve input parameters with clear naming (avoid shadowing later)
    input_boxes = boxes
    input_points = points

    use_tracker = bool(input_points or input_boxes)
    result = get_model("image_tracker" if use_tracker else "image_text")
    
    # Debug: Log what we got
    import logging
    logger = logging.getLogger(__name__)
    logger.info(f"get_model returned: type={type(result)}, len={len(result) if isinstance(result, (tuple, list)) else 'N/A'}")
    if isinstance(result, (tuple, list)):
        for i, item in enumerate(result):
            logger.info(f"  result[{i}]: {type(item)}")
    
    # Ensure we get exactly 2 values (model, processor)
    if isinstance(result, tuple) and len(result) == 2:
        model, processor = result
    else:
        raise ValueError(f"Expected (model, processor) tuple, got: {type(result)} with {len(result) if isinstance(result, (tuple, list)) else 'unknown'} elements")

    # Build processor kwargs dynamically - only include non-None values
    processor_kwargs = {
        "images": image,
        "return_tensors": "pt",
    }
    
    # Only add parameters if they have values
    if text:
        processor_kwargs["text"] = text
    
    if input_points:
        # ----------------------------
        # Normalize point inputs (CRITICAL)
        # ----------------------------
        # SAM3 expects 4 levels: [image, object, point, coords]
        # Format: [[[[x, y], [x2, y2]]]]
        
        # Ensure points is a list of [x, y] pairs
        if isinstance(input_points[0], (int, float)):
            # Single point as flat list: [x, y]
            # Wrap to [[x, y]]
            normalized_points = [input_points]
        else:
            # Already list of points: [[x, y], [x2, y2], ...]
            normalized_points = input_points
        
        # Add object level: [[[x, y], [x2, y2]]]
        # Add image level: [[[[x, y], [x2, y2]]]]
        processor_kwargs["input_points"] = [[normalized_points]]
        
        # Normalize labels similarly (3 levels: [image, object, points])
        if point_labels:
            if isinstance(point_labels, int):
                # Single label: 1
                normalized_labels = [point_labels]
            else:
                # List of labels: [1, 1, 0, ...]
                normalized_labels = point_labels
        else:
            # Default to positive labels for all points
            normalized_labels = [1] * len(normalized_points)
        
        # Add object level: [[1, 1, ...]]
        # Add image level: [[[1, 1, ...]]]
        processor_kwargs["input_labels"] = [[normalized_labels]]
    
    if input_boxes:
        # ----------------------------
        # Normalize box inputs (CRITICAL)
        # ----------------------------
        # boxes must be List[List[int]] → [[x1,y1,x2,y2], ...]
        # SAM3 expects: [batch, num_boxes, 4]
        # We receive: [[x1, y1, x2, y2], ...] or [x1, y1, x2, y2]
        
        if isinstance(input_boxes[0], (int, float)):
            # Single box as flat list: [x1, y1, x2, y2]
            # Wrap once: [[x1, y1, x2, y2]]
            normalized_boxes = [input_boxes]
        elif isinstance(input_boxes[0], list):
            # Already list of boxes: [[x1,y1,x2,y2], ...]
            # This is correct format, use as-is
            normalized_boxes = input_boxes
        else:
            raise ValueError(f"Invalid boxes format: {type(input_boxes[0])}")
        
        # Add batch dimension: [[[x1,y1,x2,y2], ...]]
        processor_kwargs["input_boxes"] = [normalized_boxes]

    inputs = processor(**processor_kwargs).to(device)

    with torch.no_grad():
        outputs = model(**inputs, multimask_output=multimask)

    # Check if processor has post_process_instance_segmentation
    # Sam3Processor (text) has it, Sam3TrackerProcessor (points/boxes) doesn't
    if hasattr(processor, 'post_process_instance_segmentation'):
        # Use instance segmentation post-processing (for text prompts)
        post_result = processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            mask_threshold=mask_threshold,
            target_sizes=inputs["original_sizes"].tolist(),
        )[0]
        
        # Safety checks: Ensure post-processing returned expected format
        assert isinstance(post_result, dict), f"Expected dict from post_process_instance_segmentation, got {type(post_result)}"
        assert "masks" in post_result, f"Missing 'masks' key in post_result. Keys: {list(post_result.keys())}"
        
        # Debug: Log what post_process_instance_segmentation returned
        logger.info(f"post_process_instance_segmentation returned: type={type(post_result)}")
        if isinstance(post_result, dict):
            logger.info(f"  Keys: {list(post_result.keys())}")
            for key, val in post_result.items():
                logger.info(f"  {key}: type={type(val)}, shape={getattr(val, 'shape', 'N/A')}")
        
        # Extract outputs with clear naming: pred_* for model predictions
        pred_masks = post_result["masks"]
        pred_boxes = post_result.get("boxes")
        pred_scores = post_result.get("scores")
    else:
        # Handle tracker output directly (for point/box prompts)
        # Get masks from output
        assert hasattr(outputs, 'pred_masks'), f"Expected 'pred_masks' in tracker output, got: {dir(outputs)}"
        
        # pred_masks could be [B, O, M, H, W] or [B, O, H, W]
        pred_masks = outputs.pred_masks
        
        # 1. Remove batch dimension [1, O, M, H, W] -> [O, M, H, W]
        if pred_masks.dim() >= 4 and pred_masks.shape[0] == 1:
            pred_masks = pred_masks.squeeze(0)
            
        # 2. Handle multimask dimension [O, M, H, W] -> [N, H, W]
        # Even if multimask=False, tracker often returns candidates
        if pred_masks.dim() == 4:
            # Pick the first/best candidate for each object
            pred_masks = pred_masks[:, 0, :, :]
            
        # 3. Final safety: Ensure we return [N, H, W]
        if pred_masks.dim() == 2:
            pred_masks = pred_masks.unsqueeze(0)
        
        # For tracker, we don't get boxes/scores from post-processing
        pred_boxes = None
        pred_scores = None

    # Convert bfloat16 to float32 for NumPy compatibility
    if hasattr(pred_masks, 'dtype') and pred_masks.dtype == torch.bfloat16:
        pred_masks = pred_masks.float()
    
    if pred_boxes is not None and hasattr(pred_boxes, 'dtype') and pred_boxes.dtype == torch.bfloat16:
        pred_boxes = pred_boxes.float()
    
    if pred_scores is not None and hasattr(pred_scores, 'dtype') and pred_scores.dtype == torch.bfloat16:
        pred_scores = pred_scores.float()

    response = {
        "masks": pred_masks,       # [N, H, W]
        "boxes": pred_boxes,       # [N, 4] or None
        "scores": pred_scores,     # [N] or None
    }

    # Optional semantic segmentation (correctly postprocessed)
    if return_semantic and hasattr(outputs, "semantic_seg"):
        semantic = processor.post_process_masks(
            outputs.semantic_seg,
            inputs["original_sizes"],
            binarize=True,
        )[0]
        # Convert bfloat16 to float32
        if hasattr(semantic, 'dtype') and semantic.dtype == torch.bfloat16:
            semantic = semantic.float()
        response["semantic_mask"] = semantic

    return response


def image_segment_batch_api(
    images,
    texts,
    threshold=0.5,
    mask_threshold=0.5,
):
    """
    Batch image segmentation (text-only, PCS).

    Args:
      images: List[PIL.Image | np.ndarray]
      texts: List[str | None]

    Returns:
      List of result dicts (same shape as image_segment_api output)
    """

    model, processor = get_model("image_text")

    # Build processor kwargs - handle None texts
    processor_kwargs = {
        "images": images,
        "return_tensors": "pt",
    }
    
    # Only add text if at least one is non-None
    if texts and any(t is not None for t in texts):
        processor_kwargs["text"] = texts

    inputs = processor(**processor_kwargs).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=inputs["original_sizes"].tolist(),
    )

    # Convert bfloat16 to float32 for all results
    for result in results:
        if hasattr(result["masks"], 'dtype') and result["masks"].dtype == torch.bfloat16:
            result["masks"] = result["masks"].float()
        
        if result.get("boxes") is not None:
            if hasattr(result["boxes"], 'dtype') and result["boxes"].dtype == torch.bfloat16:
                result["boxes"] = result["boxes"].float()
        
        if result.get("scores") is not None:
            if hasattr(result["scores"], 'dtype') and result["scores"].dtype == torch.bfloat16:
                result["scores"] = result["scores"].float()

    return results


# =============================================================================
# VIDEO APIs
# =============================================================================

def video_track_text_api(
    video_frames,
    text,
    max_frames=50,
    mask_threshold=0.5,
):
    """
    HYBRID text-based video tracking (Meta demo pattern):
    1. SLIDING INITIALIZATION: Try text detection on multiple frames until objects found
    2. Extract center points from detected masks
    3. Track with point-based propagation (more robust)

    Args:
      video_frames: List[np.ndarray RGB]
      text: str
      max_frames: int
      mask_threshold: float - threshold for mask binarization

    Returns:
      Dict[int, {
        "masks": List[Tensor[H, W]],
        "object_ids": List[int]
      }]
    """
    from PIL import Image
    
    num_frames = len(video_frames)
    h, w = video_frames[0].shape[:2]
    
    logger.info(f"HYBRID TEXT TRACKING: '{text}' on {num_frames} frames (max={max_frames})")
    
    # =========================================================================
    # STEP 1: SLIDING TEXT INITIALIZATION (Meta demo pattern)
    # =========================================================================
    # Try detection on multiple frames until we find objects
    # This handles cases where the object isn't visible at frame 0
    
    detection_stride = 5  # Try every 5th frame
    max_detection_attempts = min(20, num_frames // detection_stride)  # Try up to 20 times
    
    initial_masks = None
    detection_frame_idx = 0
    
    for attempt in range(max_detection_attempts):
        detection_frame_idx = attempt * detection_stride
        
        if detection_frame_idx >= num_frames:
            break
        
        frame_pil = Image.fromarray(video_frames[detection_frame_idx])
        
        try:
            detection_result = image_segment_api(
                image=frame_pil,
                text=text,
                threshold=0.3,  # Lower threshold for detection
                mask_threshold=mask_threshold,
            )
            
            initial_masks = detection_result["masks"]
            
            # Check if we found anything
            if initial_masks is not None:
                if torch.is_tensor(initial_masks):
                    if initial_masks.numel() > 0 and (initial_masks > mask_threshold).any():
                        logger.info(f"Frame {detection_frame_idx}: Found objects for '{text}' (attempt {attempt + 1})")
                        break
                elif hasattr(initial_masks, '__len__') and len(initial_masks) > 0:
                    logger.info(f"Frame {detection_frame_idx}: Found objects for '{text}' (attempt {attempt + 1})")
                    break
            
            logger.debug(f"Frame {detection_frame_idx}: No objects found, trying next frame...")
            initial_masks = None
            
        except Exception as e:
            logger.warning(f"Frame {detection_frame_idx}: Detection failed: {e}")
            continue
    
    if initial_masks is None or (hasattr(initial_masks, '__len__') and len(initial_masks) == 0):
        logger.warning(f"No objects found for '{text}' after {max_detection_attempts} attempts")
        return {}
    
    # Handle tensor vs list
    if torch.is_tensor(initial_masks):
        if initial_masks.dim() == 2:
            initial_masks = [initial_masks]
        elif initial_masks.dim() == 3:
            initial_masks = [initial_masks[i] for i in range(initial_masks.shape[0])]
    
    logger.info(f"Initialized {len(initial_masks)} objects from frame {detection_frame_idx}")
    
    # =========================================================================
    # STEP 2: Convert masks to center point prompts
    # =========================================================================
    objects = []
    
    for obj_id, mask in enumerate(initial_masks):
        # Convert to numpy if needed
        if torch.is_tensor(mask):
            if mask.dtype == torch.bfloat16:
                mask = mask.float()
            mask_np = mask.detach().cpu().numpy()
        else:
            mask_np = np.array(mask)
        
        # Squeeze extra dimensions
        while mask_np.ndim > 2:
            mask_np = np.squeeze(mask_np, axis=0)
        
        # Binarize with threshold
        mask_binary = (mask_np > mask_threshold).astype(np.uint8)
        
        if mask_binary.sum() == 0:
            logger.warning(f"Object {obj_id}: Empty mask, skipping")
            continue
        
        # Scale to original frame resolution if mask is different size
        mask_h, mask_w = mask_binary.shape
        if mask_h != h or mask_w != w:
            import cv2
            mask_binary = cv2.resize(mask_binary, (w, h), interpolation=cv2.INTER_NEAREST)
            mask_h, mask_w = h, w
        
        # =====================================================================
        # IMPROVED CENTROID EXTRACTION: Distance Transform
        # =====================================================================
        # Instead of simple mean (which can fall on background for U/C-shaped objects),
        # use Distance Transform to find the "deepest" interior point
        dist_img = cv2.distanceTransform(mask_binary, cv2.DIST_L2, 5)
        _, _, _, max_loc = cv2.minMaxLoc(dist_img)
        cx, cy = max_loc  # This is the most "interior" point
        
        # =====================================================================
        # MULTI-POINT PROMPTING: Sample 5 points for better accuracy
        # =====================================================================
        # SAM3 is significantly more accurate with 3-5 points than just one
        # Strategy: center point + 4 points at extremities (top, bottom, left, right)
        ys, xs = np.where(mask_binary)
        
        if len(xs) > 0 and len(ys) > 0:
            # Find extremities
            top_idx = np.argmin(ys)
            bottom_idx = np.argmax(ys)
            left_idx = np.argmin(xs)
            right_idx = np.argmax(xs)
            
            # Collect 5 points: center + 4 extremities
            points = [
                [cx, cy],  # Center (deepest interior point)
                [xs[top_idx], ys[top_idx]],  # Top
                [xs[bottom_idx], ys[bottom_idx]],  # Bottom
                [xs[left_idx], ys[left_idx]],  # Left
                [xs[right_idx], ys[right_idx]],  # Right
            ]
            
            # Remove duplicates (in case extremities overlap with center)
            unique_points = []
            seen = set()
            for px, py in points:
                key = (px, py)
                if key not in seen:
                    unique_points.append([px, py])
                    seen.add(key)
            
            # Ensure we have at least 1 point (fallback to center if all duplicates)
            if len(unique_points) == 0:
                unique_points = [[cx, cy]]
            
            # Limit to 5 points max (SAM3 works best with 3-5 points)
            if len(unique_points) > 5:
                unique_points = unique_points[:5]
            
            objects.append({
                "id": obj_id,
                "points": unique_points,
                "labels": [1] * len(unique_points),  # All foreground points
            })
            
            logger.info(f"Object {obj_id}: {len(unique_points)} points extracted (center=({cx}, {cy}))")
        else:
            # Fallback to single center point if mask extraction fails
            objects.append({
                "id": obj_id,
                "points": [[cx, cy]],
                "labels": [1],
            })
            logger.info(f"Object {obj_id}: fallback to single point center=({cx}, {cy})")
    
    if not objects:
        logger.warning("No valid object prompts extracted from masks")
        return {}
    
    # =========================================================================
    # STEP 3: Track with point-based propagation (robust tracking)
    # =========================================================================
    logger.info(f"Starting point-based tracking with {len(objects)} objects from frame {detection_frame_idx}")
    
    return video_track_points_api(
        video_frames=video_frames,
        objects=objects,
        max_frames=max_frames,
        start_frame_idx=detection_frame_idx,
    )


def video_track_points_api(
    video_frames,
    objects,
    max_frames=None,
    start_frame_idx=0,
):
    """
    Multi-object video tracking with visual prompts (PVS).

    Args:
      video_frames: List[np.ndarray RGB]
      objects: [
        {
          "id": int,
          "points": [[x, y], ...],
          "labels": [1 | 0, ...]
        }
      ]
      max_frames: int | None
      start_frame_idx: int - frame to initialize tracking from

    Returns:
      Dict[int, {
        "masks": List[Tensor[H, W]],
        "object_ids": List[int]
      }]
    """

    model, processor = get_model("video_tracker")

    session = processor.init_video_session(
        video=video_frames,
        inference_device=device,
        dtype=torch.bfloat16,
    )

    # Required for correct scaling
    h, w = video_frames[0].shape[:2]
    num_frames = len(video_frames)

    # =========================================================================
    # INITIALIZATION on start_frame_idx ONLY
    # =========================================================================
    # SAM3 requires all prompts on a SINGLE conditioning frame
    # Cannot add prompts to multiple frames - causes "maskmem_features cannot be empty" error
    
    logger.info(f"Initializing {len(objects)} object(s) on frame {start_frame_idx}")
    
    for obj in objects:
        processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=start_frame_idx,
            obj_ids=obj["id"],
            input_points=[[obj["points"]]],
            input_labels=[[obj["labels"]]],
            original_size=[h, w],
        )

    results = {}
    frame_count = 0
    consecutive_empty_frames = 0
    last_reinject_frame = start_frame_idx - 10  # Relative to start frame

    for out in model.propagate_in_video_iterator(session, start_frame_idx=start_frame_idx):
        frame_idx = int(out.frame_idx)
        frame_count += 1

        object_ids = []
        masks = []
        mask_pixel_counts = []

        # ✅ SAM3 VIDEO CONTRACT: out.obj_id_to_mask is Dict[int, Tensor[H, W]]
        for obj_id, mask in out.obj_id_to_mask.items():
            object_ids.append(int(obj_id))

            if mask.dtype == torch.bfloat16:
                mask = mask.float()

            pixel_count = (mask > 0).sum().item()
            mask_pixel_counts.append(pixel_count)

            masks.append(mask.detach().cpu())

        # =========================================================================
        # OBJECT RE-INJECTION (Meta fallback pattern)
        # =========================================================================
        if len(object_ids) == 0:
            consecutive_empty_frames += 1
            
            if consecutive_empty_frames >= 3 and (frame_idx - last_reinject_frame) > 10:
                logger.warning(f"Frame {frame_idx}: Lost all objects, re-injecting prompts")
                for obj in objects:
                    try:
                        processor.add_inputs_to_inference_session(
                            inference_session=session,
                            frame_idx=frame_idx,
                            obj_ids=obj["id"],
                            input_points=[[obj["points"]]],
                            input_labels=[[obj["labels"]]],
                            original_size=[h, w],
                        )
                    except Exception as e:
                        logger.warning(f"Re-injection failed: {e}")
                last_reinject_frame = frame_idx
        else:
            consecutive_empty_frames = 0

        results[frame_idx] = {
            "object_ids": object_ids,
            "masks": masks,
        }
        
        # Debug logging every 10 frames
        if frame_count % 10 == 0:
            logger.info(f"Video point tracking: frame {frame_idx}, {len(object_ids)} objects, pixels={mask_pixel_counts}")

        if max_frames and out.frame_idx >= max_frames - 1:
            break

    logger.info(f"Video point tracking complete: {frame_count} frames processed, {len(results)} unique frame indices")
    return results
