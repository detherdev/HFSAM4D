# sam3_api.py
# Clean, deterministic SAM3 API layer (image + video)
# No UI dependencies, no SelectData, no unstable helpers

import torch
import numpy as np
from PIL import Image
from sam3_core import get_model, device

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

    use_tracker = bool(points or boxes)
    model, processor = get_model("image_tracker" if use_tracker else "image_text")

    # SAM3 expects nested prompt dimensions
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
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs, multimask_output=multimask)

    # Instance segmentation (SAM3-native)
    result = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=inputs["original_sizes"].tolist(),
    )[0]

    response = {
        "masks": result["masks"],            # [N, H, W]
        "boxes": result.get("boxes"),         # [N, 4] or None
        "scores": result.get("scores"),       # [N] or None
    }

    # Optional semantic segmentation (correctly postprocessed)
    if return_semantic and hasattr(outputs, "semantic_seg"):
        semantic = processor.post_process_masks(
            outputs.semantic_seg,
            inputs["original_sizes"],
            binarize=True,
        )[0]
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

    inputs = processor(
        images=images,
        text=texts,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=inputs["original_sizes"].tolist(),
    )

    return results


# =============================================================================
# VIDEO APIs
# =============================================================================

def video_track_text_api(
    video_frames,
    text,
    max_frames=50,
):
    """
    Text-based video tracking (PCS).

    Args:
      video_frames: List[np.ndarray RGB]
      text: str
      max_frames: int

    Returns:
      Dict[int, {
        "masks": Tensor[N, H, W],
        "object_ids": List[int]
      }]
    """

    model, processor = get_model("video_text")

    session = processor.init_video_session(
        video=video_frames,
        inference_device=device,
        dtype=torch.bfloat16,
    )

    session = processor.add_text_prompt(session, text=text)

    outputs = {}

    for out in model.propagate_in_video_iterator(
        session,
        max_frame_num_to_track=max_frames,
    ):
        masks = processor.post_process_masks(
            [out.pred_masks],
            original_sizes=[[session.video_height, session.video_width]],
            binarize=True,
        )[0]

        outputs[out.frame_idx] = {
            "masks": masks,
            "object_ids": list(range(1, masks.shape[0] + 1)),
        }

    return outputs


def video_track_points_api(
    video_frames,
    objects,
    max_frames=None,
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

    Returns:
      Dict[int, Tensor[N, H, W]]
    """

    model, processor = get_model("video_tracker")

    session = processor.init_video_session(
        video=video_frames,
        inference_device=device,
        dtype=torch.bfloat16,
    )

    # Required for correct scaling
    h, w = video_frames[0].shape[:2]

    # Add all object prompts on frame 0
    for obj in objects:
        processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=obj["id"],
            input_points=[[obj["points"]]],
            input_labels=[[obj["labels"]]],
            original_size=[h, w],
        )

    results = {}

    for out in model.propagate_in_video_iterator(session):
        masks = processor.post_process_masks(
            [out.pred_masks],
            original_sizes=[[session.video_height, session.video_width]],
            binarize=True,
        )[0]

        results[out.frame_idx] = masks

        if max_frames and out.frame_idx >= max_frames - 1:
            break

    return results
