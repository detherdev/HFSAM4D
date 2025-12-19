# app_webrtc.py
# Real-time WebRTC streaming demo for SAM3 (CLEAN + SAFE)

import gradio as gr
import torch
import numpy as np
from PIL import Image
import spaces

from sam3_core import get_model, device
from sam3_ui import overlay_masks, draw_points_on_image

print("🎥 SAM3 WebRTC Streaming (Clean Mode)")

# Enable performance optimizations
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# =============================================================================
# STREAM PROCESSOR
# =============================================================================

@spaces.GPU
def process_stream_frame(
    frame: np.ndarray,
    click_x: int,
    click_y: int,
    session_state: dict,
):
    """
    Process a single streaming frame with persistent SAM3 session.
    """

    if frame is None:
        return frame, session_state

    # Initialize per-session state
    if session_state is None:
        session_state = {
            "session": None,
            "points": [],
            "labels": [],
            "initialized": False,
            "model": None,
            "processor": None,
            "h": frame.shape[0],
            "w": frame.shape[1],
        }

    # Lazy initialization (ONCE)
    if not session_state["initialized"]:
        model, processor = get_model("video_tracker")
        session = processor.init_video_session(
            video=[frame],
            inference_device=device,
            dtype=torch.bfloat16,
        )

        session_state.update({
            "session": session,
            "model": model,
            "processor": processor,
            "initialized": True,
        })

        print("✅ WebRTC session initialized")

    model = session_state["model"]
    processor = session_state["processor"]
    session = session_state["session"]

    # Add new point prompt
    if click_x >= 0 and click_y >= 0:
        session_state["points"].append([int(click_x), int(click_y)])
        session_state["labels"].append(1)

        processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=1,
            input_points=[[session_state["points"]]],
            input_labels=[[session_state["labels"]]],
            original_size=[session_state["h"], session_state["w"]],
        )

    # No prompt → return original frame
    if not session_state["points"]:
        return frame, session_state

    # Inject current frame into session
    session.video.append(frame)

    # Run SAM3 propagation for ONE frame only
    out = next(
        model.propagate_in_video_iterator(
            session,
            start_frame_idx=len(session.video) - 1,
            max_frame_num_to_track=1,
        )
    )

    masks = processor.post_process_masks(
        [out.pred_masks],
        original_sizes=[[session.video_height, session.video_width]],
        binarize=True,
    )[0]  # [N, H, W]

    # Overlay results
    result_img = overlay_masks(Image.fromarray(frame), masks)
    result_img = draw_points_on_image(result_img, session_state["points"])

    return np.array(result_img), session_state


def reset_stream():
    """Reset WebRTC session."""
    print("🔄 WebRTC session reset")
    return None, "Session reset. Click to add new prompt."


# =============================================================================
# UI
# =============================================================================

with gr.Blocks(title="SAM3 WebRTC Streaming") as demo:
    gr.Markdown("# 🎥 SAM3 Real-Time Segmentation (WebRTC)")
    gr.Markdown(
        """
        **Low-latency streaming segmentation using SAM3.**

        - Click on an object to start tracking
        - Uses visual prompts (points)
        - Optimized for H200 latency
        """
    )

    session_state = gr.State(None)

    with gr.Row():
        with gr.Column():
            webcam = gr.Image(
                sources=["webcam"],
                streaming=True,
                label="Webcam",
            )

            click_x = gr.Number(value=-1, visible=False)
            click_y = gr.Number(value=-1, visible=False)

            reset_btn = gr.Button("Reset Session")
            status = gr.Textbox(value="Ready")

        with gr.Column():
            output = gr.Image(
                streaming=True,
                label="Segmented Output",
            )

    webcam.stream(
        process_stream_frame,
        inputs=[webcam, click_x, click_y, session_state],
        outputs=[output, session_state],
    )

    # Manual click input (until JS-based click capture is added)
    gr.Markdown("### Manual Prompt (Testing)")
    with gr.Row():
        mx = gr.Number(label="X", value=320)
        my = gr.Number(label="Y", value=240)
        add_btn = gr.Button("Add Point")

    def add_manual_point(x, y):
        return x, y

    add_btn.click(
        add_manual_point,
        inputs=[mx, my],
        outputs=[click_x, click_y],
    )

    reset_btn.click(
        reset_stream,
        outputs=[session_state, status],
    )

if __name__ == "__main__":
    demo.launch(debug=True)
