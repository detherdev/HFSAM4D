# app.py
# Gradio UI ONLY (no public API surface)
# Mounted by server.py at /ui

import gradio as gr
import spaces
import cv2
import tempfile
import numpy as np
from PIL import Image

from sam3_api import (
    image_segment_api,
    image_segment_batch_api,
    video_track_text_api,
    video_track_points_api,
)

from sam3_ui import (
    draw_points_on_image,
    draw_boxes_on_image,
    overlay_masks,
)

# =============================================================================
# IMAGE HANDLERS
# =============================================================================

@spaces.GPU
def process_image_text(image, text_prompt, threshold, mask_threshold):
    if image is None or not text_prompt:
        return image, "Please provide an image and a text prompt."

    try:
        result = image_segment_api(
            image=image,
            text=text_prompt,
            threshold=threshold,
            mask_threshold=mask_threshold,
        )

        final_img = overlay_masks(image, result["masks"])
        info = f"Objects found: {len(result['masks'])}"

        return final_img, info
    except Exception as e:
        return image, f"Error: {e}"


@spaces.GPU
def process_image_tracker_api(image, points, labels, multimask):
    if image is None or not points:
        return image, points, labels

    result = image_segment_api(
        image=image,
        points=points,
        point_labels=labels,
        multimask=multimask,
    )

    final_img = overlay_masks(image, result["masks"])
    final_img = draw_points_on_image(final_img, points)

    return final_img, points, labels


def process_image_tracker_wrapper(image, points_state, labels_state, multimask, evt: gr.SelectData):
    if image is None or evt is None:
        return image, points_state, labels_state

    x, y = evt.index
    points_state = (points_state or []) + [[x, y]]
    labels_state = (labels_state or []) + [1]

    return process_image_tracker_api(image, points_state, labels_state, multimask)


# =============================================================================
# VIDEO HELPERS
# =============================================================================

def get_first_frame(video_path):
    if not video_path:
        return None
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ret else None


@spaces.GPU(duration=lambda *args: args[-1] if len(args) > 0 else 60)
def process_video_text(video_path, text_prompt, max_frames, timeout_seconds):
    if not video_path or not text_prompt:
        return None, "Missing video or prompt."

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or (max_frames and count >= max_frames):
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        count += 1
    cap.release()

    outputs = video_track_text_api(frames, text_prompt, max_frames)

    output_path = tempfile.mktemp(suffix=".mp4")
    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    for idx, frame in enumerate(frames):
        if idx in outputs:
            masks = outputs[idx]["masks"]
            frame = np.array(overlay_masks(Image.fromarray(frame), masks))
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    out.release()
    return output_path, "Done!"


@spaces.GPU(duration=lambda *args: args[-1] if len(args) > 0 else 60)
def process_video_tracker(video_path, points_state, labels_state, max_frames, timeout_seconds):
    if not video_path or not points_state:
        return None, "Please select points on the first frame."

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or (max_frames and count >= max_frames):
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        count += 1
    cap.release()

    objects = [{
        "id": 1,
        "points": points_state,
        "labels": labels_state,
    }]

    results = video_track_points_api(frames, objects, max_frames)

    output_path = tempfile.mktemp(suffix=".mp4")
    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    for idx, frame in enumerate(frames):
        if idx in results:
            frame = np.array(
                overlay_masks(Image.fromarray(frame), results[idx])
            )
        out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    out.release()
    return output_path, "Tracking complete!"


# =============================================================================
# UI ASSEMBLY
# =============================================================================

with gr.Blocks(title="SAM3 Ultimate Suite") as demo:
    gr.Markdown("# 🚀 SAM3 — Promptable Segmentation (UI)")
    gr.Markdown("**REST API lives under `/v1/*`. This UI is for interactive use only.**")

    with gr.Tabs():

        # IMAGE + TEXT
        with gr.Tab("🖼️ Image — Text"):
            img = gr.Image(type="pil")
            txt = gr.Textbox(label="Text Prompt")
            thresh = gr.Slider(0, 1, value=0.5)
            mask_thresh = gr.Slider(0, 1, value=0.5)
            btn = gr.Button("Segment")
            out = gr.Image(type="pil")
            info = gr.Textbox()

            btn.click(
                process_image_text,
                [img, txt, thresh, mask_thresh],
                [out, info],
            )

        # IMAGE + POINTS
        with gr.Tab("🖱️ Image — Points"):
            img2 = gr.Image(type="pil", interactive=True)
            multimask = gr.Checkbox(label="Multimask")
            pts = gr.State([])
            lbls = gr.State([])
            out2 = gr.Image(type="pil")

            img2.select(
                process_image_tracker_wrapper,
                inputs=[img2, pts, lbls, multimask],
                outputs=[out2, pts, lbls],
                api_name=False,
            )

        # VIDEO + TEXT
        with gr.Tab("🎥 Video — Text"):
            v = gr.Video()
            txtv = gr.Textbox(label="Text Prompt")
            maxf = gr.Slider(10, 500, value=50)
            dur = gr.Radio([60, 120], value=60)
            vb = gr.Button("Run")
            vo = gr.Video()
            vs = gr.Textbox()

            vb.click(
                process_video_text,
                [v, txtv, maxf, dur],
                [vo, vs],
            )

        # VIDEO + POINTS
        with gr.Tab("🎯 Video — Points"):
            v2 = gr.Video()
            frame0 = gr.Image(interactive=True)
            maxf2 = gr.Slider(10, 500, value=50)
            dur2 = gr.Radio([60, 120], value=60)
            vb2 = gr.Button("Track")
            vo2 = gr.Video()
            vs2 = gr.Textbox()
            pts2 = gr.State([])
            lbls2 = gr.State([])

            def on_video_upload(p):
                return get_first_frame(p), [], []

            v2.change(on_video_upload, v2, [frame0, pts2, lbls2], api_name=False)

            def add_point(p, pts, lbls, evt: gr.SelectData):
                if evt is None:
                    return p, pts, lbls
                x, y = evt.index
                return p, pts + [[x, y]], lbls + [1]

            frame0.select(add_point, [frame0, pts2, lbls2], [frame0, pts2, lbls2], api_name=False)

            vb2.click(
                process_video_tracker,
                [v2, pts2, lbls2, maxf2, dur2],
                [vo2, vs2],
            )

if __name__ == "__main__":
    demo.launch(debug=True)
