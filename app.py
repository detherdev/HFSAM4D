# app.py
# Assembly + launch - uses sam3_core, sam3_api, sam3_ui
import gradio as gr
import spaces
import cv2
import tempfile
import numpy as np
from PIL import Image

# Import our refactored modules
from sam3_core import get_model, device
from sam3_api import (
    image_segment_api,
    image_segment_batch_api,
    video_track_text_api,
    video_track_points_api,
    video_track_text_to_file
)
from sam3_ui import (
    draw_points_on_image,
    draw_boxes_on_image,
    overlay_masks,
    ui_image_click,
    ui_video_upload,
    ui_reset_points,
    ui_reset_all
)

# ============================================================================
# GPU-Wrapped API Functions (ZeroGPU decorators)
# ============================================================================

@spaces.GPU
def process_image_text(image, text_prompt, threshold, mask_threshold):
    """Process image with text prompt."""
    if image is None or not text_prompt:
        return image, "Please provide an image and a text prompt."
    
    try:
        result = image_segment_api(
            image=image,
            text=text_prompt,
            threshold=threshold,
            mask_threshold=mask_threshold
        )
        
        final_img = overlay_masks(image, result["masks"])
        info = f"Objects found: {len(result['masks'])}\nScores: {result.get('scores', 'N/A')}"
        
        return final_img, info
    except Exception as e:
        return image, f"Error: {str(e)}"

@spaces.GPU
def process_image_tracker_api(image, points, labels, multimask):
    """API-safe endpoint for image tracker."""
    if image is None or not points:
        return image, points, labels

    try:
        result = image_segment_api(
            image=image,
            points=points,
            point_labels=labels,
            multimask=multimask
        )
        
        final_img = overlay_masks(image, result["masks"])
        final_img = draw_points_on_image(final_img, points)
        
        return final_img, points, labels
    except Exception as e:
        print(f"API Tracker Error: {e}")
        return image, points, labels

@spaces.GPU
def process_image_tracker_gpu(image, x, y, points_state, labels_state, multimask):
    """Process image tracker with point click."""
    if image is None:
        return image, [], []
    if points_state is None:
        points_state = []
    if labels_state is None:
        labels_state = []
    
    points_state.append([x, y])
    labels_state.append(1)
    
    try:
        result = image_segment_api(
            image=image,
            points=points_state,
            point_labels=labels_state,
            multimask=multimask
        )
        
        masks_to_show = result["masks"]
        final_img = overlay_masks(image, masks_to_show)
        final_img = draw_points_on_image(final_img, points_state)
        
        return final_img, points_state, labels_state
    except Exception as e:
        print(f"Tracker Error: {e}")
        return image, points_state, labels_state

def process_image_tracker_wrapper(image, points_state, labels_state, multimask, evt: gr.SelectData):
    """Wrapper for Gradio SelectData events."""
    if evt is None or image is None:
        return image, points_state, labels_state
    x, y = evt.index
    return process_image_tracker_gpu(image, x, y, points_state, labels_state, multimask)

@spaces.GPU
def process_image_box(image, box, multimask):
    """Process image segmentation using bounding box."""
    if image is None or box is None:
        return image, None
    
    try:
        result = image_segment_api(
            image=image,
            boxes=[box],
            multimask=multimask
        )
        
        final_img = overlay_masks(image, result["masks"])
        final_img = draw_boxes_on_image(final_img, [box])
        
        return final_img, result["masks"][0] if len(result["masks"]) > 0 else None
    except Exception as e:
        print(f"Box Error: {e}")
        return image, None

@spaces.GPU(duration=lambda *args: args[-1] if len(args) > 0 else 60)
def process_video_text(video_path, text_prompt, max_frames, timeout_seconds):
    """Process video with text prompt."""
    if not video_path or not text_prompt:
        return None, "Missing video or prompt."
    
    try:
        output_path = video_track_text_to_file(
            video_path=video_path,
            text=text_prompt,
            max_frames=max_frames
        )
        return output_path, "Done!"
    except Exception as e:
        return None, f"Error: {str(e)}"

def get_first_frame(video_path):
    """Extract first frame from video."""
    if not video_path:
        return None
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None

def add_point_video_preview(video_path, points_state, labels_state, evt: gr.SelectData):
    """Add point to video preview (CPU-only visual feedback)."""
    if not video_path or evt is None:
        return None, points_state, labels_state
    
    orig_frame = get_first_frame(video_path)
    if orig_frame is None:
        return None, points_state, labels_state
    
    orig_img = Image.fromarray(orig_frame)
    x, y = evt.index
    
    if points_state is None:
        points_state = []
    if labels_state is None:
        labels_state = []
    
    points_state.append([x, y])
    labels_state.append(1)
    
    preview_img = draw_points_on_image(orig_img, points_state)
    return preview_img, points_state, labels_state

@spaces.GPU(duration=lambda *args: args[-1] if len(args) > 0 else 60)
def process_video_tracker_gpu(video_path, points_state, labels_state, max_frames, timeout_seconds):
    """Process video tracking with points."""
    if not video_path or not points_state:
        return None, "Please click on the frame first."
    
    try:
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
        
        # Use API
        objects = [{
            "id": 1,
            "points": points_state,
            "labels": labels_state
        }]
        
        results = video_track_points_api(frames, objects, max_frames)
        
        # Create output video
        output_path = tempfile.mktemp(suffix=".mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame_idx, frame in enumerate(frames):
            if frame_idx in results:
                masks = results[frame_idx]
                orig_frame = Image.fromarray(frame)
                res_frame = overlay_masks(orig_frame, masks[:, 0, :, :] if masks.ndim == 4 else masks)
                frame = np.array(res_frame)
            
            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        
        out.release()
        return output_path, "Tracking Finished!"
    except Exception as e:
        print(f"Video Tracker Error: {e}")
        return None, f"Fatal Error: {str(e)}"

# ============================================================================
# Gradio UI Assembly
# ============================================================================

with gr.Blocks(title="SAM3 Ultimate Suite") as demo:
    gr.Markdown("# 🚀 SAM 3 : Unified Promptable Segmentation")
    gr.Markdown("**API-first design. Clean architecture with separated concerns.**")
    gr.Markdown("This application utilizes **all the powerful features of the SAM 3 model** for segmenting images and videos using text or visual prompts.")

    with gr.Tabs():
        # TAB 1 : IMAGE + TEXT
        with gr.Tab("🖼️ Image - Text Prompt"):
            gr.Markdown("### Segment objects by description\nSimply upload an image and type the name of the objects you want to detect (e.g., 'cat', 'wheel', 'person').")
            with gr.Row():
                with gr.Column():
                    i1_input = gr.Image(type="pil", label="Input Image")
                    i1_text = gr.Textbox(label="Text Prompt", placeholder="e.g.: cat, wheel, person")
                    with gr.Accordion("Advanced Settings", open=False):
                        i1_thresh = gr.Slider(0.0, 1.0, value=0.5, label="Confidence Threshold")
                        i1_mask_thresh = gr.Slider(0.0, 1.0, value=0.5, label="Mask Threshold")
                    i1_btn = gr.Button("Segment Image", variant="primary")
                with gr.Column():
                    i1_output = gr.Image(type="pil", label="Result")
                    i1_info = gr.Textbox(label="Details", lines=2)
            
            i1_btn.click(process_image_text, [i1_input, i1_text, i1_thresh, i1_mask_thresh], [i1_output, i1_info])

        # TAB 2 : IMAGE + TRACKER
        with gr.Tab("🖱️ Image - Visual Tracker"):
            gr.Markdown("### Segment objects by clicking\nUpload an image and click on the object you wish to segment. You can click multiple times to refine the selection.")
            with gr.Row():
                with gr.Column():
                    i2_input = gr.Image(type="pil", label="Input Image (Click to add points)", interactive=True)
                    i2_multimask = gr.Checkbox(label="Return Multiple Masks (Handling Ambiguity)", value=False)
                    i2_clear = gr.Button("Reset Points")
                    points_state = gr.State([])
                    labels_state = gr.State([])
                with gr.Column():
                    i2_output = gr.Image(type="pil", label="Interactive Result")
            
            # .select() automatically passes evt as first parameter
            # UI-only: hidden from API
            i2_input.select(process_image_tracker_wrapper, inputs=[i2_input, points_state, labels_state, i2_multimask], outputs=[i2_output, points_state, labels_state], api_name=False)
            i2_clear.click(lambda: (None, [], []), outputs=[i2_output, points_state, labels_state], api_name=False)

        # TAB 2A : IMAGE + TRACKER API
        with gr.Tab("🔌 Image - Tracker API"):
            gr.Markdown("### API-friendly endpoint for point-based segmentation\nUse this endpoint for programmatic access. Provide points and labels directly.")
            with gr.Row():
                with gr.Column():
                    i2a_input = gr.Image(type="pil", label="Input Image")
                    i2a_points = gr.Dataframe(
                        headers=["x", "y"],
                        label="Points (x, y coordinates)",
                        type="array",
                        row_count=10,
                        column_count=2
                    )
                    i2a_labels = gr.Dataframe(
                        headers=["label"],
                        label="Labels (1=foreground, 0=background)",
                        type="array",
                        row_count=10,
                        column_count=1
                    )
                    i2a_multimask = gr.Checkbox(label="Return Multiple Masks (Handling Ambiguity)", value=False)
                    i2a_btn = gr.Button("Process", variant="primary")
                with gr.Column():
                    i2a_output = gr.Image(type="pil", label="Result")
                    i2a_info = gr.Textbox(label="Status", lines=2)
            
            def process_api_tracker(image, points_df, labels_df, multimask):
                if image is None:
                    return None, "Please upload an image."
                if points_df is None or len(points_df) == 0:
                    return None, "Please provide at least one point."
                
                try:
                    points = [[int(row[0]), int(row[1])] for row in points_df if len(row) >= 2]
                    labels = [int(row[0]) for row in labels_df if len(row) >= 1] if labels_df else [1] * len(points)
                    
                    if len(points) != len(labels):
                        labels = [1] * len(points)
                    
                    result_img, result_points, result_labels = process_image_tracker_api(image, points, labels, multimask)
                    return result_img, f"Processed {len(points)} points successfully!"
                except Exception as e:
                    return None, f"Error: {str(e)}"
            
            i2a_btn.click(process_api_tracker, [i2a_input, i2a_points, i2a_labels, i2a_multimask], [i2a_output, i2a_info])

        # TAB 3 : VIDEO + TEXT
        with gr.Tab("🎥 Video - Text Prompt"):
            gr.Markdown("### Track objects in video by description\nUpload a video and describe what to track. The model will detect and segment all matching objects throughout the video.")
            with gr.Row():
                with gr.Column():
                    v3_input = gr.Video(label="Input Video", format="mp4")
                    v3_text = gr.Textbox(label="Text Prompt", placeholder="e.g.: person, car")
                    v3_max_frames = gr.Slider(10, 1000, value=50, step=10, label="Max Frames to Process")
                    v3_duration = gr.Radio([60, 120], value=60, label="Max Processing Time (seconds)", info="Choose 60s for short clips, 120s for complex tasks")
                    v3_btn = gr.Button("Start Video Segmentation", variant="primary")
                with gr.Column():
                    v3_output = gr.Video(label="Result Video")
                    v3_status = gr.Textbox(label="Status")
            v3_btn.click(process_video_text, [v3_input, v3_text, v3_max_frames, v3_duration], [v3_output, v3_status])

        # TAB 4 : VIDEO + TRACKER
        with gr.Tab("🎯 Video - Visual Tracker"):
            gr.Markdown("### Track a specific object in video (Multi-point Support)\n1. Upload a video.\n2. Click on the object in the 'First Frame'. **You can click multiple times** to refine the selection.\n3. Click 'Start Object Tracking' when ready.")
            with gr.Row():
                with gr.Column():
                    v4_input = gr.Video(label="Input Video", format="mp4")
                    v4_frame0 = gr.Image(label="First Frame (Click to add points)", interactive=True)
                    v4_max_frames = gr.Slider(10, 1000, value=50, step=10, label="Max Frames to Process")
                    v4_duration = gr.Radio([60, 120], value=60, label="Max Processing Time (seconds)", info="Choose 60s for short clips, 120s for complex tasks")
                    with gr.Row():
                        v4_btn = gr.Button("Start Object Tracking", variant="primary")
                        v4_clear = gr.Button("Reset Tracking")
                    v4_points_state = gr.State([])
                    v4_labels_state = gr.State([])
                with gr.Column():
                    v4_output = gr.Video(label="Result Video")
                    v4_status = gr.Textbox(label="Status")
            
            def on_video_upload(video_path):
                frame = get_first_frame(video_path)
                return frame, [], []

            # UI-only: hidden from API
            v4_input.change(on_video_upload, inputs=v4_input, outputs=[v4_frame0, v4_points_state, v4_labels_state], api_name=False)
            
            # .select() automatically passes evt as first parameter
            # UI-only: hidden from API
            v4_frame0.select(
                add_point_video_preview,
                inputs=[v4_input, v4_points_state, v4_labels_state],
                outputs=[v4_frame0, v4_points_state, v4_labels_state],
                api_name=False
            )
            
            v4_btn.click(process_video_tracker_gpu, [v4_input, v4_points_state, v4_labels_state, v4_max_frames, v4_duration], [v4_output, v4_status])
            
            def reset_tracking_view(video_path):
                img = get_first_frame(video_path)
                return None, "", [], [], img
                
            # UI-only: hidden from API
            v4_clear.click(reset_tracking_view, inputs=[v4_input], outputs=[v4_output, v4_status, v4_points_state, v4_labels_state, v4_frame0], api_name=False)

if __name__ == "__main__":
    demo.launch(share=False, debug=True, theme=gr.themes.Soft())
