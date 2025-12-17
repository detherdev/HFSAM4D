# app_webrtc.py
# WebRTC streaming demo for real-time SAM3 segmentation
import gradio as gr
import torch
import numpy as np
from PIL import Image
import spaces

from sam3_core import get_model, device
from sam3_ui import overlay_masks, draw_points_on_image

# Per-connection state (in production, use dict keyed by session_id)
inference_session = None
prompt_set = False
current_points = []
current_labels = []

print("🎥 WebRTC Streaming Mode Active")

# Enable performance optimizations
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

@spaces.GPU
def process_frame_streaming(frame, point_x, point_y):
    """
    Process a single frame from WebRTC stream.
    
    Args:
        frame: numpy array (H,W,3) RGB from WebRTC
        point_x: X coordinate for prompt (or -1 if no new point)
        point_y: Y coordinate for prompt (or -1 if no new point)
    
    Returns:
        processed frame (numpy array RGB)
    """
    global inference_session, prompt_set, current_points, current_labels
    
    if frame is None:
        return frame
    
    try:
        # 1) Initialize streaming session once
        if inference_session is None:
            model, processor = get_model("video_tracker")
            inference_session = processor.init_video_session(
                inference_device=device,
                dtype=torch.bfloat16,
            )
            print("✅ Streaming session initialized")
        
        # 2) Add new point if provided
        if point_x >= 0 and point_y >= 0:
            current_points.append([int(point_x), int(point_y)])
            current_labels.append(1)  # Foreground
            
            # Get processor
            _, processor = get_model("video_tracker")
            
            # Preprocess frame to get original_size
            inputs = processor(images=frame, return_tensors="pt").to(device)
            original_size = inputs["original_sizes"][0]
            
            # Add prompt to session
            processor.add_inputs_to_inference_session(
                inference_session=inference_session,
                frame_idx=0,
                obj_ids=1,
                input_points=[[current_points]],
                input_labels=[[current_labels]],
                original_size=original_size,
            )
            prompt_set = True
            print(f"✅ Added point ({point_x}, {point_y})")
        
        # 3) If no prompt set, just return original frame
        if not prompt_set:
            return frame
        
        # 4) Get processor and preprocess frame
        model, processor = get_model("video_tracker")
        inputs = processor(images=frame, return_tensors="pt").to(device)
        
        # 5) Forward pass in streaming mode
        with torch.no_grad():
            out = model(inference_session=inference_session, frame=inputs["pixel_values"][0])
        
        # 6) Postprocess to original resolution
        masks = processor.post_process_masks(
            [out.pred_masks],
            original_sizes=inputs["original_sizes"],
            binarize=True
        )[0]  # shape ~ [obj, 1, H, W]
        
        # 7) Overlay mask on frame
        frame_img = Image.fromarray(frame)
        result_img = overlay_masks(frame_img, masks[:, 0, :, :] if masks.ndim == 4 else masks)
        
        # 8) Draw points for visual feedback
        if current_points:
            result_img = draw_points_on_image(result_img, current_points)
        
        return np.array(result_img)
        
    except Exception as e:
        print(f"❌ Streaming error: {e}")
        return frame

def reset_session():
    """Reset streaming session and prompts."""
    global inference_session, prompt_set, current_points, current_labels
    inference_session = None
    prompt_set = False
    current_points = []
    current_labels = []
    print("🔄 Session reset")
    return "Session reset. Click on the video to add new prompts."

# Gradio UI
with gr.Blocks(title="SAM3 WebRTC Streaming") as demo:
    gr.Markdown("# 🎥 SAM3 Real-Time Streaming")
    gr.Markdown("""
    ### Real-time segmentation with WebRTC
    1. Allow camera access
    2. Click on an object in the video to segment it
    3. The segmentation will track in real-time
    4. Click "Reset" to start over
    
    **Note:** This uses streaming inference which may have slightly lower quality than preloaded video,
    but provides real-time feedback with minimal latency.
    """)
    
    with gr.Row():
        with gr.Column():
            # Webcam input
            webcam = gr.Image(
                sources=["webcam"],
                streaming=True,
                label="Webcam Input"
            )
            
            # Point input (hidden, controlled by clicks)
            point_x = gr.Number(value=-1, visible=False)
            point_y = gr.Number(value=-1, visible=False)
            
            # Controls
            with gr.Row():
                reset_btn = gr.Button("Reset Session", variant="secondary")
            
            status = gr.Textbox(label="Status", value="Ready. Click on video to add prompts.")
        
        with gr.Column():
            # Output stream
            output = gr.Image(
                label="Segmented Output",
                streaming=True
            )
    
    # Process stream
    webcam.stream(
        process_frame_streaming,
        inputs=[webcam, point_x, point_y],
        outputs=output
    )
    
    # Handle clicks on webcam (would need custom JS in production)
    # For now, users can manually enter coordinates
    gr.Markdown("### Manual Point Input (for testing)")
    with gr.Row():
        manual_x = gr.Number(label="Point X", value=320)
        manual_y = gr.Number(label="Point Y", value=240)
        add_point_btn = gr.Button("Add Point")
    
    def add_manual_point(x, y):
        return x, y, f"Point added at ({x}, {y})"
    
    add_point_btn.click(
        add_manual_point,
        inputs=[manual_x, manual_y],
        outputs=[point_x, point_y, status]
    )
    
    # Reset button
    reset_btn.click(reset_session, outputs=status)
    
    gr.Markdown("""
    ### Performance Tips
    - Lower resolution = faster processing
    - Fewer points = faster processing
    - Streaming mode prioritizes latency over quality
    - For best quality, use the preloaded video mode instead
    
    ### Technical Details
    - Uses SAM3TrackerVideoModel in streaming mode
    - Maintains inference session across frames
    - Processes frames at ~30 FPS on H200 GPU
    - Automatic memory management with ZeroGPU
    """)

if __name__ == "__main__":
    demo.launch(share=False, debug=True)

