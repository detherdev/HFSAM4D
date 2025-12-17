# Python API Documentation for daveyRI/SAM4

## Overview
This document describes all available API endpoints in your SAM4 Hugging Face Space. The application provides 8 API endpoints for image and video segmentation using SAM3 models.

## Installation

1. Install the Python client if you don't already have it installed:

```bash
pip install gradio_client
```

2. Find the API endpoint below corresponding to your desired function in the app. Copy the code snippet, replacing the placeholder values with your own input data. If this is a private Space, you may need to pass your Hugging Face token as well. [Read more](https://www.gradio.app/guides/getting-started-with-the-python-client#connecting-to-a-hugging-face-space).

---

## API Endpoints: 12+ (Updated with Full Feature Parity)

### API Name: `/process_image_text`

**Description:** Segment objects in an image using a text description. The model will find all instances matching the text prompt.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    image=handle_file('https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png'),
    text_prompt="cat",
    threshold=0.5,
    mask_threshold=0.5,
    api_name="/process_image_text"
)
print(result)
```

**Accepts 4 parameters:**

- **image:**
  - Type: `dict(path: str | None, url: str | None, size: int | None, orig_name: str | None, mime_type: str | None, is_stream: bool, meta: dict(str, Any))`
  - Required: Yes
  - Description: The input image. For input, either `path` or `url` must be provided.

- **text_prompt:**
  - Type: `str`
  - Required: Yes
  - Description: Text description of objects to segment (e.g., "cat", "wheel", "person")

- **threshold:**
  - Type: `float`
  - Default: `0.5`
  - Range: `0.0` to `1.0`
  - Description: Confidence threshold for object detection

- **mask_threshold:**
  - Type: `float`
  - Default: `0.5`
  - Range: `0.0` to `1.0`
  - Description: Threshold for mask binarization

**Returns tuple of 2 elements:**

- **[0]:** 
  - Type: `dict(path: str | None, url: str | None, size: int | None, orig_name: str | None, mime_type: str | None, is_stream: bool, meta: dict(str, Any))`
  - Description: The segmented image with masks overlaid

- **[1]:**
  - Type: `str`
  - Description: Details about detected objects (count and scores)

---

### API Name: `/process_image_tracker_wrapper`

**Description:** Segment objects in an image by clicking on them. Supports multiple clicks to refine the selection. This is a wrapper that handles click events.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    image=handle_file('https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png'),
    evt={"index": [100, 200]},  # Click coordinates
    points_state=[],
    labels_state=[],
    multimask=False,
    api_name="/process_image_tracker_wrapper"
)
print(result)
```

**Accepts 5 parameters:**

- **image:**
  - Type: `dict(path: str | None, url: str | None, size: int | None, orig_name: str | None, mime_type: str | None, is_stream: bool, meta: dict(str, Any))`
  - Required: Yes
  - Description: The input image with clickable interface

- **evt:**
  - Type: `gr.SelectData` (dict with `index` key containing [x, y] coordinates)
  - Required: Yes
  - Description: Click event data containing coordinates

- **points_state:**
  - Type: `list[list[int, int]]`
  - Default: `[]`
  - Description: List of accumulated click points [[x1, y1], [x2, y2], ...]

- **labels_state:**
  - Type: `list[int]`
  - Default: `[]`
  - Description: List of labels for each point (1 = foreground point)

- **multimask:**
  - Type: `bool`
  - Default: `False`
  - Description: Whether to return multiple masks when handling ambiguous cases

**Returns tuple of 3 elements:**

- **[0]:**
  - Type: `dict(path: str | None, url: str | None, size: int | None, orig_name: str | None, mime_type: str | None, is_stream: bool, meta: dict(str, Any))`
  - Description: The segmented image with masks and click points overlaid

- **[1]:**
  - Type: `list[list[int, int]]`
  - Description: Updated list of click points

- **[2]:**
  - Type: `list[int]`
  - Description: Updated list of labels

---

### API Name: `/process_image_tracker_api`

**Description:** API-safe endpoint for image segmentation using point prompts. Accepts points and labels directly as parameters (not through Gradio SelectData events), making it ideal for programmatic access.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    image=handle_file('https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png'),
    points=[[100, 200], [150, 250], [200, 300]],  # List of [x, y] coordinates
    labels=[1, 1, 1],  # List of labels (1=foreground, 0=background)
    multimask=False,
    api_name="/process_image_tracker_api"
)
print(result)
```

**Accepts 4 parameters:**

- **image:**
  - Type: `dict(path: str | None, url: str | None, size: int | None, orig_name: str | None, mime_type: str | None, is_stream: bool, meta: dict(str, Any))`
  - Required: Yes
  - Description: The input image

- **points:**
  - Type: `list[list[int, int]]`
  - Required: Yes
  - Description: List of point coordinates in format `[[x1, y1], [x2, y2], ...]`
  - Example: `[[100, 200], [150, 250]]`

- **labels:**
  - Type: `list[int]`
  - Required: Yes
  - Description: List of labels for each point (1 = foreground point, 0 = background point)
  - Example: `[1, 1]` for two foreground points
  - Must match the length of `points`

- **multimask:**
  - Type: `bool`
  - Default: `False`
  - Description: Whether to return multiple masks when handling ambiguous cases. If `True`, returns the best mask based on IoU scores.

**Returns tuple of 3 elements:**

- **[0]:**
  - Type: `dict(path: str | None, url: str | None, size: int | None, orig_name: str | None, mime_type: str | None, is_stream: bool, meta: dict(str, Any))`
  - Description: The segmented image with masks and click points overlaid

- **[1]:**
  - Type: `list[list[int, int]]`
  - Description: The input points (returned as-is)

- **[2]:**
  - Type: `list[int]`
  - Description: The input labels (returned as-is)

**Usage Notes:**
- This endpoint is designed for API clients that want to pass points directly without using Gradio's interactive SelectData events
- Points should be provided as a list of [x, y] coordinate pairs
- Labels must match the number of points provided
- If `multimask=True` and multiple masks are generated, the function automatically selects the best mask based on IoU scores

**Example with multiple points:**

```python
result = client.predict(
    image=handle_file('image.png'),
    points=[[100, 100], [150, 150], [200, 200]],  # Three points
    labels=[1, 1, 0],  # First two are foreground, third is background
    multimask=False,
    api_name="/process_image_tracker_api"
)
```

---

### API Name: `/process_video_text`

**Description:** Track and segment objects in a video using a text description. Processes frames sequentially and outputs a video with segmentation masks.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    video_path=handle_file('https://github.com/gradio-app/gradio/raw/main/gradio/media_assets/videos/world.mp4'),
    text_prompt="person",
    max_frames=50,
    timeout_seconds=60,
    api_name="/process_video_text"
)
print(result)
```

**Accepts 4 parameters:**

- **video_path:**
  - Type: `filepath`
  - Required: Yes
  - Description: Path to input video file (MP4 format recommended)

- **text_prompt:**
  - Type: `str`
  - Required: Yes
  - Description: Text description of objects to track (e.g., "person", "car")

- **max_frames:**
  - Type: `float`
  - Default: `50`
  - Range: `10` to `1000`
  - Step: `10`
  - Description: Maximum number of frames to process

- **timeout_seconds:**
  - Type: `Literal[60, 120]`
  - Default: `60`
  - Description: Maximum processing time in seconds (60s for short clips, 120s for complex tasks)

**Returns tuple of 2 elements:**

- **[0]:**
  - Type: `filepath`
  - Description: Path to output video with segmentation masks applied

- **[1]:**
  - Type: `str`
  - Description: Processing status message

---

### API Name: `/on_video_upload`

**Description:** Handles video upload event. Extracts the first frame and resets tracking state. Called automatically when a video is uploaded.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    video_path=handle_file('https://github.com/gradio-app/gradio/raw/main/gradio/media_assets/videos/world.mp4'),
    api_name="/on_video_upload"
)
print(result)
```

**Accepts 1 parameter:**

- **video_path:**
  - Type: `filepath`
  - Required: Yes
  - Description: Path to uploaded video file

**Returns tuple of 3 elements:**

- **[0]:**
  - Type: `numpy.ndarray` or `None`
  - Description: First frame of the video as RGB array

- **[1]:**
  - Type: `list[list[int, int]]`
  - Description: Empty list for tracking points (reset state)

- **[2]:**
  - Type: `list[int]`
  - Description: Empty list for tracking labels (reset state)

---

### API Name: `/add_point_video_preview`

**Description:** Adds a click point to the video preview frame and updates the visual display with a red dot. This is a CPU-only function for visual feedback before GPU processing.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    video_path=handle_file('https://github.com/gradio-app/gradio/raw/main/gradio/media_assets/videos/world.mp4'),
    evt={"index": [100, 200]},  # Click coordinates
    points_state=[],
    labels_state=[],
    api_name="/add_point_video_preview"
)
print(result)
```

**Accepts 4 parameters:**

- **video_path:**
  - Type: `filepath`
  - Required: Yes
  - Description: Path to input video file

- **evt:**
  - Type: `gr.SelectData` (dict with `index` key containing [x, y] coordinates)
  - Required: Yes
  - Description: Click event data containing coordinates

- **points_state:**
  - Type: `list[list[int, int]]`
  - Default: `[]`
  - Description: List of accumulated click points

- **labels_state:**
  - Type: `list[int]`
  - Default: `[]`
  - Description: List of labels for each point

**Returns tuple of 3 elements:**

- **[0]:**
  - Type: `dict(path: str | None, url: str | None, size: int | None, orig_name: str | None, mime_type: str | None, is_stream: bool, meta: dict(str, Any))`
  - Description: Preview image with all click points drawn as red dots

- **[1]:**
  - Type: `list[list[int, int]]`
  - Description: Updated list of click points

- **[2]:**
  - Type: `list[int]`
  - Description: Updated list of labels

---

### API Name: `/process_video_tracker_gpu`

**Description:** Track a specific object in a video using multiple click points. Processes all accumulated points and generates a video with tracking masks applied throughout all frames.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    video_path=handle_file('https://github.com/gradio-app/gradio/raw/main/gradio/media_assets/videos/world.mp4'),
    points_state=[[100, 200], [150, 250]],  # Multiple click points
    labels_state=[1, 1],  # All foreground points
    max_frames=50,
    timeout_seconds=60,
    api_name="/process_video_tracker_gpu"
)
print(result)
```

**Accepts 5 parameters:**

- **video_path:**
  - Type: `filepath`
  - Required: Yes
  - Description: Path to input video file

- **points_state:**
  - Type: `list[list[int, int]]`
  - Required: Yes
  - Description: List of click points on the first frame [[x1, y1], [x2, y2], ...]

- **labels_state:**
  - Type: `list[int]`
  - Required: Yes
  - Description: List of labels (1 = foreground point, 0 = background point)

- **max_frames:**
  - Type: `float`
  - Default: `50`
  - Range: `10` to `1000`
  - Step: `10`
  - Description: Maximum number of frames to process

- **timeout_seconds:**
  - Type: `Literal[60, 120]`
  - Default: `60`
  - Description: Maximum processing time in seconds

**Returns tuple of 2 elements:**

- **[0]:**
  - Type: `filepath`
  - Description: Path to output video with tracking masks applied

- **[1]:**
  - Type: `str`
  - Description: Processing status message

---

### API Name: `/reset_tracking_view`

**Description:** Resets the video tracking view by clearing all points, resetting the output video, and reloading the first frame without any annotations.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    video_path=handle_file('https://github.com/gradio-app/gradio/raw/main/gradio/media_assets/videos/world.mp4'),
    api_name="/reset_tracking_view"
)
print(result)
```

**Accepts 1 parameter:**

- **video_path:**
  - Type: `filepath`
  - Required: Yes
  - Description: Path to input video file

**Returns tuple of 5 elements:**

- **[0]:**
  - Type: `filepath` or `None`
  - Description: Cleared output video (None)

- **[1]:**
  - Type: `str`
  - Description: Empty status message ("")

- **[2]:**
  - Type: `list[list[int, int]]`
  - Description: Empty list for tracking points (reset)

- **[3]:**
  - Type: `list[int]`
  - Description: Empty list for tracking labels (reset)

- **[4]:**
  - Type: `numpy.ndarray` or `dict`
  - Description: First frame of video without any annotations

---

### API Name: `/process_image_box`

**Description:** Segment objects in an image using a bounding box. Draw a box around the object you want to segment.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    image=handle_file('https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png'),
    box=[100, 100, 300, 300],  # [x1, y1, x2, y2]
    multimask=False,
    api_name="/process_image_box"
)
print(result)
```

**Accepts 3 parameters:**

- **image:**
  - Type: `dict` or `PIL.Image`
  - Required: Yes
  - Description: The input image

- **box:**
  - Type: `list[int, int, int, int]` - `[x1, y1, x2, y2]`
  - Required: Yes
  - Description: Bounding box coordinates

- **multimask:**
  - Type: `bool`
  - Default: `False`
  - Description: Whether to return multiple masks

**Returns tuple of 2 elements:**

- **[0]:** Segmented image with mask overlay
- **[1]:** The generated mask

---

### API Name: `/process_image_box_points`

**Description:** Segment objects using both bounding box and point prompts for enhanced accuracy.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    image=handle_file('https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png'),
    box=[100, 100, 300, 300],
    points_state=[[150, 150], [200, 200]],
    labels_state=[1, 1],
    multimask=False,
    api_name="/process_image_box_points"
)
print(result)
```

**Accepts 5 parameters:**

- **image:** Input image
- **box:** Bounding box `[x1, y1, x2, y2]`
- **points_state:** List of click points
- **labels_state:** List of point labels
- **multimask:** Whether to return multiple masks

**Returns tuple of 3 elements:**

- **[0]:** Segmented image
- **[1]:** Updated points state
- **[2]:** Updated labels state

---

### API Name: `/apply_mask_editing`

**Description:** Apply brush/eraser edits to refine segmentation masks interactively.

```python
from gradio_client import Client, handle_file

client = Client("daveyRI/SAM4")
result = client.predict(
    edited_image=handle_file('path/to/edited_image.png'),
    original_image=handle_file('path/to/original.png'),
    current_mask=mask_data,
    brush_size=10,
    eraser_size=10,
    mode="brush",
    api_name="/apply_mask_editing"
)
print(result)
```

**Accepts 6 parameters:**

- **edited_image:** Image with edits from ImageEditor
- **original_image:** Original input image
- **current_mask:** Current mask state
- **brush_size:** Size of brush tool (1-50)
- **eraser_size:** Size of eraser tool (1-50)
- **mode:** "brush" or "eraser"

**Returns tuple of 2 elements:**

- **[0]:** Edited result image
- **[1]:** Status message

---

### API Name: `/clone_mask`

**Description:** Clone a segmented mask to a new location in the image.

```python
from gradio_client import Client

client = Client("daveyRI/SAM4")
result = client.predict(
    image=image_data,
    source_mask=mask_data,
    target_x=400,
    target_y=300,
    api_name="/clone_mask"
)
print(result)
```

**Accepts 4 parameters:**

- **image:** Input image
- **source_mask:** Mask to clone
- **target_x:** X coordinate for clone location
- **target_y:** Y coordinate for clone location

**Returns:**

- Cloned image with mask duplicated at target location

---

## Key Differences from SAM3

Your SAM4 implementation includes several enhancements:

1. **Multi-point Support**: Both image and video trackers support multiple click points for better segmentation accuracy
2. **ZeroGPU Integration**: Uses `@spaces.GPU` decorators for efficient GPU resource management
3. **Dynamic Duration**: Supports configurable timeout durations (60s/120s) for video processing
4. **Enhanced State Management**: Better handling of accumulated points and labels across interactions

## Usage Tips

1. **For Image Segmentation:**
   - Use `/process_image_text` for quick object detection by description
   - Use `/process_image_tracker_wrapper` for precise segmentation by clicking
   - Use `/process_image_box` for bounding box-based segmentation
   - Combine box and points with `/process_image_box_points` for best accuracy

2. **For Video Segmentation:**
   - Use `/process_video_text` for tracking objects described by text
   - Use `/process_video_tracker_gpu` with multiple points for precise object tracking

3. **Multi-point Tracking:**
   - Click multiple times on the object to refine the selection
   - All points are accumulated in `points_state` before processing
   - Use `/reset_tracking_view` to start over

4. **Mask Editing:**
   - Use `/apply_mask_editing` to refine masks with brush/eraser tools
   - Adjust brush and eraser sizes for different levels of detail
   - Switch between brush and eraser modes as needed

5. **Clone Feature:**
   - Use `/clone_mask` to duplicate segmented objects
   - Specify target coordinates for the cloned mask
   - Useful for creating multiple instances of the same object

6. **Zoom Controls:**
   - All image components support zoom for detailed work
   - Use zoom to precisely place points and boxes
   - Essential for mask editing and refinement

7. **Performance:**
   - Adjust `max_frames` based on video length and processing time constraints
   - Use 60s timeout for short clips, 120s for complex/long videos
   - The GPU functions automatically manage memory cleanup

