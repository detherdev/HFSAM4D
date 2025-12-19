# Bug Fix: Variable Name Collision in `image_segment_api`

## 🐛 The Bug

**Error Message:**
```
ERROR:server:Image segmentation failed: too many values to unpack (expected 2)
```

## 🔍 Root Cause

**Variable name collision** in `sam3_api.py` function `image_segment_api()`.

### The Problem

The function had a parameter named `boxes`:

```python
def image_segment_api(
    image,
    text=None,
    points=None,
    point_labels=None,
    boxes=None,          # ← INPUT PARAMETER
    box_labels=None,
    ...
):
```

Later in the function, it tried to reuse the same variable name `boxes` to store the **output** from post-processing:

```python
# Line 148 (BUGGY)
result = processor.post_process_instance_segmentation(...)
boxes = result.get("boxes")  # ← OVERWRITES INPUT PARAMETER!
```

### Why This Caused "too many values to unpack"

Python was confused because:
1. `boxes` started as the input parameter (could be `None`, a list, etc.)
2. Then `boxes` was reassigned to a tensor from the model output
3. Later code expected `boxes` to still be the original input format
4. When Python tried to unpack or iterate over `boxes`, it got the wrong type/shape

This is a **classic variable shadowing bug**.

## ✅ The Fix

Renamed the **output** variables to avoid collision with **input** parameters:

```python
# BEFORE (BUGGY)
result = processor.post_process_instance_segmentation(...)
masks = result["masks"]
boxes = result.get("boxes")      # ← Collision!
scores = result.get("scores")

# AFTER (FIXED)
post_result = processor.post_process_instance_segmentation(...)
masks = post_result["masks"]
output_boxes = post_result.get("boxes")    # ← New name!
output_scores = post_result.get("scores")  # ← New name!
```

And updated all references:

```python
# BEFORE
response = {
    "masks": masks,
    "boxes": boxes,      # ← Which boxes? Input or output?
    "scores": scores,
}

# AFTER
response = {
    "masks": masks,
    "boxes": output_boxes,    # ← Clear distinction!
    "scores": output_scores,
}
```

## 🎯 Impact

- **Click-to-segment** (point prompts) ✅ Fixed
- **Box prompts** ✅ Fixed
- **Text prompts** ✅ Fixed
- **All segmentation modes** ✅ Fixed

## 📊 Debug Strategy Used

Added logging to trace the exact unpacking location:

```python
logger.info(f"get_model returned: type={type(result)}, len={len(result)}")
logger.info(f"post_process_instance_segmentation returned: type={type(post_result)}")
```

This helped identify that the error was **not** in `get_model()` (which returned 2 values correctly), but in the variable reassignment later.

## 🚀 Deployment

- **Commit:** `3935c04`
- **Message:** "fix: resolve variable name collision in image_segment_api (boxes parameter vs result key)"
- **Status:** Pushed to `daveyRI/SAMX`
- **Rebuild time:** ~2-3 minutes

## 📝 Lesson Learned

**Never reuse parameter names for output variables.**

Good practice:
- Input parameters: `boxes`, `points`, `text`
- Output variables: `output_boxes`, `pred_boxes`, `result_boxes`
- Intermediate results: `post_result`, `processed_data`, etc.

This makes the code self-documenting and prevents shadowing bugs.

---

**Status:** ✅ Fixed and deployed
**Date:** 2025-12-18

