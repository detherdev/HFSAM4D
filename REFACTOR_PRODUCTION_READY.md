# Production-Ready Refactor: Naming Conventions & Safety

## 🎯 Objective

Transform `sam3_api.py` from working code to **production-grade** code that:
- ✅ Prevents variable shadowing bugs
- ✅ Is self-documenting
- ✅ Fails fast with clear error messages
- ✅ Is ready for video tracking expansion

---

## 🏗️ Naming Convention System

### The Three Namespaces

```python
# NAMING CONVENTIONS (to prevent variable shadowing bugs):
#   input_*  → User-provided prompts (input_boxes, input_points, input_text)
#   pred_*   → Model predictions (pred_masks, pred_boxes, pred_scores)
#   track_*  → Temporal tracking state (for video, future use)
```

### Why This Matters

**Before (BUGGY):**
```python
def segment(boxes=None):
    ...
    boxes = postprocess(outputs)  # ← Shadows parameter!
    return boxes
```

**After (SAFE):**
```python
def segment(boxes=None):
    input_boxes = boxes  # ← Preserve input
    ...
    pred_boxes = postprocess(outputs)  # ← Clear distinction
    return pred_boxes
```

---

## 🔒 Safety Assertions Added

### 1. Post-Processing Format Validation

```python
# Before: Silent failure or cryptic error
post_result = processor.post_process_instance_segmentation(...)
masks = post_result["masks"]  # ← Could crash with no context

# After: Fail fast with clear message
post_result = processor.post_process_instance_segmentation(...)
assert isinstance(post_result, dict), f"Expected dict, got {type(post_result)}"
assert "masks" in post_result, f"Missing 'masks'. Keys: {list(post_result.keys())}"
pred_masks = post_result["masks"]
```

### 2. Tracker Output Validation

```python
# Before: Attribute error with no context
masks = outputs.pred_masks  # ← Could fail silently

# After: Explicit check
assert hasattr(outputs, 'pred_masks'), f"Expected 'pred_masks', got: {dir(outputs)}"
pred_masks = outputs.pred_masks
```

---

## 📊 Complete Variable Mapping

### Input Parameters (User Prompts)

| Old Name | New Name | Type | Purpose |
|----------|----------|------|---------|
| `boxes` | `input_boxes` | `List[List[int]]` | User-drawn bounding boxes |
| `points` | `input_points` | `List[List[int]]` | User-clicked points |
| `text` | `text` | `str` | Text prompt (kept as-is) |

### Model Outputs (Predictions)

| Old Name | New Name | Type | Purpose |
|----------|----------|------|---------|
| `masks` | `pred_masks` | `Tensor[N, H, W]` | Predicted segmentation masks |
| `boxes` (output) | `pred_boxes` | `Tensor[N, 4]` | Predicted bounding boxes |
| `scores` | `pred_scores` | `Tensor[N]` | Confidence scores |

### Intermediate Variables

| Old Name | New Name | Type | Purpose |
|----------|----------|------|---------|
| `result` | `post_result` | `dict` | Post-processing output |
| `input_boxes` (local) | `normalized_boxes` | `List` | Normalized box format |
| `input_points` (local) | `normalized_points` | `List` | Normalized point format |

---

## 🧪 Testing Impact

### What This Fixes

1. ✅ **Variable Shadowing Bug** - The root cause of "too many values to unpack"
2. ✅ **Future Video Tracking** - Reserved `track_*` namespace for temporal state
3. ✅ **Debugging** - Clear error messages when format changes
4. ✅ **Code Review** - Self-documenting variable names

### Backward Compatibility

✅ **100% compatible** - Only internal variable names changed, API unchanged:

```python
# API signature unchanged
result = image_segment_api(
    image=img,
    text="cat",
    boxes=[[10, 20, 100, 200]],
    points=[[50, 50]],
)

# Response format unchanged
{
    "masks": Tensor[N, H, W],
    "boxes": Tensor[N, 4] | None,
    "scores": Tensor[N] | None,
}
```

---

## 🚀 Future-Proofing for Video

### Reserved Namespace: `track_*`

When we add video tracking, we'll use:

```python
# Video tracking state (future)
track_boxes = []      # Propagated boxes across frames
track_ids = []        # Object IDs for temporal consistency
track_scores = []     # Tracking confidence

# Clear distinction from:
input_boxes           # User prompts (this frame)
pred_boxes            # Model predictions (this frame)
```

This prevents the same shadowing bug from happening when we add:
- Temporal propagation
- Multi-object tracking
- Auto-refinement

---

## 📝 Code Quality Improvements

### 1. Self-Documenting

```python
# Before: What is "boxes"?
boxes = result.get("boxes")

# After: Clear intent
pred_boxes = post_result.get("boxes")  # Model prediction
input_boxes = boxes                     # User prompt
```

### 2. Fail Fast

```python
# Before: Crashes deep in NumPy with cryptic error
masks = result["masks"]

# After: Clear error at the source
assert "masks" in post_result, f"Missing 'masks'. Keys: {list(post_result.keys())}"
pred_masks = post_result["masks"]
```

### 3. Grep-Friendly

```bash
# Find all user inputs
grep "input_" sam3_api.py

# Find all model predictions
grep "pred_" sam3_api.py

# Find all tracking state (future)
grep "track_" sam3_api.py
```

---

## 🎓 Lessons Applied

### From the Bug Hunt

1. **Never reuse parameter names** for output variables
2. **Always use dict.get()** instead of positional unpacking
3. **Add assertions** at format boundaries
4. **Use prefixes** to create logical namespaces

### Python Best Practices

```python
# ❌ BAD: Positional unpacking
masks, boxes = postprocess(...)

# ✅ GOOD: Explicit extraction
post = postprocess(...)
pred_masks = post["masks"]
pred_boxes = post.get("boxes", None)

# ✅ BETTER: With validation
post = postprocess(...)
assert isinstance(post, dict)
assert "masks" in post
pred_masks = post["masks"]
pred_boxes = post.get("boxes", None)
```

---

## 📊 Deployment

- **Commit:** `58b6df9`
- **Message:** "refactor: apply production naming conventions (input_*/pred_*) + safety assertions"
- **Status:** ✅ Pushed to `daveyRI/SAMX`
- **Rebuild:** ~2-3 minutes
- **Breaking Changes:** None (internal only)

---

## ✅ Checklist

- [x] All input parameters renamed to `input_*`
- [x] All model outputs renamed to `pred_*`
- [x] Safety assertions added
- [x] Naming convention documented in code
- [x] `track_*` namespace reserved for future
- [x] Backward compatibility maintained
- [x] No breaking API changes
- [x] Ready for video tracking expansion

---

## 🎯 Result

**Before:** Working but fragile
**After:** Production-grade and maintainable

This refactor eliminates an entire class of bugs and makes the codebase ready for:
- Video tracking
- Multi-object temporal consistency
- Team collaboration
- Long-term maintenance

---

**Status:** ✅ Production-ready
**Date:** 2025-12-18

