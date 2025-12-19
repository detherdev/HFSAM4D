# sam3_stream.py
# WebRTC streaming endpoints for real-time video segmentation
# Enables low-latency mask streaming for live video feeds

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import asyncio
import logging
import uuid
import time

from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack, RTCConfiguration, RTCIceServer
from aiortc.contrib.media import MediaRelay
import av
import numpy as np
import cv2
from PIL import Image
import torch

from sam3_api import image_segment_api

# =============================================================================
# Logging
# =============================================================================

logger = logging.getLogger(__name__)

# =============================================================================
# Router
# =============================================================================

router = APIRouter(prefix="/v1/stream", tags=["Streaming"])

# =============================================================================
# WebRTC State Management
# =============================================================================

# Store active peer connections
peer_connections: Dict[str, RTCPeerConnection] = {}
media_relay = MediaRelay()

# =============================================================================
# Pydantic Models
# =============================================================================

class WebRTCOfferRequest(BaseModel):
    """WebRTC offer from client."""
    sdp: str
    type: str
    text_prompt: Optional[str] = None
    threshold: float = 0.5
    mask_threshold: float = 0.5

class WebRTCAnswerResponse(BaseModel):
    """WebRTC answer from server."""
    sdp: str
    type: str
    session_id: str

class StreamStatsResponse(BaseModel):
    """Streaming statistics."""
    active_sessions: int
    total_frames_processed: int
    avg_latency_ms: float

# =============================================================================
# Custom Video Stream Track (with SAM3 processing)
# =============================================================================

class SAM3VideoStreamTrack(VideoStreamTrack):
    """
    Custom video stream track that applies SAM3 segmentation to each frame.
    Uses a simple frame-drop mechanism to maintain real-time performance.
    """
    
    def __init__(self, track: VideoStreamTrack, text_prompt: Optional[str] = None,
                 threshold: float = 0.5, mask_threshold: float = 0.5):
        super().__init__()
        self.track = track
        self.text_prompt = text_prompt
        self.threshold = threshold
        self.mask_threshold = mask_threshold
        self.frames_processed = 0
        self.total_latency = 0.0
        self._queue = asyncio.Queue(maxsize=1)  # Only keep latest frame
        self._running = True
        
        logger.info(f"🎥 SAM3 video track initialized: prompt='{text_prompt}'")
    
    async def recv(self):
        """
        Receive frame from source track, apply SAM3 segmentation, return processed frame.
        """
        try:
            # Get latest frame from source
            frame = await self.track.recv()
            
            # Simple frame dropper: if we already have a frame in queue, drop it
            # and replace with the newest one. This prevents lag build-up.
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
            
            await self._queue.put(frame)
            
            # Process the latest frame
            current_frame = await self._queue.get()
            start_time = time.time()
            
            # Convert to ndarray
            img = current_frame.to_ndarray(format="rgb24")
            pil_img = Image.fromarray(img)
            
            # Apply SAM3 segmentation if text prompt provided
            if self.text_prompt:
                try:
                    result = image_segment_api(
                        image=pil_img,
                        text=self.text_prompt,
                        threshold=self.threshold,
                        mask_threshold=self.mask_threshold,
                    )
                    
                    # Overlay masks on image
                    if result["masks"]:
                        img = self._overlay_masks(img, result["masks"])
                
                except Exception as e:
                    logger.error(f"SAM3 processing failed: {e}")
            
            # Convert back to video frame
            new_frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            new_frame.pts = current_frame.pts
            new_frame.time_base = current_frame.time_base
            
            # Update stats
            latency = (time.time() - start_time) * 1000  # ms
            self.frames_processed += 1
            self.total_latency += latency
            
            if self.frames_processed % 30 == 0:  # Log every 30 frames
                avg_latency = self.total_latency / self.frames_processed
                logger.info(f"📊 Processed {self.frames_processed} frames, avg latency: {avg_latency:.1f}ms")
            
            return new_frame
        
        except Exception as e:
            logger.error(f"Frame processing error: {e}")
            raise
    
    def _overlay_masks(self, img: np.ndarray, masks: List[Any]) -> np.ndarray:
        """
        Overlay segmentation masks on image with transparency.
        Uses robust handling for SAM3 mask formats (can be 3D, 4D, 5D).
        """
        overlay = img.copy()
        H, W = img.shape[:2]
        
        for i, mask in enumerate(masks):
            # Convert tensor to numpy, handling bfloat16
            if isinstance(mask, torch.Tensor):
                if mask.dtype == torch.bfloat16:
                    mask = mask.float()
                mask_np = mask.detach().cpu().numpy()
            else:
                mask_np = np.array(mask)
            
            # Squeeze singleton dimensions (CRITICAL for SAM3 - can be 3D, 4D, 5D)
            while mask_np.ndim > 2:
                mask_np = np.squeeze(mask_np, axis=0)
            
            if mask_np.ndim != 2:
                logger.warning(f"Skipping mask with unexpected shape: {mask_np.shape}")
                continue
            
            # Binarize
            mask_np = (mask_np > 0).astype(np.uint8)
            
            # Resize mask to match frame resolution if needed
            if mask_np.shape[0] != H or mask_np.shape[1] != W:
                mask_np = cv2.resize(mask_np, (W, H), interpolation=cv2.INTER_NEAREST)
            
            # Create boolean mask
            mask_bool = mask_np > 0
            
            # Use bright, saturated colors for high visibility
            bright_colors = [
                (255, 0, 255),    # Bright Magenta
                (0, 255, 255),    # Bright Cyan
                (255, 255, 0),    # Bright Yellow
                (255, 0, 0),      # Bright Red
                (0, 255, 0),      # Bright Green
                (255, 128, 0),    # Bright Orange
                (128, 0, 255),    # Bright Purple
                (0, 255, 128),    # Bright Spring Green
            ]
            color = np.array(bright_colors[i % len(bright_colors)], dtype=np.uint8)
            
            # Apply colored mask with alpha blending (per-channel for correctness)
            alpha = 0.9
            for c in range(3):
                overlay[:, :, c] = np.where(
                    mask_bool,
                    (overlay[:, :, c].astype(np.float32) * (1 - alpha) + color[c] * alpha).astype(np.uint8),
                    overlay[:, :, c]
                )
        
        return overlay

# =============================================================================
# WebRTC Endpoints
# =============================================================================

@router.post("/webrtc/offer", response_model=WebRTCAnswerResponse)
async def webrtc_offer(request: WebRTCOfferRequest):
    """
    Handle WebRTC offer from client.
    
    Creates a peer connection with STUN server and returns an SDP answer.
    The video stream will have SAM3 segmentation applied in real-time.
    """
    session_id = str(uuid.uuid4())
    
    try:
        # Create peer connection with STUN configuration for HF Spaces
        config = RTCConfiguration(
            iceServers=[
                RTCIceServer(urls=["stun:stun.l.google.com:19302"]),
                RTCIceServer(urls=["stun:stun1.l.google.com:19302"]),
            ]
        )
        pc = RTCPeerConnection(configuration=config)
        peer_connections[session_id] = pc
        
        logger.info(f"🔌 New WebRTC session: {session_id}")
        
        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            logger.info(f"Connection state: {pc.connectionState}")
            if pc.connectionState in ["failed", "closed"]:
                await cleanup_session(session_id)
        
        @pc.on("track")
        async def on_track(track):
            logger.info(f"📹 Track received: {track.kind}")
            
            if track.kind == "video":
                # Create SAM3-enhanced video track
                sam3_track = SAM3VideoStreamTrack(
                    media_relay.subscribe(track),
                    text_prompt=request.text_prompt,
                    threshold=request.threshold,
                    mask_threshold=request.mask_threshold,
                )
                
                # Add track to peer connection
                pc.addTrack(sam3_track)
                
                logger.info(f"✅ SAM3 video track added to session {session_id}")
        
        # Set remote description (offer)
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=request.sdp, type=request.type)
        )
        
        # Create answer
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        
        logger.info(f"✅ WebRTC answer created for session {session_id}")
        
        return WebRTCAnswerResponse(
            sdp=pc.localDescription.sdp,
            type=pc.localDescription.type,
            session_id=session_id,
        )
    
    except Exception as e:
        logger.error(f"WebRTC offer failed: {e}")
        if session_id in peer_connections:
            await cleanup_session(session_id)
        raise HTTPException(status_code=500, detail=f"WebRTC setup failed: {str(e)}")

@router.delete("/webrtc/session/{session_id}")
async def close_session(session_id: str):
    """Close a WebRTC session."""
    if session_id not in peer_connections:
        raise HTTPException(status_code=404, detail="Session not found")
    
    await cleanup_session(session_id)
    return {"status": "closed", "session_id": session_id}

@router.get("/stats", response_model=StreamStatsResponse)
async def get_stream_stats():
    """Get streaming statistics."""
    active_sessions = len(peer_connections)
    
    # Calculate aggregate stats from all active tracks
    total_frames = 0
    total_latency = 0.0
    track_count = 0
    
    for pc in peer_connections.values():
        for sender in pc.getSenders():
            if hasattr(sender.track, 'frames_processed'):
                total_frames += sender.track.frames_processed
                if sender.track.frames_processed > 0:
                    avg = sender.track.total_latency / sender.track.frames_processed
                    total_latency += avg
                    track_count += 1
    
    avg_latency = total_latency / track_count if track_count > 0 else 0.0
    
    return StreamStatsResponse(
        active_sessions=active_sessions,
        total_frames_processed=total_frames,
        avg_latency_ms=avg_latency,
    )

# =============================================================================
# Cleanup
# =============================================================================

async def cleanup_session(session_id: str):
    """Clean up a WebRTC session safely."""
    if session_id in peer_connections:
        pc = peer_connections.pop(session_id, None)
        if pc:
            try:
                await pc.close()
                logger.info(f"🧹 Session cleaned up: {session_id}")
            except Exception as e:
                logger.error(f"Error closing peer connection: {e}")
    else:
        logger.debug(f"Session {session_id} already cleaned up")

async def cleanup_all_sessions():
    """Clean up all WebRTC sessions (called on shutdown)."""
    logger.info("🧹 Cleaning up all WebRTC sessions")
    for session_id in list(peer_connections.keys()):
        await cleanup_session(session_id)

