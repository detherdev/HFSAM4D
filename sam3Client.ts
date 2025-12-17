// sam3Client.ts
// TypeScript SDK for SAM3 Segmentation Service

export type OutputMode = "rle" | "png";

export type ImageRef = { url?: string; b64?: string };
export type VideoRef = { url?: string; b64?: string };

export type ImageSegmentRequest = {
  image: ImageRef;
  text?: string | null;
  points?: number[][] | null;         // [[x,y],...]
  point_labels?: number[] | null;     // 1 pos, 0 neg
  boxes?: number[][] | null;          // [[x1,y1,x2,y2],...]
  box_labels?: number[] | null;       // 1 pos, 0 neg
  multimask?: boolean;
  threshold?: number;
  mask_threshold?: number;
  return_semantic?: boolean;
  output?: OutputMode;
};

export type ImageSegmentBatchRequest = {
  images: ImageRef[];
  texts: (string | null)[];
  threshold?: number;
  mask_threshold?: number;
  output?: OutputMode;
};

export type VideoObjectPrompt = { 
  id: number; 
  points: number[][]; 
  labels: number[] 
};

export type VideoTrackTextRequest = {
  video: VideoRef;
  text: string;
  max_frames?: number;
  streaming?: boolean;
};

export type VideoTrackPointsRequest = {
  video: VideoRef;
  objects: VideoObjectPrompt[];
  max_frames?: number;
  streaming?: boolean;
};

export type MaskRLE = {
  size: [number, number];  // [height, width]
  counts: string;          // COCO compressed RLE string
};

export type ImageSegmentResponse = {
  masks: (MaskRLE | string)[];  // RLE or base64 PNG
  boxes?: number[][] | null;
  scores?: number[] | null;
  semantic_mask?: MaskRLE | null;
};

export type VideoFrameOutput = {
  frame_idx: number;
  object_ids?: number[] | null;
  boxes?: number[][] | null;
  scores?: number[] | null;
  masks?: (MaskRLE | string)[] | null;
};

export type VideoTrackResponse = {
  frames: VideoFrameOutput[];
};

/**
 * TypeScript client for SAM3 Segmentation Service (FastAPI-compatible).
 * 
 * @example
 * ```typescript
 * // Initialize client
 * const client = new Sam3Client("http://localhost:7860");
 * 
 * // Image segmentation with text
 * const result = await client.imageSegment({
 *   image: { url: "https://example.com/image.jpg" },
 *   text: "cat"
 * });
 * 
 * // Image segmentation with points
 * const result = await client.imageSegment({
 *   image: { url: "https://example.com/image.jpg" },
 *   points: [[100, 200], [150, 250]],
 *   point_labels: [1, 1]
 * });
 * 
 * // Batch segmentation
 * const results = await client.imageSegmentBatch({
 *   images: [{ url: "url1.jpg" }, { url: "url2.jpg" }],
 *   texts: ["cat", "dog"]
 * });
 * ```
 */
export class Sam3Client {
  constructor(
    private baseUrl: string,
    private apiKey?: string,
    private timeout: number = 120000
  ) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }
  
  /**
   * Convert local file to base64 (Node.js only).
   */
  static async fileToBase64(filePath: string): Promise<string> {
    if (typeof window !== 'undefined') {
      throw new Error('fileToBase64 is only available in Node.js');
    }
    const fs = await import('fs/promises');
    const buffer = await fs.readFile(filePath);
    return buffer.toString('base64');
  }

  private headers(): HeadersInit {
    return {
      "Content-Type": "application/json",
      ...(this.apiKey ? { Authorization: `Bearer ${this.apiKey}` } : {}),
    };
  }

  private async request<T>(
    path: string,
    options: RequestInit = {}
  ): Promise<T> {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), this.timeout);

    try {
      const response = await fetch(`${this.baseUrl}${path}`, {
        ...options,
        headers: { ...this.headers(), ...options.headers },
        signal: controller.signal,
      });

      if (!response.ok) {
        const error = await response.text();
        throw new Error(`HTTP ${response.status}: ${error}`);
      }

      return await response.json();
    } finally {
      clearTimeout(timeoutId);
    }
  }

  /**
   * Check service health.
   */
  async health(): Promise<{ ok: boolean; model_loaded: boolean; device?: string }> {
    return this.request("/v1/health");
  }

  /**
   * Segment an image using text, points, boxes, or combinations.
   */
  async imageSegment(req: ImageSegmentRequest): Promise<ImageSegmentResponse> {
    return this.request("/v1/image/segment", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  /**
   * Segment multiple images in batch.
   */
  async imageSegmentBatch(req: ImageSegmentBatchRequest): Promise<ImageSegmentResponse[]> {
    return this.request("/v1/image/segment_batch", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  /**
   * Track objects in video using text prompt.
   */
  async videoTrackText(req: VideoTrackTextRequest): Promise<VideoTrackResponse> {
    return this.request("/v1/video/track_text", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  /**
   * Track multiple objects in video using point prompts.
   */
  async videoTrackPoints(req: VideoTrackPointsRequest): Promise<VideoTrackResponse> {
    return this.request("/v1/video/track_points", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }
}

// Example usage
async function example() {
  const client = new Sam3Client("https://huggingface.co/spaces/daveyRI/SAM4");

  // Check health
  const health = await client.health();
  console.log("Service health:", health);

  // Image segmentation with text
  const result = await client.imageSegment({
    image: { url: "https://example.com/image.jpg" },
    text: "cat",
  });
  console.log(`Found ${result.masks.length} masks`);

  // Image segmentation with points
  const pointResult = await client.imageSegment({
    image: { url: "https://example.com/image.jpg" },
    points: [[100, 200], [150, 250]],
    point_labels: [1, 1],  // Both foreground
  });
  console.log("Segmented with points");

  // Video tracking
  const videoResult = await client.videoTrackText({
    video: { url: "https://example.com/video.mp4" },
    text: "person",
    max_frames: 50,
  });
  console.log(`Tracked ${videoResult.frames.length} frames`);
}

