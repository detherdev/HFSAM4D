// sam3Client.ts
// TypeScript SDK for SAM3 Segmentation Service (FastAPI + HF Spaces)

export type OutputMode = "rle" | "png";

/* ============================================================================
 * Input references
 * ========================================================================== */

export type ImageRef = { url?: string; b64?: string };
export type VideoRef = { url?: string; b64?: string };

/* ============================================================================
 * Image APIs
 * ========================================================================== */

export type ImageSegmentRequest = {
  image: ImageRef;
  text?: string | null;

  points?: number[][] | null;         // [[x, y], ...]
  point_labels?: number[] | null;     // 1 = positive, 0 = negative

  boxes?: number[][] | null;          // [[x1, y1, x2, y2], ...]
  box_labels?: number[] | null;       // 1 = include, 0 = exclude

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

/* ============================================================================
 * Video APIs
 * ========================================================================== */

export type VideoObjectPrompt = {
  id: number;
  points: number[][];
  labels: number[];
};

export type VideoTrackTextRequest = {
  video: VideoRef;
  text: string;
  max_frames?: number;
};

export type VideoTrackPointsRequest = {
  video: VideoRef;
  objects: VideoObjectPrompt[];
  max_frames?: number;
};

/* ============================================================================
 * Outputs
 * ========================================================================== */

/**
 * NOTE:
 * This matches server.py exactly:
 * - simple row-major RLE
 * - NOT COCO compressed string
 */
export type MaskRLE = {
  size: [number, number];   // [height, width]
  counts: number[];         // run-length counts
};

export type ImageSegmentResponse = {
  masks: (MaskRLE | string)[];
  boxes?: number[][] | null;
  scores?: number[] | null;
  semantic_mask?: MaskRLE | null;
};

export type VideoFrameOutput = {
  frame_idx: number;
  object_ids?: number[] | null;
  boxes?: number[][] | null;
  scores?: number[] | null;

  /**
   * Masks are keyed by object ID:
   * {
   *   "1": MaskRLE,
   *   "2": MaskRLE
   * }
   */
  masks?: Record<string, MaskRLE | string> | null;
};

export type VideoTrackResponse = {
  frames: VideoFrameOutput[];
};

/* ============================================================================
 * Client
 * ========================================================================== */

export class Sam3Client {
  constructor(
    /**
     * IMPORTANT:
     * Use the HF Spaces runtime URL:
     * https://<space-name>.hf.space
     *
     * NOT:
     * https://huggingface.co/spaces/...
     */
    private baseUrl: string,
    private apiKey?: string,
    private timeoutMs: number = 120_000
  ) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }

  /* ------------------------------------------------------------------------ */

  static async fileToBase64(filePath: string): Promise<string> {
    if (typeof window !== "undefined") {
      throw new Error("fileToBase64 is Node.js only");
    }
    const fs = await import("fs/promises");
    const buffer = await fs.readFile(filePath);
    return buffer.toString("base64");
  }

  private headers(): HeadersInit {
    return {
      "Content-Type": "application/json",
      ...(this.apiKey ? { Authorization: `Bearer ${this.apiKey}` } : {}),
    };
  }

  private async request<T>(path: string, init: RequestInit): Promise<T> {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), this.timeoutMs);

    try {
      const res = await fetch(`${this.baseUrl}${path}`, {
        ...init,
        headers: { ...this.headers(), ...init.headers },
        signal: controller.signal,
      });

      if (!res.ok) {
        const text = await res.text();
        throw new Error(`HTTP ${res.status}: ${text}`);
      }

      return res.json();
    } finally {
      clearTimeout(timeout);
    }
  }

  /* =========================================================================
   * Health
   * ======================================================================= */

  async health(): Promise<{
    ok: boolean;
    model_loaded: boolean;
    device?: string;
    models_cached?: string[];
  }> {
    return this.request("/v1/health", { method: "GET" });
  }

  /* =========================================================================
   * Image APIs
   * ======================================================================= */

  async imageSegment(req: ImageSegmentRequest): Promise<ImageSegmentResponse> {
    return this.request("/v1/image/segment", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  async imageSegmentBatch(
    req: ImageSegmentBatchRequest
  ): Promise<ImageSegmentResponse[]> {
    return this.request("/v1/image/segment/batch", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  /* =========================================================================
   * Video APIs
   * ======================================================================= */

  async videoTrackText(
    req: VideoTrackTextRequest
  ): Promise<VideoTrackResponse> {
    return this.request("/v1/video/track_text", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  async videoTrackPoints(
    req: VideoTrackPointsRequest
  ): Promise<VideoTrackResponse> {
    return this.request("/v1/video/track_points", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }
}

/* ============================================================================
 * Example usage
 * ========================================================================== */

async function example() {
  const client = new Sam3Client(
    "https://daveyri-sam4.hf.space" // ✅ correct HF Spaces base URL
  );

  const health = await client.health();
  console.log("Health:", health);

  const imageRes = await client.imageSegment({
    image: { url: "https://raw.githubusercontent.com/gradio-app/gradio/main/test/test_files/bus.png" },
    text: "bus",
  });

  console.log("Masks:", imageRes.masks.length);
}
