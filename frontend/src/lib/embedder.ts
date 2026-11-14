// Browser-side Transformers.js Neural Embedder (Pathway B: Xenova/bge-base-en-v1.5)
// Dynamically leverages GPU (WebGPU) if available, with automatic multi-threaded CPU (WASM) fallback.

let embedPipeline: any = null;
let isInitializing = false;
let initPromise: Promise<any> | null = null;
let activeDevice: 'webgpu' | 'wasm' = 'wasm';

export async function getEmbedder(onProgress?: (progress: number) => void) {
  if (embedPipeline) return embedPipeline;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    isInitializing = true;
    try {
      const { pipeline, env } = await import('@xenova/transformers');

      // Configure transformers.js for optimal browser execution
      env.allowLocalModels = false;
      env.useBrowserCache = true;

      // Configure CPU multi-threading and SIMD for machines without GPU
      if (env.backends?.onnx?.wasm) {
        const cores = typeof navigator !== 'undefined' ? (navigator.hardwareConcurrency || 4) : 4;
        env.backends.onnx.wasm.numThreads = Math.min(8, cores);
        env.backends.onnx.wasm.simd = true;
      }

      // Check if WebGPU (hardware GPU acceleration) is supported
      const hasWebGPU = typeof navigator !== 'undefined' && 'gpu' in navigator && !!navigator.gpu;

      if (hasWebGPU) {
        try {
          console.log('[Embedder] GPU detected. Attempting WebGPU acceleration...');
          const options: any = {
            device: 'webgpu',
            quantized: true,
            progress_callback: (data: any) => {
              if (data?.status === 'progress' && data?.total && onProgress) {
                const pct = Math.round((data.loaded / data.total) * 100);
                onProgress(pct);
              }
            }
          };
          embedPipeline = await pipeline('feature-extraction', 'Xenova/bge-base-en-v1.5', options);
          activeDevice = 'webgpu';
          console.log('[Embedder] Successfully initialized on GPU (WebGPU).');
          return embedPipeline;
        } catch (gpuErr) {
          console.warn('[Embedder] WebGPU initialization failed, falling back to CPU (WASM):', gpuErr);
        }
      }

      // Fallback: CPU execution via WASM with multi-core parallelism
      console.log(`[Embedder] Running in CPU mode (WASM with ${env.backends?.onnx?.wasm?.numThreads || 4} threads).`);
      const cpuOptions: any = {
        device: 'wasm',
        quantized: true,
        progress_callback: (data: any) => {
          if (data?.status === 'progress' && data?.total && onProgress) {
            const pct = Math.round((data.loaded / data.total) * 100);
            onProgress(pct);
          }
        }
      };
      embedPipeline = await pipeline('feature-extraction', 'Xenova/bge-base-en-v1.5', cpuOptions);
      activeDevice = 'wasm';
      return embedPipeline;
    } catch (err) {
      console.error('Failed to load in-browser BGE embedder:', err);
      return null;
    } finally {
      isInitializing = false;
    }
  })();

  return initPromise;
}

export function getActiveEmbedderDevice(): 'webgpu' | 'wasm' {
  return activeDevice;
}

// In-Memory LRU Vector Cache (0 ms CPU cost for repeated / similar sub-queries)
const embeddingCache = new Map<string, number[]>();
const MAX_CACHE_SIZE = 256;

export async function embedQuery(text: string): Promise<number[] | null> {
  const trimmed = text.trim();
  if (embeddingCache.has(trimmed)) {
    return embeddingCache.get(trimmed)!;
  }

  try {
    const pipe = await getEmbedder();
    if (!pipe) return null;

    // Asymmetric retrieval prefix required by BAAI/bge-base-en-v1.5
    const prompt = `Represent this sentence for searching relevant passages: ${trimmed}`;
    const output = await pipe(prompt, { pooling: 'mean', normalize: true });

    // Output is a Tensor; extract the 768-dim float array
    const vector = Array.from(output.data) as number[];
    
    // Save to LRU cache
    if (embeddingCache.size >= MAX_CACHE_SIZE) {
      const firstKey = embeddingCache.keys().next().value;
      if (firstKey) embeddingCache.delete(firstKey);
    }
    embeddingCache.set(trimmed, vector);

    return vector;
  } catch (err) {
    console.error('Embedding error:', err);
    return null;
  }
}

/**
 * Batched Vectorization: Encodes multiple sub-queries concurrently with shared caching.
 */
export async function embedQueries(texts: string[]): Promise<(number[] | null)[]> {
  if (!texts || texts.length === 0) return [];
  
  return Promise.all(texts.map(t => embedQuery(t)));
}

