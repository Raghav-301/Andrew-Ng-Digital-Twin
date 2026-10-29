// Browser-side Transformers.js Neural Embedder (Pathway B: Xenova/bge-base-en-v1.5)

let embedPipeline: any = null;
let isInitializing = false;
let initPromise: Promise<any> | null = null;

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

      embedPipeline = await pipeline('feature-extraction', 'Xenova/bge-base-en-v1.5', {
        quantized: true,
        progress_callback: (data: any) => {
          if (data?.status === 'progress' && data?.total && onProgress) {
            const pct = Math.round((data.loaded / data.total) * 100);
            onProgress(pct);
          }
        }
      });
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

export async function embedQuery(text: string): Promise<number[] | null> {
  try {
    const pipe = await getEmbedder();
    if (!pipe) return null;

    // Asymmetric retrieval prefix required by BAAI/bge-base-en-v1.5
    const prompt = `Represent this sentence for searching relevant passages: ${text}`;
    const output = await pipe(prompt, { pooling: 'mean', normalize: true });

    // Output is a Tensor; extract the 768-dim float array
    return Array.from(output.data);
  } catch (err) {
    console.error('Embedding error:', err);
    return null;
  }
}

