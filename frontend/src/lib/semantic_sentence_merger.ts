import { sanitizeForVoice } from './sentence_pipeliner';

/**
 * Semantic Sentence Merger (Conversational Pacing)
 * 
 * Eliminates awkward silences and staccato speech in Pocket TTS:
 * Rather than breaking on every single full stop (which causes abrupt 0.5s stops
 * for short sentences like "Yes." or "That is correct."), this module groups
 * short sentences into fluent conversational clauses of ~12-25 words (~4-6 seconds of speech).
 * 
 * Streaming-Safe Guarantee:
 * Once a chunk is emitted at index 0, 1, 2..., it is strictly immutable and will
 * NEVER be modified or re-indexed as additional tokens stream in.
 * 
 * Reversion Note:
 * To revert back to strict full-stop splitting at any time, switch the import
 * in `VoiceModal.tsx` to `sentence_pipeliner.ts`.
 */

export interface MergedSentenceChunk {
  index: number;
  text: string;
  wordCount: number;
}

/**
 * Merges streaming sentences based on word count thresholds for fluid speech cadence.
 * 
 * @param streamedText Full or streaming response string
 * @param isStreaming Whether the LLM is actively streaming more tokens
 * @param minWordsPerChunk Minimum words before emitting a standalone speech chunk (default: 12)
 */
export function extractSemanticallyMergedSentences(
  streamedText: string,
  isStreaming: boolean = false,
  minWordsPerChunk: number = 12
): { sentences: string[]; remainder: string } {
  if (!streamedText) return { sentences: [], remainder: '' };

  // 1. Sanitize Markdown headers, LaTeX math, and bracket citations
  const sanitized = sanitizeForVoice(streamedText);

  // 2. Protect floating-point decimals (e.g. 0.214, 3.5, 99.9%)
  const protectedDecimals = sanitized.replace(/(\d)\.(\d)/g, '$1__DOT__$2');

  // 3. Protect common technical & academic abbreviations
  const protectedAbbreviations = protectedDecimals.replace(
    /\b(e\.g|i\.e|vs|approx|Dr|Prof|Mr|Mrs|Ms|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\./gi,
    '$1__DOT__'
  );

  // 4. Split on sentence boundaries: period, question mark, or exclamation mark followed by whitespace
  const rawParts = protectedAbbreviations.split(/(?<=[.?!])\s+/);

  const hasTrailingPunctuation = /[.?!]$/.test(protectedAbbreviations.trim());
  const completePartCount = hasTrailingPunctuation ? rawParts.length : rawParts.length - 1;

  const completeSentences: string[] = [];
  for (let i = 0; i < Math.max(0, completePartCount); i++) {
    const raw = rawParts[i].trim();
    if (raw.length > 0) {
      completeSentences.push(raw.replace(/__DOT__/g, '.'));
    }
  }

  let remainder = '';
  if (!hasTrailingPunctuation && rawParts.length > 0) {
    remainder = rawParts[rawParts.length - 1].replace(/__DOT__/g, '.').trim();
  }

  // 5. Group sentences into conversational clauses
  const chunks: string[] = [];
  let currentAccumulator: string[] = [];
  let currentWordCount = 0;

  for (let i = 0; i < completeSentences.length; i++) {
    const s = completeSentences[i];
    const words = s.split(/\s+/).filter(Boolean).length;

    currentAccumulator.push(s);
    currentWordCount += words;

    // When the accumulated group reaches the conversational pacing threshold, emit it
    if (currentWordCount >= minWordsPerChunk) {
      chunks.push(currentAccumulator.join(' '));
      currentAccumulator = [];
      currentWordCount = 0;
    }
  }

  // 6. Handle trailing complete sentences that did not reach minWordsPerChunk
  if (currentAccumulator.length > 0) {
    const leftover = currentAccumulator.join(' ');
    // If the LLM has completed generation (not streaming), flush all remaining text immediately
    if (!isStreaming) {
      chunks.push(leftover);
    } else {
      // Actively streaming: keep leftover pending for the next incoming sentence
      remainder = leftover + (remainder ? ' ' + remainder : '');
    }
  }

  return { sentences: chunks, remainder };
}
