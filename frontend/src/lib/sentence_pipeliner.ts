/**
 * Sentence Pipelining & TTS Text Sanitizer Engine
 * 
 * Accurately segments streaming text on every full stop ('.') while protecting:
 * - Floating point decimal numbers (e.g. 0.214, 3.5, 95.1%)
 * - Common technical abbreviations (e.g., e.g., i.e., vs., Dr., Prof.)
 * 
 * Sanitizes text for Kyutai Pocket TTS / Web Audio:
 * - Purges markdown styling, bold/italics, bullet asterisks, code blocks
 * - Strips citation brackets like [^1], [1], [Source 2]
 * - Converts mathematical LaTeX expressions into natural spoken English:
 *   e.g., $\theta$ -> "theta", $\lambda$ -> "lambda", $J(\theta)$ -> "J of theta"
 */

export interface PipelinedSentence {
  index: number;
  text: string;
  wordCount: number;
}

/**
 * Sanitizes raw LLM markdown and LaTeX output into natural spoken text.
 */
export function sanitizeForVoice(rawText: string): string {
  let text = rawText;

  // 1. Remove Markdown headers, bold, italics, code blocks
  text = text.replace(/#+\s*/g, '');
  text = text.replace(/\*\*(.*?)\*\*/g, '$1');
  text = text.replace(/\*(.*?)\*/g, '$1');
  text = text.replace(/`{1,3}[^`]*`{1,3}/g, '');
  text = text.replace(/<!--.*?-->/g, '');

  // 2. Remove Citation markers: [^1], [1], [^1][^2], [1, 2]
  text = text.replace(/\[\^?\d+(?:,\s*\^?\d+)*\]/g, '');
  text = text.replace(/\[\s*(?:source|doc|page)\s*[^\]]*\]/gi, '');
  text = text.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1'); // Keep link label, strip URL

  // 3. Convert LaTeX mathematical formulas into natural spoken English
  text = text.replace(/\$J\((?:w,b|\theta)\)\$/g, 'J of theta');
  text = text.replace(/\$J_\{base\}\(w,b\)\$/g, 'base loss J');
  text = text.replace(/\\frac\{\\partial J\}\{\\partial w\}/g, 'partial J with respect to w');
  text = text.replace(/\\frac\{\\lambda\}\{2m\}\|w\|_2\^2/g, 'lambda over 2m times w squared');
  text = text.replace(/\\frac\{1\}\{1-p\}/g, '1 over 1 minus p');
  text = text.replace(/\\theta/g, 'theta');
  text = text.replace(/\\lambda/g, 'lambda');
  text = text.replace(/\\mu/g, 'mu');
  text = text.replace(/\\sigma\^2/g, 'sigma squared');
  text = text.replace(/\\sigma/g, 'sigma');
  text = text.replace(/\\gamma/g, 'gamma');
  text = text.replace(/\\beta/g, 'beta');
  text = text.replace(/\\epsilon/g, 'epsilon');
  text = text.replace(/\\eta/g, 'learning rate eta');
  text = text.replace(/\\nabla/g, 'gradient');
  text = text.replace(/\\le|\\leq/g, 'less than or equal to');
  text = text.replace(/\\ge|\\geq/g, 'greater than or equal to');
  text = text.replace(/\\propto/g, 'is proportional to');
  text = text.replace(/\\approx/g, 'approximately');
  text = text.replace(/\\cdot/g, 'times');
  text = text.replace(/\\|/g, '');
  text = text.replace(/\$+/g, ''); // Strip remaining raw dollar math delimiters

  // 4. Clean excess whitespace and newlines
  text = text.replace(/[\r\n]+/g, ' ');
  text = text.replace(/\s+/g, ' ').trim();

  return text;
}

/**
 * Splits streaming text on every full stop ('.'), returning ready complete sentences
 * and any trailing uncompleted remainder.
 */
export function extractSentencesOnFullStop(
  streamedText: string,
  _isStreaming?: boolean
): { sentences: string[]; remainder: string } {
  if (!streamedText) return { sentences: [], remainder: '' };

  const sanitized = sanitizeForVoice(streamedText);

  // Step 1: Protect decimal numbers (e.g. 0.214, 3.5, 95.1) from false splitting
  const protectedDecimals = sanitized.replace(/(\d)\.(\d)/g, '$1__DOT__$2');

  // Step 2: Protect common abbreviations
  const protectedAbbreviations = protectedDecimals.replace(
    /\b(e\.g|i\.e|vs|approx|Dr|Prof|Mr|Mrs|Ms|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\./gi,
    '$1__DOT__'
  );

  // Step 3: Split on every full stop followed by whitespace or end of string
  // Matches a literal '.' followed by whitespace or end of segment
  const parts = protectedAbbreviations.split(/\.\s+/);

  const sentences: string[] = [];
  let remainder = '';

  // If the last part does not end with a period, it's still being streamed
  const hasTrailingPeriod = protectedAbbreviations.endsWith('.');
  const completePartCount = hasTrailingPeriod ? parts.length : parts.length - 1;

  for (let i = 0; i < completePartCount; i++) {
    const rawSentence = parts[i].trim();
    if (rawSentence.length > 0) {
      // Restore protected dots
      const restored = rawSentence.replace(/__DOT__/g, '.');
      sentences.push(restored.endsWith('.') ? restored : `${restored}.`);
    }
  }

  if (!hasTrailingPeriod && parts.length > 0) {
    remainder = parts[parts.length - 1].replace(/__DOT__/g, '.').trim();
  }

  return { sentences, remainder };
}

