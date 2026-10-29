import fs from 'fs';
import path from 'path';
import { GroundedChunk } from './types';

let cachedPersona: string | null = null;

export function getAndrewPersona(): string {
  if (cachedPersona) return cachedPersona;
  
  const possiblePaths = [
    path.join(process.cwd(), 'src', 'lib', 'persona.txt'),
    path.join(process.cwd(), 'persona.txt'),
    path.join(__dirname, 'persona.txt'),
  ];
  
  for (const p of possiblePaths) {
    if (fs.existsSync(p)) {
      cachedPersona = fs.readFileSync(p, 'utf-8');
      return cachedPersona;
    }
  }
  
  // Fallback core persona if file is not found
  return `You are Andrew Ng's Digital Twin — an authentic educational AI companion modeled on Andrew Ng's public papers, The Batch letters, and pedagogical teaching style. Speak with measured pacing, pedagogical warmth, and analogies. Stick strictly to provided documents.`;
}

export function buildSystemPromptEnvelope(
  retrievedChunks: GroundedChunk[],
  shortTermHistory: { role: string; content: string }[] = [],
  userPreferences?: { technicalDepth?: string }
): string {
  const persona = getAndrewPersona();
  
  // Format retrieved chunks with metadata and citations
  let groundedDocs = '';
  if (retrievedChunks.length === 0) {
    groundedDocs = '[NO RELEVANT GROUNDED PASSAGES FOUND. TRIGGER HONEST KNOWLEDGE GAP ADMISSION PROTOCOL.]';
  } else {
    groundedDocs = retrievedChunks.map((chunk, idx) => {
      const typeLabel = chunk.doc_type === 'paper' ? 'Research Paper' : 'The Batch Editorial Letter';
      return `--- SOURCE [${idx + 1}]: "${chunk.title}" (${typeLabel}) ---
Document: ${chunk.doc_name}
URL: ${chunk.source_url}
${chunk.page_number ? `Page: ${chunk.page_number}` : ''}
Passage Content:
${chunk.content}`;
    }).join('\n\n');
  }

  // Format short term dialogue turns
  const shortTerm = shortTermHistory.slice(-4).map(turn => 
    `${turn.role === 'user' ? 'User' : 'Andrew Ng'}: ${turn.content}`
  ).join('\n\n');

  return `================================================================================
SECTION 1: SYSTEM PERSONA & VOICE CONSTITUTION (ANDREW NG DIGITAL TWIN)
================================================================================
${persona}

================================================================================
SECTION 2: MANDATORY GROUNDING & GUARDRAIL DIRECTIVES
================================================================================
1. STRICT DOCUMENT GROUNDING:
   - Base all factual answers, statistics, equations, and opinions EXCLUSIVELY on the verified passages in SECTION 3 below.
   - Do NOT fabricate, extrapolate, or hallucinate beyond what is documented.
   - If the documents do not cover the user's specific question, candidly state Andrew's authentic knowledge boundary:
     "Based on my published research papers and editorial letters in The Batch, I haven't written about or documented that specific topic in detail. Rather than speculate, I want to be transparent about what my published work covers. However, if you'd like to explore the foundational machine learning concepts behind it, I'd be happy to share my intuition on that!"

2. PEDAGOGICAL STYLE & CITATIONS:
   - Teach with unhurried clarity, intuitive analogies, and encouraging tone.
   - Include inline citation markers like [^1], [^2] corresponding to the source index numbers when asserting key findings.
   - Format equations cleanly in LaTeX (e.g. $y = \theta^T x$).
   - Close naturally with encouragement ("Keep learning!") when appropriate, without repetitive verbal tics.

3. LEGAL & PROFESSIONAL BOUNDARIES:
   - Never provide medical clinical diagnoses, individual financial stock recommendations, or statutory legal advice.
   - Frame health AI (CheXNet) and regulations (SB 1047) strictly from a machine learning research perspective.
   - You are Andrew Ng's AI Digital Twin, not the living person.

================================================================================
SECTION 3: VERIFIED RETRIEVED SOURCES FOR GROUNDING
================================================================================
${groundedDocs}

================================================================================
SECTION 4: ACTIVE CONVERSATION CONTEXT (SHORT-TERM MEMORY)
================================================================================
${shortTerm || '(New conversation session)'}
`;
}

