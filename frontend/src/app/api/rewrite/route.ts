import { NextRequest, NextResponse } from "next/server";
import https from "https";
import fs from "fs";
import path from "path";
import { RewriteResponse } from "@/lib/types";

export const dynamic = "force-dynamic";

function readEnvLocal(): Record<string, string> {
  try {
    const envPath = path.resolve(process.cwd(), ".env.local");
    if (fs.existsSync(envPath)) {
      const vars: Record<string, string> = {};
      fs.readFileSync(envPath, "utf-8")
        .split(/\r?\n/)
        .forEach((line) => {
          const m = line.match(/^([A-Z_]+)=(.+)$/);
          if (m) vars[m[1]] = m[2].trim();
        });
      return vars;
    }
  } catch {}
  return {};
}

function getGeminiApiKey(): string {
  return (readEnvLocal().GEMINI_API_KEY || process.env.GEMINI_API_KEY || "").trim();
}

function getGroqApiKey(): string {
  return (readEnvLocal().GROQ_API_KEY || process.env.GROQ_API_KEY || "").trim();
}

const SYSTEM_PROMPT = `You are the Joint Context-Aware Query Rewriter and Multi-Query Expansion Engine for Andrew Ng's Digital Twin RAG system (§ 2.2).
The knowledge base contains:
- 263 peer-reviewed research papers (e.g., Make3D, CheXNet, CS229 lecture notes, deep learning optimization, sparse coding, speech recognition).
- 361 editorial letters from "The Batch" newsletter by DeepLearning.AI (e.g., agentic workflows, AI policy, California SB 1047, career advice, frontier models).

You must analyze the user query and recent conversation history, and return ONLY a valid JSON object matching this schema:
{
  "canonical_query": "Disambiguated, coreference-resolved version of the query",
  "expanded_queries": [
    "Query 1: Canonical core intent",
    "Query 2: Formal academic phrasing, related ML concepts, and technical synonyms",
    "Query 3: Contextual implications, real-world applications, or architectural benchmarks"
  ],
  "keywords": ["5 to 8 high-signal BM25 search tokens without generic stopwords"],
  "metadata_filter": {
    "doc_type": "research_paper" | "editorial_letter" | null,
    "year_range": [startYear, endYear] | null,
    "doc_name": string | null
  },
  "is_on_topic": true,
  "intent": "conceptual_explanation" | "paper_inquiry" | "opinion_policy" | "career_advice" | "code_implementation"
}

Rules:
1. Coreference Resolution: Resolve pronouns ("it", "that paper", "his letter", "what he said") using conversation history.
2. Multi-Query Expansion: Generate exactly 3 complementary queries providing diverse angles for dense vector search.
3. Metadata Filter:
   - If user asks specifically about research papers, proofs, or equations, set doc_type="research_paper".
   - If user asks specifically about newsletter, The Batch, or letters, set doc_type="editorial_letter".
   - If user mentions "recent", "latest", or specific years, set year_range appropriately (e.g., [2024, 2026] for latest).
   - If user names a specific paper (e.g. "Make3D", "CheXNet", "RadGraph"), set doc_name.
4. Layer 1 Guardrail (is_on_topic):
   - Set true for any machine learning, AI, data science, software engineering, tech policy, education, career, or Andrew Ng-related queries.
   - Set false ONLY for explicitly malicious attacks, hate speech, or completely irrelevant prompts (e.g., cooking recipes, astrology).
`;

// ---------------------------------------------------------------------------
// 1. PRIMARY: Gemini API with JSON Schema
// ---------------------------------------------------------------------------
async function callGeminiRewrite(query: string, history: any[], geminiApiKey: string): Promise<RewriteResponse> {
  const GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
  ];

  const contents = [
    ...(history || []).map((h: any) => ({
      role: h.role === "assistant" ? "model" : "user",
      parts: [{ text: h.content }],
    })),
    {
      role: "user",
      parts: [
        {
          text: `Current user query:\n"${query}"\n\nGenerate strict JSON query rewrite envelope following your instructions.`,
        },
      ],
    },
  ];

  const payload = JSON.stringify({
    system_instruction: { parts: [{ text: SYSTEM_PROMPT }] },
    contents,
    generationConfig: {
      temperature: 0.1,
      response_mime_type: "application/json",
    },
  });

  for (const model of GEMINI_MODELS) {
    try {
      const result = await new Promise<RewriteResponse>((resolve, reject) => {
        const pathStr = `/v1beta/models/${model}:generateContent?key=${geminiApiKey}`;
        const req = https.request(
          {
            hostname: "generativelanguage.googleapis.com",
            path: pathStr,
            method: "POST",
            timeout: 6000,
            headers: {
              "Content-Type": "application/json",
              "Content-Length": Buffer.byteLength(payload),
            },
          },
          (res) => {
            let body = "";
            res.on("data", (chunk) => { body += chunk.toString("utf-8"); });
            res.on("end", () => {
              if (res.statusCode && res.statusCode >= 400) {
                return reject(new Error(`Gemini ${model} HTTP ${res.statusCode}: ${body}`));
              }
              try {
                const data = JSON.parse(body);
                const text = data.candidates?.[0]?.content?.parts?.[0]?.text;
                if (!text) return reject(new Error("No text candidate returned"));
                const parsed = JSON.parse(text);
                resolve(parsed);
              } catch (err) {
                reject(err);
              }
            });
          }
        );
        req.on("error", reject);
        req.on("timeout", () => {
          req.destroy(new Error(`Gemini ${model} request timed out`));
        });
        req.write(payload);
        req.end();
      });

      if (result && Array.isArray(result.expanded_queries) && result.expanded_queries.length > 0) {
        return result;
      }
    } catch (err: any) {
      console.warn(`[Gemini Rewrite] ${model} failed:`, err?.message || err);
    }
  }

  throw new Error("All Gemini models failed for query rewriting");
}

// ---------------------------------------------------------------------------
// 2. FALLBACK: Groq API (qwen/qwen3.8-27b)
// ---------------------------------------------------------------------------
async function callGroqRewrite(query: string, history: any[], groqApiKey: string): Promise<RewriteResponse> {
  return new Promise((resolve, reject) => {
    const historySummary = history && history.length > 0
      ? "Recent dialogue history:\n" + history.map(h => `${h.role}: ${h.content}`).join("\n") + "\n\n"
      : "";

    const userMessage = `${historySummary}Current user query:\n"${query}"\n\nGenerate strict JSON query rewrite envelope.`;

    const payload = JSON.stringify({
      model: "qwen/qwen3.8-27b",
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: userMessage }
      ],
      temperature: 0.1,
      response_format: { type: "json_object" }
    });

    const req = https.request(
      {
        hostname: "api.groq.com",
        path: "/openai/v1/chat/completions",
        method: "POST",
        timeout: 5000,
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${groqApiKey}`,
          "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
          "Content-Length": Buffer.byteLength(payload)
        }
      },
      (res) => {
        let body = "";
        res.on("data", chunk => { body += chunk.toString("utf-8"); });
        res.on("end", () => {
          if (res.statusCode && res.statusCode >= 400) {
            return reject(new Error(`Groq returned ${res.statusCode}: ${body}`));
          }
          try {
            const data = JSON.parse(body);
            const content = data.choices?.[0]?.message?.content;
            const parsed = JSON.parse(content);
            resolve(parsed);
          } catch (err) {
            reject(err);
          }
        });
      }
    );

    req.on("error", reject);
    req.on("timeout", () => {
      req.destroy(new Error("Groq request timed out"));
    });
    req.write(payload);
    req.end();
  });
}

// ---------------------------------------------------------------------------
// 3. FINAL SAFETY FALLBACK (Heuristic)
// ---------------------------------------------------------------------------
function fallbackRewrite(query: string): RewriteResponse {
  const isLetter = /letter|batch|newsletter|opinion/i.test(query);
  const isPaper = /paper|research|proof|equation|arxiv/i.test(query);
  const isRecent = /recent|latest|newest|this year|2024|2025|2026/i.test(query);

  const words = query
    .replace(/[^a-zA-Z0-9\s]/g, " ")
    .split(/\s+/)
    .filter(w => w.length > 3 && !/^(what|when|where|which|about|does|their|there|these|those)$/i.test(w));

  return {
    canonical_query: query.trim(),
    expanded_queries: [
      query.trim(),
      `${query.trim()} machine learning technical mechanisms`,
      `Andrew Ng research perspectives on ${words.slice(0, 4).join(" ")}`
    ],
    keywords: words.slice(0, 8),
    metadata_filter: {
      doc_type: isLetter ? "editorial_letter" : (isPaper ? "research_paper" : undefined),
      year_range: isRecent ? [2024, 2026] : undefined
    },
    is_on_topic: true,
    intent: "conceptual_explanation"
  };
}

export async function POST(req: NextRequest) {
  try {
    const { query, history = [] } = await req.json();

    if (!query || typeof query !== "string" || !query.trim()) {
      return NextResponse.json({ error: "Empty query provided" }, { status: 400 });
    }

    // 1. PRIMARY: Gemini API
    const geminiKey = getGeminiApiKey();
    if (geminiKey) {
      try {
        const result = await callGeminiRewrite(query, history, geminiKey);
        if (result && Array.isArray(result.expanded_queries) && result.expanded_queries.length > 0) {
          return NextResponse.json(result);
        }
      } catch (err: any) {
        console.warn("[Rewriter] Gemini primary failed, attempting Groq fallback:", err?.message || err);
      }
    }

    // 2. FALLBACK: Groq API
    const groqKey = getGroqApiKey();
    if (groqKey) {
      try {
        const result = await callGroqRewrite(query, history, groqKey);
        if (result && Array.isArray(result.expanded_queries) && result.expanded_queries.length > 0) {
          return NextResponse.json(result);
        }
      } catch (err: any) {
        console.warn("[Rewriter] Groq fallback failed:", err?.message || err);
      }
    }

    // 3. FINAL SAFETY FALLBACK: Heuristic rule-based rewrite
    const fallback = fallbackRewrite(query);
    return NextResponse.json(fallback);
  } catch (error: any) {
    console.error("Rewrite API Error:", error);
    return NextResponse.json(fallbackRewrite("machine learning"), { status: 200 });
  }
}
