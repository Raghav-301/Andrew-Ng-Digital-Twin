import { NextRequest } from "next/server";
import https from "https";
import fs from "fs";
import path from "path";
import { buildSystemPromptEnvelope } from "@/lib/persona";
import { GroundedChunk } from "@/lib/types";

export const dynamic = "force-dynamic";

// ---------------------------------------------------------------------------
// Helpers: read keys from .env.local (dev) or process.env (Vercel)
// ---------------------------------------------------------------------------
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

function callGeminiStream(
  path: string,
  payload: string,
  onChunk: (text: string) => void
): Promise<void> {
  return new Promise((resolve, reject) => {
    let buffer = "";
    const req = https.request(
      {
        hostname: "generativelanguage.googleapis.com",
        path: path,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(payload),
        },
      },
      (res) => {
        if (res.statusCode && res.statusCode >= 400) {
          let errBody = "";
          res.on("data", (c) => { errBody += c.toString(); });
          res.on("end", () => {
            const err = new Error(`Gemini API returned ${res.statusCode}: ${errBody}`);
            (err as any).statusCode = res.statusCode;
            reject(err);
          });
          return;
        }

        res.on("data", (chunk) => {
          buffer += chunk.toString("utf-8");
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const line of lines) {
            const trimmed = line.trim();
            if (trimmed.startsWith("data: ")) {
              try {
                const data = JSON.parse(trimmed.slice(6));
                const textPart = data.candidates?.[0]?.content?.parts?.[0]?.text;
                if (textPart) {
                  onChunk(textPart);
                }
              } catch {
                // Ignore parse errors on SSE markers
              }
            }
          }
        });

        res.on("end", () => {
          resolve();
        });
      }
    );

    req.on("error", (err) => {
      reject(err);
    });

    req.write(payload);
    req.end();
  });
}

// ---------------------------------------------------------------------------
// Groq fallback: OpenAI-compatible streaming chat
// ---------------------------------------------------------------------------
async function callGroqStream(
  systemInstruction: string,
  history: { role: string; content: string }[],
  query: string,
  groqApiKey: string,
  onChunk: (text: string) => void
): Promise<void> {
  return new Promise((resolve, reject) => {
    const messages = [
      { role: "system", content: systemInstruction },
      ...history.map((h) => ({
        role: h.role === "assistant" ? "assistant" : "user",
        content: h.content,
      })),
      { role: "user", content: query },
    ];

    const payload = JSON.stringify({
      model: "qwen/qwen3.8-27b",   // best confirmed available on this Groq key (131K ctx)
      messages,
      temperature: 0.3,
      max_tokens: 2048,
      stream: true,
    });

    let buffer = "";
    const req = https.request(
      {
        hostname: "api.groq.com",
        path: "/openai/v1/chat/completions",
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${groqApiKey}`,
          "Content-Length": Buffer.byteLength(payload),
        },
      },
      (res) => {
        if (res.statusCode && res.statusCode >= 400) {
          let errBody = "";
          res.on("data", (c) => { errBody += c.toString(); });
          res.on("end", () => reject(new Error(`Groq API ${res.statusCode}: ${errBody}`)));
          return;
        }
        res.on("data", (chunk) => {
          buffer += chunk.toString("utf-8");
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";
          for (const line of lines) {
            const trimmed = line.trim();
            if (trimmed === "data: [DONE]") continue;
            if (trimmed.startsWith("data: ")) {
              try {
                const data = JSON.parse(trimmed.slice(6));
                const text = data.choices?.[0]?.delta?.content;
                if (text) onChunk(text);
              } catch {}
            }
          }
        });
        res.on("end", () => resolve());
      }
    );
    req.on("error", reject);
    req.write(payload);
    req.end();
  });
}

// ---------------------------------------------------------------------------
// POST handler
// ---------------------------------------------------------------------------
export async function POST(req: NextRequest) {
  try {
    const { query, retrievedChunks = [], history = [] } = await req.json();

    if (!query) {
      return new Response(JSON.stringify({ error: "Missing query" }), { status: 400 });
    }

    // Build the Andrew Ng persona prompt envelope
    const systemInstruction = buildSystemPromptEnvelope(
      retrievedChunks as GroundedChunk[],
      history
    );

    const encoder = new TextEncoder();

    // ------------------------------------------------------------------
    // Priority 1: Gemini — ordered by quality, confirmed live via API test
    //   gemini-3.6-flash  ✅ best available (1M ctx, 66K out, thinking)
    //   gemini-3.5-flash  ✅ confirmed working fallback
    //   gemini-3.5-flash-lite  ✅ lighter fallback
    //   gemini-3.1-flash-lite  ✅ last resort Gemini
    // ------------------------------------------------------------------
    const geminiKey = getGeminiApiKey();
    const GEMINI_MODELS = [
      process.env.GEMINI_MODEL,        // override via env if set
      "gemini-3.6-flash",              // best confirmed working (1M ctx)
      "gemini-3.5-flash",              // fallback
      "gemini-3.5-flash-lite",         // lighter fallback
      "gemini-3.1-flash-lite",         // last resort Gemini
    ].filter(Boolean) as string[];
    // deduplicate while preserving order
    const geminiModels = GEMINI_MODELS.filter((v, i, a) => a.indexOf(v) === i);

    const geminiPayload = JSON.stringify({
      system_instruction: { parts: [{ text: systemInstruction }] },
      contents: [
        ...history.map((h: any) => ({
          role: h.role === "assistant" ? "model" : "user",
          parts: [{ text: h.content }],
        })),
        { role: "user", parts: [{ text: query }] },
      ],
      generationConfig: {
        temperature: 0.3,
        topP: 0.85,
        maxOutputTokens: 2048,
      },
    });

    const stream = new ReadableStream({
      async start(controller) {
        const enqueue = (text: string) =>
          controller.enqueue(encoder.encode(text));

        // --- Try Gemini models ---
        if (geminiKey) {
          for (const model of geminiModels) {
            const apiPath = `/v1beta/models/${model}:streamGenerateContent?alt=sse&key=${geminiKey}`;
            try {
              await callGeminiStream(apiPath, geminiPayload, enqueue);
              controller.close();
              return; // success — done
            } catch (err: any) {
              console.warn(`Gemini model "${model}" failed:`, err.message);
            }
          }
        } else {
          console.warn("GEMINI_API_KEY not set — skipping Gemini, trying Groq.");
        }

        // --- Fallback: Groq (llama-3.3-70b-versatile) ---
        const groqKey = getGroqApiKey();
        if (groqKey) {
          try {
            console.log("Falling back to Groq qwen3.8-27b (131K ctx)...");
            await callGroqStream(systemInstruction, history, query, groqKey, enqueue);
            controller.close();
            return;
          } catch (err: any) {
            console.error("Groq fallback also failed:", err.message);
          }
        } else {
          console.warn("GROQ_API_KEY not set — no fallback available.");
        }

        // --- Both failed ---
        enqueue(
          "\n\nI'm sorry — I'm having trouble connecting to my AI generation service right now. " +
          "Both Gemini and the backup service are temporarily unavailable. Please try again in a moment!"
        );
        controller.close();
      },
    });

    return new Response(stream, {
      headers: {
        "Content-Type": "text/plain; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
      },
    });
  } catch (error: any) {
    console.error("Chat API Route Error:", error);
    return new Response(JSON.stringify({ error: error.message }), {
      status: 500,
      headers: { "Content-Type": "application/json" },
    });
  }
}
