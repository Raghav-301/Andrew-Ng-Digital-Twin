import { NextRequest } from "next/server";
import https from "https";
import fs from "fs";
import path from "path";
import { buildSystemPromptEnvelope } from "@/lib/persona";
import { GroundedChunk } from "@/lib/types";

export const dynamic = "force-dynamic";

function getGeminiApiKey(): string {
  try {
    const envPath = path.resolve(process.cwd(), ".env.local");
    if (fs.existsSync(envPath)) {
      const content = fs.readFileSync(envPath, "utf-8");
      const match = content.match(/GEMINI_API_KEY=([^\r\n]+)/);
      if (match && match[1].trim()) {
        return match[1].trim();
      }
    }
  } catch {
    // Fall back to process.env
  }
  return (process.env.GEMINI_API_KEY || "").trim();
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

export async function POST(req: NextRequest) {
  try {
    const { query, retrievedChunks = [], history = [] } = await req.json();

    if (!query) {
      return new Response(JSON.stringify({ error: "Missing query" }), { status: 400 });
    }

    const apiKey = getGeminiApiKey();
    if (!apiKey) {
      return new Response(JSON.stringify({ error: "GEMINI_API_KEY is not configured" }), { status: 500 });
    }

    // Build the Andrew Ng persona prompt envelope according to Section 8 of spec
    const systemInstruction = buildSystemPromptEnvelope(
      retrievedChunks as GroundedChunk[],
      history
    );

    const modelName = process.env.GEMINI_MODEL || "gemini-3-flash-preview";
    const apiPath = `/v1beta/models/${modelName}:streamGenerateContent?alt=sse&key=${apiKey}`;

    const requestPayload = JSON.stringify({
      system_instruction: {
        parts: [{ text: systemInstruction }],
      },
      contents: [
        ...history.map((h: any) => ({
          role: h.role === "assistant" ? "model" : "user",
          parts: [{ text: h.content }],
        })),
        {
          role: "user",
          parts: [{ text: query }],
        },
      ],
      generationConfig: {
        temperature: 0.3,
        topP: 0.85,
        maxOutputTokens: 2048,
      },
    });

    const encoder = new TextEncoder();

    const candidateModels = [
      modelName,
      "gemini-3-flash-preview",
      "gemini-3.1-pro-preview",
    ].filter((v, i, a) => a.indexOf(v) === i);

    const stream = new ReadableStream({
      async start(controller) {
        let succeeded = false;
        for (const m of candidateModels) {
          const callPath = `/v1beta/models/${m}:streamGenerateContent?alt=sse&key=${apiKey}`;
          try {
            await callGeminiStream(callPath, requestPayload, (text) => {
              controller.enqueue(encoder.encode(text));
            });
            succeeded = true;
            break;
          } catch (err: any) {
            console.warn(`Model ${m} stream attempt failed:`, err.message);
          }
        }
        if (!succeeded) {
          controller.enqueue(
            encoder.encode(`\n[Service Notice: AI generation temporarily unavailable due to upstream rate limits.]`)
          );
        }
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
