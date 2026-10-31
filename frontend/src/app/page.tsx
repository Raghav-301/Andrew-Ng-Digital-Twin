"use client";

import React, { useState } from 'react';
import { ChatView } from '@/components/ChatView';
import { VoiceModal } from '@/components/VoiceModal';
import { ChatMessage, GroundedChunk, SearchResponse, RewriteResponse } from '@/lib/types';
import { embedQuery } from '@/lib/embedder';

export default function Home() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isVoiceOpen, setIsVoiceOpen] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [streamingResponse, setStreamingResponse] = useState('');
  const [streamingCitations, setStreamingCitations] = useState<GroundedChunk[]>([]);

  const handleSendMessage = async (userText: string, isVoice: boolean = false) => {
    if (!userText.trim() || isGenerating) return;

    // 1. Append user message
    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: userText,
      isVoiceMode: isVoice,
      timestamp: Date.now(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setIsGenerating(true);
    setStreamingResponse('');
    setStreamingCitations([]);

    try {
      // 2. Call LLM Joint Query Rewriting & Multi-Query Expansion (§ 2.2)
      const historyPayload = messages.slice(-4).map((m) => ({
        role: m.role,
        content: m.content,
      }));

      let rewriteData: RewriteResponse;
      try {
        const rewriteRes = await fetch('/api/rewrite', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            query: userText,
            history: historyPayload,
          }),
        });

        if (rewriteRes.ok) {
          rewriteData = await rewriteRes.json();
        } else {
          throw new Error('Rewrite request non-ok');
        }
      } catch (err) {
        console.warn('Query rewriter fallback:', err);
        const fallbackWords = userText
          .replace(/[^a-zA-Z0-9\s]/g, '')
          .split(/\s+/)
          .filter((w) => w.length > 3)
          .slice(0, 6);
        rewriteData = {
          canonical_query: userText,
          expanded_queries: [userText],
          keywords: fallbackWords,
          metadata_filter: {},
          is_on_topic: true,
          intent: 'general',
        };
      }

      // Layer 1 Input Guardrail (§ 3.1): Reject off-topic / malicious prompt injections immediately
      if (!rewriteData.is_on_topic) {
        const offTopicText = "As Andrew Ng's AI Twin, I focus specifically on machine learning, deep learning, AI systems architecture, career advice, and AI policy. I'm unable to assist with topics outside this scope. What technical or AI concept would you like to explore?";
        setMessages((prev) => [
          ...prev,
          {
            id: `assistant-${Date.now()}`,
            role: 'assistant',
            content: offTopicText,
            citations: [],
            isVoiceMode: isVoice,
            timestamp: Date.now(),
          },
        ]);
        setIsGenerating(false);
        return;
      }

      // 3. Multi-Query In-Browser BGE Neural Embedding (Transformers.js / WebAssembly)
      const queriesToEmbed = (rewriteData.expanded_queries && rewriteData.expanded_queries.length > 0)
        ? rewriteData.expanded_queries.slice(0, 3)
        : [rewriteData.canonical_query || userText];

      const embeddedVectors = await Promise.all(
        queriesToEmbed.map(async (q) => {
          try {
            return await embedQuery(q);
          } catch {
            return null;
          }
        })
      );
      const validVectors = embeddedVectors.filter((v): v is number[] => Array.isArray(v) && v.length > 0);

      // 4. Query Secure Vercel Search Proxy (/api/search) with Multi-Query Vectors, BM25 Keywords, and Metadata Filters
      const searchRes = await fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: rewriteData.canonical_query || userText,
          vectors: validVectors,
          keywords: rewriteData.keywords || [],
          metadata_filter: rewriteData.metadata_filter,
          limit: 10,
        }),
      });

      if (!searchRes.ok) {
        throw new Error(`Search failed with status ${searchRes.status}`);
      }

      const searchData: SearchResponse = await searchRes.json();
      const chunks = searchData.chunks || [];
      setStreamingCitations(chunks);

      // 5. Layer 2 Guardrail: Check Confidence Cutoff (0.50 threshold)
      if (searchData.insufficient_grounding || chunks.length === 0) {
        const honestGapText = `Based on my published research papers and editorial letters in The Batch, I haven't written about or documented that specific topic in detail.\n\nRather than speculate, I want to be transparent about what my published work covers. However, if you'd like to explore the foundational machine learning concepts behind it, I'd be happy to share my intuition on that!`;
        
        setMessages((prev) => [
          ...prev,
          {
            id: `assistant-${Date.now()}`,
            role: 'assistant',
            content: honestGapText,
            citations: [],
            isVoiceMode: isVoice,
            timestamp: Date.now(),
          },
        ]);
        setIsGenerating(false);
        return;
      }

      // 6. Call Streaming Gemini API with Grounded Context Envelope
      const chatRes = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: rewriteData.canonical_query || userText,
          retrievedChunks: chunks,
          history: historyPayload,
          mode: isVoice ? 'voice' : 'text',
        }),
      });

      if (!chatRes.ok || !chatRes.body) {
        throw new Error('Failed to start chat streaming generation');
      }

      const reader = chatRes.body.getReader();
      const decoder = new TextDecoder();
      let fullText = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        const chunkText = decoder.decode(value, { stream: true });
        fullText += chunkText;
        setStreamingResponse(fullText);
      }

      // 6. Save completed assistant turn
      setMessages((prev) => [
        ...prev,
        {
          id: `assistant-${Date.now()}`,
          role: 'assistant',
          content: fullText,
          citations: chunks,
          isVoiceMode: isVoice,
          timestamp: Date.now(),
        },
      ]);
    } catch (err: any) {
      console.error('Conversation Error:', err);
      setMessages((prev) => [
        ...prev,
        {
          id: `assistant-${Date.now()}`,
          role: 'assistant',
          content: `I ran into an issue connecting to my retrieval knowledge base: ${err.message}. Let's try again!`,
          isVoiceMode: isVoice,
          timestamp: Date.now(),
        },
      ]);
    } finally {
      setIsGenerating(false);
      setStreamingResponse('');
    }
  };

  return (
    <main className="min-h-screen bg-[#0a0f1d] relative">
      <ChatView
        onOpenVoiceModal={() => setIsVoiceOpen(true)}
        messages={messages}
        onSendMessage={handleSendMessage}
        isGenerating={isGenerating}
        streamingResponse={streamingResponse}
        streamingCitations={streamingCitations}
      />

      <VoiceModal
        isOpen={isVoiceOpen}
        onClose={() => setIsVoiceOpen(false)}
        onSendMessage={handleSendMessage}
        isGenerating={isGenerating}
        currentResponse={streamingResponse}
        citations={streamingCitations}
      />
    </main>
  );
}

