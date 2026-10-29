"use client";

import React, { useState } from 'react';
import { ChatView } from '@/components/ChatView';
import { VoiceModal } from '@/components/VoiceModal';
import { ChatMessage, GroundedChunk, SearchResponse } from '@/lib/types';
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
      // 2. Client-side In-Browser BGE Neural Embedding (Pathway B: Transformers.js / WebAssembly)
      const queryVector = await embedQuery(userText);

      // Extract basic keywords for lexical Route B
      const keywords = userText
        .replace(/[^a-zA-Z0-9\s]/g, '')
        .split(/\s+/)
        .filter((w) => w.length > 3)
        .slice(0, 6);

      // 3. Query Secure Vercel Search Proxy (/api/search)
      const searchRes = await fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: userText,
          vectors: queryVector ? [queryVector] : [],
          keywords: keywords,
          limit: 5,
        }),
      });

      if (!searchRes.ok) {
        throw new Error(`Search failed with status ${searchRes.status}`);
      }

      const searchData: SearchResponse = await searchRes.json();
      const chunks = searchData.chunks || [];
      setStreamingCitations(chunks);

      // 4. Layer 2 Guardrail: Check Confidence Cutoff (0.50 threshold)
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

      // 5. Call Streaming Gemini API with Grounded Context Envelope
      const historyPayload = messages.slice(-4).map((m) => ({
        role: m.role,
        content: m.content,
      }));

      const chatRes = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: userText,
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

