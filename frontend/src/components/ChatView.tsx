import React, { useState, useRef, useEffect } from 'react';
import { Send, Mic, Sparkles, BookOpen, Layers, ShieldCheck } from 'lucide-react';
import { ChatMessage, GroundedChunk, SearchResponse } from '@/lib/types';
import { CitationCard } from './CitationCard';
import { embedQuery } from '@/lib/embedder';

interface ChatViewProps {
  onOpenVoiceModal: () => void;
  messages: ChatMessage[];
  onSendMessage: (text: string, isVoice: boolean) => Promise<void>;
  isGenerating: boolean;
  streamingResponse: string;
  streamingCitations: GroundedChunk[];
}

const EXAMPLE_PROMPTS = [
  "What is Andrew's critique of California SB 1047 in The Batch?",
  "Explain the Make3D single-image depth learning algorithm and relative error.",
  "What are the 4 agentic design patterns Andrew outlined in his letters?",
  "How did CheXNet achieve radiologist-level pneumonia detection?",
];

export const ChatView: React.FC<ChatViewProps> = ({
  onOpenVoiceModal,
  messages,
  onSendMessage,
  isGenerating,
  streamingResponse,
  streamingCitations,
}) => {
  const [inputText, setInputText] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, streamingResponse]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputText.trim() || isGenerating) return;
    const text = inputText;
    setInputText('');
    onSendMessage(text, false);
  };

  const handleExampleClick = (prompt: string) => {
    if (isGenerating) return;
    onSendMessage(prompt, false);
  };

  return (
    <div className="flex flex-col h-screen max-w-5xl mx-auto px-4 py-6">
      {/* Top App Header */}
      <header className="glass-panel rounded-2xl px-6 py-4 flex items-center justify-between shadow-xl mb-4 border border-slate-800">
        <div className="flex items-center gap-3.5">
          <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-emerald-500 to-teal-700 flex items-center justify-center shadow-lg shadow-emerald-500/20 font-bold text-lg text-slate-950">
            AN
          </div>
          <div>
            <h1 className="text-base sm:text-lg font-bold text-slate-100 flex items-center gap-2">
              Andrew Ng Digital Twin
              <span className="text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
                AI Twin
              </span>
            </h1>
            <p className="text-xs text-slate-400 flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-emerald-400 inline-block animate-pulse" />
              8,420 Indexed Multimodal Vectors • Qdrant Cloud
            </p>
          </div>
        </div>

        {/* Talk with Andrew Voice Button */}
        <button
          onClick={onOpenVoiceModal}
          className="px-4 py-2.5 rounded-xl bg-emerald-500/10 hover:bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 font-semibold text-xs sm:text-sm flex items-center gap-2 transition-all hover:scale-105 shadow-lg shadow-emerald-500/10"
        >
          <Mic className="w-4 h-4 text-emerald-400" />
          <span className="hidden sm:inline">Talk with Andrew (Voice)</span>
          <span className="sm:hidden">Voice</span>
        </button>
      </header>

      {/* Message Feed */}
      <div className="flex-1 overflow-y-auto space-y-5 pr-2 py-2">
        {messages.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center p-6 space-y-6">
            <div className="w-16 h-16 rounded-2xl bg-slate-800/80 border border-slate-700 flex items-center justify-center shadow-2xl">
              <Sparkles className="w-8 h-8 text-emerald-400" />
            </div>

            <div className="max-w-md space-y-2">
              <h2 className="text-2xl font-bold text-slate-100">
                Welcome to Andrew Ng's AI Twin
              </h2>
              <p className="text-sm text-slate-400 leading-relaxed">
                Grounded in all 263 published research papers and 361 editorial letters from <em>The Batch</em>. Ask any technical machine learning, research, or career question.
              </p>
            </div>

            {/* Quick Suggestions */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 max-w-2xl w-full pt-2">
              {EXAMPLE_PROMPTS.map((prompt, idx) => (
                <button
                  key={idx}
                  onClick={() => handleExampleClick(prompt)}
                  className="glass-panel text-left p-3.5 rounded-xl border border-slate-800 hover:border-emerald-500/40 text-xs text-slate-300 hover:text-white transition-all group hover:bg-slate-800/50"
                >
                  <span className="font-medium group-hover:text-emerald-400 transition-colors">
                    "{prompt}"
                  </span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex flex-col ${
                msg.role === 'user' ? 'items-end' : 'items-start'
              }`}
            >
              <div className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider mb-1 px-1">
                {msg.role === 'user' ? 'You' : 'Andrew Ng'}
              </div>

              <div
                className={`max-w-3xl rounded-2xl p-5 shadow-lg ${
                  msg.role === 'user'
                    ? 'bg-emerald-600 text-white rounded-br-none'
                    : 'glass-panel text-slate-200 rounded-bl-none border border-slate-800'
                }`}
              >
                <div className="text-sm sm:text-base leading-relaxed whitespace-pre-wrap font-sans">
                  {msg.content}
                </div>

                {/* Grounded Citation Cards */}
                {msg.citations && msg.citations.length > 0 && (
                  <div className="mt-4 pt-3 border-t border-slate-800">
                    <p className="text-xs font-semibold text-slate-400 mb-2 flex items-center gap-1.5">
                      <BookOpen className="w-3.5 h-3.5 text-emerald-400" />
                      Verified Grounded Sources:
                    </p>
                    {msg.citations.map((c, idx) => (
                      <CitationCard key={c.id} chunk={c} index={idx} />
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))
        )}

        {/* Streaming Assistant Response */}
        {isGenerating && streamingResponse && (
          <div className="flex flex-col items-start animate-fadeIn">
            <div className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider mb-1 px-1 flex items-center gap-2">
              <span>Andrew Ng</span>
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping" />
            </div>

            <div className="max-w-3xl rounded-2xl p-5 shadow-lg glass-panel text-slate-200 rounded-bl-none border border-slate-800">
              <div className="text-sm sm:text-base leading-relaxed whitespace-pre-wrap font-sans">
                {streamingResponse}
              </div>

              {streamingCitations.length > 0 && (
                <div className="mt-4 pt-3 border-t border-slate-800">
                  <p className="text-xs font-semibold text-slate-400 mb-2 flex items-center gap-1.5">
                    <BookOpen className="w-3.5 h-3.5 text-emerald-400" />
                    Verified Grounded Sources:
                  </p>
                  {streamingCitations.map((c, idx) => (
                    <CitationCard key={c.id} chunk={c} index={idx} />
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Dual-Modal Input Bar */}
      <footer className="pt-3">
        <form
          onSubmit={handleSubmit}
          className="glass-input rounded-2xl p-2 sm:p-2.5 flex items-center gap-2 shadow-2xl border border-slate-700/80"
        >
          {/* Voice Mode Mic Shortcut */}
          <button
            type="button"
            onClick={onOpenVoiceModal}
            className="p-3 rounded-xl bg-slate-800/80 hover:bg-emerald-500/20 text-slate-300 hover:text-emerald-400 transition-all border border-slate-700/60"
            title="Open Immersive Voice Mode"
          >
            <Mic className="w-5 h-5 text-emerald-400" />
          </button>

          <input
            type="text"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Ask Andrew about Make3D, CheXNet, SB 1047, agentic workflows..."
            className="flex-1 bg-transparent px-3 py-2 text-sm sm:text-base text-slate-100 placeholder:text-slate-500 focus:outline-none"
            disabled={isGenerating}
          />

          <button
            type="submit"
            disabled={!inputText.trim() || isGenerating}
            className="p-3 rounded-xl bg-emerald-500 hover:bg-emerald-600 disabled:opacity-40 disabled:hover:bg-emerald-500 text-slate-950 font-bold transition-all shadow-md"
            title="Send Message"
          >
            <Send className="w-5 h-5" />
          </button>
        </form>

        <p className="text-[11px] text-slate-500 text-center mt-2">
          Strictly grounded in Andrew Ng's public papers and <em>The Batch</em>. In-Browser WASM Neural Embedding ($0 API cost).
        </p>
      </footer>
    </div>
  );
};

