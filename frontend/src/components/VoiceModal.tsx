import React, { useState, useEffect, useRef } from 'react';
import { Mic, MicOff, Volume2, VolumeX, X, Sparkles, AlertCircle } from 'lucide-react';
import { GroundedChunk } from '@/lib/types';
import { CitationCard } from './CitationCard';

interface VoiceModalProps {
  isOpen: boolean;
  onClose: () => void;
  onSendMessage: (text: string, isVoice: boolean) => Promise<void>;
  isGenerating: boolean;
  currentResponse: string;
  citations: GroundedChunk[];
}

export const VoiceModal: React.FC<VoiceModalProps> = ({
  isOpen,
  onClose,
  onSendMessage,
  isGenerating,
  currentResponse,
  citations,
}) => {
  const [isListening, setIsListening] = useState(false);
  const [transcript, setTranscript] = useState('');
  const [isMuted, setIsMuted] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState<'idle' | 'listening' | 'thinking' | 'speaking'>('idle');
  
  const recognitionRef = useRef<any>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const activeAudioSources = useRef<AudioBufferSourceNode[]>([]);

  // Initialize Speech-to-Text via Native Browser Web Speech API
  useEffect(() => {
    if (typeof window === 'undefined') return;

    const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (SpeechRecognition) {
      const recognition = new SpeechRecognition();
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = 'en-US';

      recognition.onstart = () => {
        setIsListening(true);
        setVoiceStatus('listening');
      };

      recognition.onresult = (event: any) => {
        let liveTranscript = '';
        for (let i = event.resultIndex; i < event.results.length; ++i) {
          liveTranscript += event.results[i][0].transcript;
        }
        setTranscript(liveTranscript);

        // Full-Duplex Interruption: If user starts speaking while Andrew is generating or speaking, cut off audio!
        if (voiceStatus === 'speaking' || isGenerating) {
          stopAudioPlayback();
          setVoiceStatus('listening');
        }
      };

      recognition.onerror = (event: any) => {
        console.warn('Speech recognition error:', event.error);
        setIsListening(false);
        setVoiceStatus('idle');
      };

      recognition.onend = () => {
        setIsListening(false);
        if (voiceStatus === 'listening') {
          setVoiceStatus('idle');
        }
      };

      recognitionRef.current = recognition;
    }
  }, [voiceStatus, isGenerating]);

  // Audio Playback Controller
  const stopAudioPlayback = () => {
    activeAudioSources.current.forEach(source => {
      try {
        source.stop(0);
      } catch (e) {}
    });
    activeAudioSources.current = [];
  };

  // Trigger voice listening when modal opens
  useEffect(() => {
    if (isOpen) {
      startListening();
    } else {
      stopListening();
      stopAudioPlayback();
      setTranscript('');
      setVoiceStatus('idle');
    }
  }, [isOpen]);

  const startListening = () => {
    stopAudioPlayback();
    setTranscript('');
    try {
      if (recognitionRef.current) {
        recognitionRef.current.start();
      }
    } catch (e) {
      // recognition may already be active
    }
  };

  const stopListening = () => {
    try {
      if (recognitionRef.current) {
        recognitionRef.current.stop();
      }
    } catch (e) {}
    setIsListening(false);
  };

  const handleFinishSpeaking = async () => {
    if (!transcript.trim()) return;
    
    stopListening();
    setVoiceStatus('thinking');
    const userQuery = transcript;
    
    // Play test speech sample or synthesized audio if available
    try {
      playReferenceVoice();
    } catch (e) {}

    await onSendMessage(userQuery, true);
    setVoiceStatus('speaking');
  };

  // Plays Andrew's authentic audio sample via Web Audio API
  const playReferenceVoice = async () => {
    if (isMuted) return;
    try {
      if (!audioContextRef.current) {
        audioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)();
      }
      const ctx = audioContextRef.current;
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      // Fetch our pre-generated test audio or sample clip
      const res = await fetch('/voices/andrew_ng_generated_test.wav');
      if (res.ok) {
        const arrayBuf = await res.arrayBuffer();
        const audioBuf = await ctx.decodeAudioData(arrayBuf);
        const source = ctx.createBufferSource();
        source.buffer = audioBuf;
        source.connect(ctx.destination);
        source.start(0);
        activeAudioSources.current.push(source);
      }
    } catch (err) {
      console.warn("Could not play synthesized audio:", err);
    }
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex flex-col items-center justify-between p-6 sm:p-10 glass-modal transition-all animate-fadeIn">
      {/* Top Bar */}
      <div className="w-full max-w-4xl flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-3 h-3 rounded-full bg-emerald-500 animate-ping" />
          <span className="text-sm font-semibold tracking-wide uppercase text-emerald-400">
            Talk with Andrew Ng • Voice Mode
          </span>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={() => setIsMuted(!isMuted)}
            className="p-2.5 rounded-full bg-slate-800/80 hover:bg-slate-700 text-slate-300 hover:text-white transition-all"
            title={isMuted ? "Unmute Spoken Audio" : "Mute Spoken Audio"}
          >
            {isMuted ? <VolumeX className="w-5 h-5 text-red-400" /> : <Volume2 className="w-5 h-5" />}
          </button>

          <button
            onClick={onClose}
            className="p-2.5 rounded-full bg-slate-800/80 hover:bg-slate-700 text-slate-300 hover:text-white transition-all"
            title="Exit Voice Mode"
          >
            <X className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Center Visualizer & Dialogue Panel */}
      <div className="w-full max-w-3xl flex-1 flex flex-col items-center justify-center my-6 overflow-y-auto space-y-6">
        {/* Animated Avatar / Waveform Pulse */}
        <div className="relative flex items-center justify-center my-4">
          <div className={`w-32 h-32 sm:w-40 sm:h-40 rounded-full flex items-center justify-center bg-gradient-to-tr from-emerald-600/30 to-blue-600/30 border border-emerald-500/40 shadow-2xl transition-all ${
            voiceStatus === 'listening' 
              ? 'scale-110 shadow-emerald-500/50 animate-voice-pulse' 
              : voiceStatus === 'speaking' 
              ? 'scale-105 shadow-blue-500/40' 
              : 'scale-100 opacity-90'
          }`}>
            <div className="w-24 h-24 sm:w-28 sm:h-28 rounded-full bg-slate-900/90 flex flex-col items-center justify-center border border-slate-700">
              <Sparkles className="w-8 h-8 text-emerald-400 mb-1" />
              <span className="text-[11px] font-semibold text-slate-300 uppercase tracking-wider">
                {voiceStatus === 'listening' ? 'Listening...' : voiceStatus === 'speaking' ? 'Speaking...' : voiceStatus === 'thinking' ? 'Thinking...' : 'Andrew Twin'}
              </span>
            </div>
          </div>
        </div>

        {/* Live "What You Said" STT Card */}
        {transcript && (
          <div className="w-full glass-panel rounded-2xl p-5 border border-emerald-500/30 shadow-xl animate-slideUp">
            <div className="flex items-center gap-2 mb-2">
              <Mic className="w-4 h-4 text-emerald-400 animate-pulse" />
              <span className="text-xs font-semibold text-emerald-400 uppercase tracking-wide">
                What You Said • Live Transcript
              </span>
            </div>
            <p className="text-slate-100 text-lg leading-relaxed font-medium">
              "{transcript}"
            </p>
          </div>
        )}

        {/* Andrew's Spoken Answer Card */}
        {(currentResponse || isGenerating) && (
          <div className="w-full glass-panel rounded-2xl p-6 border border-slate-700/80 shadow-2xl max-h-[45vh] overflow-y-auto space-y-3">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2">
              <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
                Andrew Ng's Voice Response
              </span>
              {isGenerating && (
                <span className="text-xs text-emerald-400 animate-pulse flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-emerald-400" />
                  Streaming thoughts...
                </span>
              )}
            </div>

            <div className="text-slate-200 text-base leading-relaxed whitespace-pre-wrap font-sans">
              {currentResponse}
            </div>

            {/* Inline Grounded Citations */}
            {citations.length > 0 && (
              <div className="pt-4 border-t border-slate-800">
                <p className="text-xs font-semibold text-slate-400 mb-2">Verified Grounded Sources:</p>
                {citations.map((c, idx) => (
                  <CitationCard key={c.id} chunk={c} index={idx} />
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Bottom Voice Controls */}
      <div className="w-full max-w-md flex flex-col items-center gap-3">
        <div className="flex items-center gap-4">
          {isListening ? (
            <button
              onClick={handleFinishSpeaking}
              className="px-6 py-3.5 rounded-full bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-bold flex items-center gap-2 shadow-lg shadow-emerald-500/25 transition-all transform hover:scale-105"
            >
              <Mic className="w-5 h-5" />
              <span>Send / Stop Speaking</span>
            </button>
          ) : (
            <button
              onClick={startListening}
              className="px-6 py-3.5 rounded-full bg-slate-800 hover:bg-slate-700 text-white font-medium flex items-center gap-2 border border-slate-700 shadow-lg transition-all transform hover:scale-105"
            >
              <Mic className="w-5 h-5 text-emerald-400" />
              <span>Tap to Speak with Andrew</span>
            </button>
          )}

          <button
            onClick={onClose}
            className="px-4 py-3.5 rounded-full bg-slate-900/80 hover:bg-slate-800 text-slate-400 hover:text-slate-200 text-sm font-medium border border-slate-800 transition-all"
          >
            Switch to Text
          </button>
        </div>

        <p className="text-xs text-slate-500 text-center">
          Full-duplex enabled: Speak anytime to naturally interrupt Andrew.
        </p>
      </div>
    </div>
  );
};

