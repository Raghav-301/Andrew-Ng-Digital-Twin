# Andrew Ng Digital Twin - Frontend Architecture & UI Specification

## 1. Overview & Purpose
This document defines the frontend architecture, interactive user interface components, and real-time streaming contracts for the **Andrew Ng Digital Twin** conversational application.

It serves as the dedicated design and implementation reference for all client-side integrations (voice input, real-time audio playback, dynamic citations, interactive artifacts, and smooth UX transitions).

---

## 2. Technology Stack & Design System (Pathway B Architecture)

* **Core Framework & Deployment**: **Next.js (App Router) / React** deployed natively on **Vercel** (Vercel Edge & Serverless Infrastructure).
* **In-Browser Neural Embedding**: **Transformers.js (`@huggingface/transformers`)** running `Xenova/bge-base-en-v1.5` (INT8 ONNX ~110 MB) via **WebAssembly (WASM) / WebGPU** directly on client hardware (~30–50ms latency, $0 server cost).
* **In-Browser Voice Synthesis**: **Kyutai Pocket TTS (`pocket-tts`)** running via **`onnxruntime-web` / WebAssembly** on client device CPU (~150–200ms latency to first audio chunk, $0 server cost).
* **Pre-Computed Voice Conditioning State**: Pre-computed Few-Shot Voice State (`/voices/andrew_ng_voice.safetensors`, generated from 51.5s of Stanford CS229 audio) loaded instantly in $< 1\text{ ms}$, eliminating client audio encoding delays.
* **Zero Rate Limits & Unlimited Voice**: Because query embedding (Transformers.js) and voice synthesis (Pocket TTS) execute directly on the user's CPU, there are zero Hugging Face API keys/tokens required, zero cloud speech API costs, and no artificial session duration caps or rate limits.
* **Persistent Model Cache**: Browser **CacheStorage & IndexedDB** (weights downloaded once on initial visit; subsequent page loads are instant with 0 network bytes).
* **Audio Playback Engine**: Native Browser **Web Audio API (`AudioContext`)** with `AudioWorklet` and gapless scheduled buffer queue (24kHz PCM/WAV).
* **Speech-to-Text**: Native Browser **Web Speech API (`webkitSpeechRecognition`)** ($0 cost, unlimited client-side streaming).
* **Secure Search Proxy**: Next.js Serverless Route (`POST /api/search`) holding private `QDRANT_API_KEY` on the Vercel server.
* **Styling & Visual Design**: Tailwind CSS with Glassmorphism tokens (`backdrop-filter: blur(24px)` for immersive voice mode).

---

## 3. User Entry Experience, Modes & Conversational Flow

When a user arrives at the Andrew Ng Digital Twin application, they are greeted with an intuitive choice between two distinct interaction experiences:

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              ANDREW NG DIGITAL TWIN                                    │
│                 "Welcome! How would you like to explore today?"                        │
│                                                                                        │
│        ┌───────────────────────────────┐     ┌───────────────────────────────┐         │
│        │        💬 TEXT CHAT           │     │     🎙️ TALK WITH ANDREW       │         │
│        │  Interactive text dialogue    │     │  Immersive voice conversation │         │
│        │  • Output: Text Only          │     │  • Output: Text + Spoken Voice│         │
│        └───────────────────────────────┘     └───────────────────────────────┘         │
│                                                                                        │
│  [ 🎙️ Mic Icon ]   Ask Andrew about his research papers, The Batch, or ML...    [ ➤ ]  │
│     (Voice Mode)                                                                (Send) │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Interaction Modes & Output Routing Contract

| Feature / Dimension | Mode 1: Text Chat (`💬`) | Mode 2: Voice Conversation (`🎙️`) |
| :--- | :--- | :--- |
| **User Entry Point** | Types into the text input bar and hits `Enter` / `➤`. | Taps the prominent **Mic** button in the input bar or hero card. |
| **UI Presentation** | Standard clean conversational chat interface. | **Immersive Screen with Full Background Blur** (`backdrop-filter: blur(24px)`). |
| **Input Feedback** | Formatted written text in the user message bubble. | **"What You Said" Card**: Live STT transcript showing the exact input query in real time. |
| **Query Rewriting & Embedding** | **Active**: Coreference resolution, in-browser BGE embedding (~35ms), BM25 extraction, and 0.7/0.3 Weighted RRF. | **Active**: Identical joint query rewriting, in-browser BGE embedding (~35ms), BM25 extraction, and 0.7/0.3 Weighted RRF. |
| **Output Type** | **TEXT OUTPUT ONLY**. Fast streaming Markdown with citations. **Zero audio generated or played**. | **DUAL OUTPUT**: Real-time **Streaming Text** + **Synchronized Spoken Voice Playback**. |
| **Audio Delivery Timing** | None (Silent). | **Progressive Latency Pipelining**: Text renders **first**; Voice begins playing Sentence 1 in **$<200$ms** via in-browser Kyutai Pocket TTS. |

---

### 3.2 Dual-Modal Input Bar Component Architecture

#### A. Written Query Input (Text Chat Mode)
* **Behavior**: When the user types and sends a query:
  * In-browser Transformers.js embeds the query into a 768-dim float vector locally (~35ms).
  * Dispatches vector and keywords to the secure Vercel search proxy (`POST /api/search`).
  * Proxy queries Qdrant Cloud with 0.7 semantic / 0.3 keyword Weighted RRF.
  * **Strict Text-Only Output**: Gemini streams markdown tokens directly to the chat window. **No TTS requests are dispatched**, preserving compute and providing an instant, silent reading experience.
* **Keyboard Interactions**:
  * `Enter`: Submits text query immediately.
  * `Shift + Enter`: Inserts a newline for multi-line queries.
* **Send Button (`➤`)**: Highlights when text is present; disabled during active response generation.

#### B. Voice Conversation Trigger (Interactive Mic Button)
* **Behavior**: When the user taps the microphone button:
  * Transitions the viewport immediately into the **Immersive Voice Conversation Screen** (Section 3.3).
  * Requests mic permission (or re-uses active permission) and initiates continuous Speech-to-Text via the **Native Browser Web Speech API**.
  * Prepares the audio subsystem for synchronized text + voice playback.

### 3.3 Immersive Voice Conversation Screen (Blurred Background Mode)

When the user taps the microphone button to initiate a voice conversation with Andrew Ng, the interface transitions seamlessly into an **Immersive Full-Screen Voice Conversation Modal**.

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ [✕ Close Voice Mode]                                          [ 🟢 Connected / Ready ] │
│                                                                                        │
│                       ░░░░░░ BACKGROUND BLURRED (24px Frosted Glass) ░░░░░            │
│                                                                                        │
│                                  ┌────────────────────┐                                │
│                                  │ Animated Voice Orb │                                │
│                                  │   Waveform Pulse   │                                │
│                                  └────────────────────┘                                │
│                                                                                        │
│   🗣️ WHAT YOU SAID (Live Input Transcription):                                          │
│   ┌──────────────────────────────────────────────────────────────────────────────────┐ │
│   │ "What are the core differences between LoRA and full fine-tuning in your papers?" │ │
│   │                                                         [● Transcribed via STT]  │ │
│   └──────────────────────────────────────────────────────────────────────────────────┘ │
│                                                                                        │
│   🤖 ANDREW NG (Dual Output: Immediate Text Stream + Sentence-Pipelined Audio):       │
│   ┌──────────────────────────────────────────────────────────────────────────────────┐ │
│   │ 🔊 Audio Playback: [ ❚❚ Pause | ▶ Resume ]   |||ı|ı||ı|ı||| (Streaming Voice)    │ │
│   │                                                                                  │ │
│   │ "In our research and practical deep learning applications, full fine-tuning      │ │
│   │ updates all weights of the network, which is computationally expensive.          │ │
│   │ LoRA, on the other hand, freezes pre-trained weights and injects trainable       │ │
│   │ low-rank decomposition matrices..."                                              │ │
│   │                                                                                  │ │
│   │ 📄 Source: [Deep Learning Specialization / Parameter Efficient Tuning]           │ │
│   └──────────────────────────────────────────────────────────────────────────────────┘ │
│                                                                                        │
│                 [ 🎙️ Tap to Speak Again ]       [ ⌨️ Switch to Text Bar ]               │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

#### A. Visual Frosted Glass & Blur Architecture
* **Background Frosted Blur**:
  * The entire underlying application (main chat transcript, sidebar, cards, and input bar) is blurred using CSS `backdrop-filter: blur(24px) saturate(180%)`.
  * A dark translucent overlay (`background: rgba(10, 15, 29, 0.85)`) eliminates all peripheral distractions, focusing the user's attention completely on the voice dialogue.
* **Animated Voice Orb / Waveform Visualizer**:
  * A central visualizer pulses dynamically in response to audio frequencies:
    * **User Speaking**: Responsive microphone waveform driven by the browser's `AnalyserNode`.
    * **Andrew Speaking**: Glowing, undulating audio orb synced to the incoming TTS audio stream.

#### B. Live Speech Input Feedback ("What You Said")
* **Real-Time Input Transcription Card**:
  * Displays the user's spoken words in real time as they speak, powered by the **Native Browser Web Speech API (`webkitSpeechRecognition`)**.
  * Shows interim partial results as live ghost text, converting to crisp finalized text once speech pauses.
  * **Input Confidence & Transparency**:
    * The user clearly sees exactly what query is being submitted as input to Andrew Ng's digital twin before and during generation ("what is going as input").
    * Eliminates ambiguity about what the AI received.
    * An edit button allows quick keyboard correction if speech recognition mishears technical acronyms (e.g., "LoRA" vs "Laura").

#### C. Dual Output: Progressive Latency Delivery (Text First, Then Voice Playback)
* **Step 1: Immediate Markdown Text Stream (Eliminating Latency Perception)**:
  * Voice synthesis inherently requires a small synthesis window ($~300\text{–}500\text{ ms}$). To ensure the user never experiences awkward silence, **the text output appears and streams on screen first**.
  * As Gemini generates tokens, Markdown text renders immediately inside Andrew Ng's dialogue panel with clean typography, math formulas, bold concepts, and inline citations.
* **Step 2: Sentence-Pipelined Voice Audio Playback**:
  * Spoken audio follows using the **Sentence-Pipelined Streaming Synthesis technique**:
    * Text is converted into audio in small pieces: as soon as the first sentence is formed, it is dispatched to **Kyutai Pocket TTS**.
    * Powered by Pocket TTS's lightweight CPU inference (~200ms TTFB), the user begins hearing Andrew's voice speak the first sentence aloud in **$<400\text{ ms}$**.
    * While the user is listening to sentence 1 (~3–5s), Gemini generates subsequent sentences, and the Pocket TTS engine produces sentence 2 and 3 concurrently in the background.
    * Decoded audio buffers play gaplessly via the Web Audio API queue.
* **Audio Playback Controls**:
  * Interactive controls permit the user to **Pause**, **Resume**, **Replay**, or **Mute** Andrew's voice without disrupting text streaming.

#### D. Turn-Taking & Modal Controls
* **Tap to Speak Again**:
  * A prominent mic button at the bottom allows the user to ask a follow-up question immediately, continuing the conversation in voice mode.
* **Close / Return to Chat (`✕`)**:
  * Dismisses the blurred voice screen.
  * The full exchange (user query, transcribed text, Andrew's answer, and citations) is seamlessly appended to the primary chat timeline.
* **Switch to Text (`⌨️`)**:
  * Closes the voice overlay and focuses the main Dual-Modal Input Bar with the current context preserved.

#### E. Conversational Interruption & Barge-In ("Natural Cutoff, No Rushed Panic")
* **Instant Audio Cutoff on User Speech**:
  * If the user begins speaking while Andrew Ng is currently generating or playing audio, the system detects user voice activity instantly via the browser's speech recognition/VAD.
  * Spoken audio playback **stops immediately** without finishing the sentence or trailing off.
  * The active audio queue and background generation streams are cancelled on the spot.
* **Calm, Paced Conversational Reset (Unrushed Transition)**:
  * The digital twin **does NOT rush** or act like it has to blurt out a quick, frantic answer.
  * It drops the aborted topic completely and enters a calm, attentive listening state.
  * The **"What You Said"** card immediately clears previous text and renders the user's new question in real time.
  * When the user finishes their question, the digital twin takes its normal, deliberate, and thoughtful pacing to answer with full pedagogical depth and clarity, exactly like Andrew Ng would in a real one-on-one conversation.

### 3.4 Visual State Transition Flow

```text
                                  ┌──────────────────────────┐
                                  │   USER ENTERS APP        │
                                  │   "How to explore?"      │
                                  └─────────────┬────────────┘
                                                │
                 ┌──────────────────────────────┴──────────────────────────────┐
                 │                                                             │
                 ▼ (Types in Chat Bar)                                         ▼ (Taps Mic Button)
    ┌──────────────────────────────┐                        ┌────────────────────────────────────────────────────────┐
    │     MODE 1: TEXT CHAT        │                        │          MODE 2: IMMERSIVE VOICE SCREEN                │
    │                              │                        │            (Background 24px Frosted Blur)              │
    │ 1. User Types Query          │                        ├────────────────────────────────────────────────────────┤
    │ 2. Query Rewriting & Fusion  │                        │ 1. User Speaks ──> Live "What You Said" STT Card       │
    │ 3. OUTPUT: TEXT ONLY         │                        │ 2. Query Rewriting & Multi-Search Fusion (Both Modes)  │
    │    (Streaming Markdown,      │                        │ 3. DUAL OUTPUT (Progressive Pipelining):               │
    │     Zero Voice Synthesis)    │                        │    ├── Step 1: Text Streams Immediately on Screen      │
    │                              │                        │    └── Step 2: Voice Audio Plays via Sentence Pipeline │
    └──────────────────────────────┘                        │                                                        │
                                                            │ [ ⚡ USER INTERRUPTS / BARGES IN ]                     │
                                                            │ ├── Audio Playback & Generation Instantly Halted       │
                                                            │ ├── Shifts to Attentive Listening (No Rushed Panic)    │
                                                            │ └── Evaluates New Question with Full Calm Pacing       │
                                                            │                                                        │
                                                            │ [ 🎙️ Tap to Speak Again ]   [ ✕ Close / Switch to Text ]│
                                                            └────────────────────────────────────────────────────────┘
```

---

## 4. Real-Time Streaming & Audio Playback Architecture

### 4.1 Speech Capture & Transcription (Voice Input Pipeline)
* **Transcription Service**: Powered by the **Native Browser Web Speech API (`webkitSpeechRecognition`)**.
  * **Zero Cost & Unlimited**: 100% free with zero token limits, running directly on Chrome, Edge, and Safari.
  * **Real-Time Live Transcribe**: Streams user speech word-by-word into the input bar in real time with instant visual feedback.
  * **Zero External Dependencies**: Requires zero API keys or backend audio streaming infrastructure for speech-to-text.
* **Audio Capture & Real-Time Waveform Visualizer**:
  * Browser requests microphone permission via `navigator.mediaDevices.getUserMedia({ audio: true })`.
  * An `AnalyserNode` computes Fast Fourier Transform (FFT) frequency bins to drive the smooth mic waveform animation in the UI.

### 4.2 In-Browser Neural Model Initialization & Caching (Pathway B)

Both the **BGE query embedding model** (`Xenova/bge-base-en-v1.5`) and **Kyutai Pocket TTS** execute directly inside the user's browser using WebAssembly / WebGPU:

1. **First-Time Visit (One-Time Download & IndexedDB Cache)**:
   * On initial app load, the browser downloads the quantized ONNX models:
     * `bge-base-en-v1.5` (INT8 ONNX): ~110 MB
     * `pocket-tts` (ONNX / WASM): ~115 MB
     * `andrew_ng_voice.safetensors` (Pre-computed Few-Shot Voice State from Stanford CS229): Loaded instantly in $< 1\text{ ms}$, saving 300–800ms of client CPU encoding
   * Both model weight blobs are saved permanently into browser **`CacheStorage` / `IndexedDB`**.
   * **First-Load Progress Indicator**: A clean, subtle progress bar notifies the user:
     ```text
     ┌────────────────────────────────────────────────────────┐
     │  ⚡ Setting up Andrew's neural engine for offline speed │
     │  [████████████████████░░░░░░] 78% (Cached permanently) │
     └────────────────────────────────────────────────────────┘
     ```
   * Takes ~3 to 5 seconds on typical broadband, completed **only once**.
2. **Subsequent Visits (Instant Local Startup)**:
   * On all future visits, 0 network bytes are downloaded.
   * Model weights load from local disk (IndexedDB) straight into WebAssembly RAM / WebGPU memory in **~300 to 500 ms**!

### 4.3 Sentence-Pipelined Voice Output & Audio Playback (Kyutai Pocket TTS Engine)

To eliminate conversational latency, the frontend employs a **Sentence-Pipelined Streaming Architecture** powered by in-browser **Kyutai Pocket TTS**:

* **Sentence-Level Chunking**:
  * As Gemini streams text tokens from Vercel via Server-Sent Events (SSE), the client-side boundary detector identifies complete sentences (`.`, `!`, `?`, `\n`).
  * The moment the **first sentence** is formed and sanitized (removing Markdown symbols, code blocks, and citation markers `[^N]`), it is dispatched immediately to the local in-browser Pocket TTS worker.
* **Overlapped Production & Playback**:
  * Because Pocket TTS executes directly on the client device CPU, there is **0ms network transfer latency**.
  * Sentence 1 begins playing aloud in **$< 200\text{ ms}$**!
  * While the user is listening to Sentence 1 (~3 to 5 seconds to speak), Gemini continues streaming subsequent sentences, and the in-browser Pocket TTS worker synthesizes Sentence 2 and 3 concurrently in the background queue.
* **Audio Format & Gapless Queue (Web Audio API)**:
  * Pocket TTS yields a 24kHz raw PCM audio stream.
  * The frontend maintains a queue of decoded audio buffers scheduled seamlessly using `audioContext.currentTime`, preventing clicks, gaps, or buffer underruns between consecutive sentences.
* **User Audio Controls**:
  * Users can pause, resume, replay, or mute the spoken audio at any point without interrupting the concurrent Markdown text streaming.
* **Unlimited Dialogue & Zero Rate Limits**:
  * Unlike external voice APIs that enforce harsh rate limits and per-second charges, client-side Pocket TTS synthesis is completely free, private, and unlimited—enabling long, continuous educational conversations without artificial session caps or quota expirations.

### 4.4 Full-Duplex Interruption & Audio Queue Cancellation Architecture

To provide an authentic conversational experience where the user can naturally interrupt Andrew Ng at any moment without conversational collision or frantic behavior:

* **Voice Activity Detection (VAD) & Instant Interruption Trigger**:
  * The microphone remains active in full-duplex listening mode while audio is playing.
  * When user speech is detected (`onspeechstart` from Web Speech API or vocal energy threshold exceeded via `AnalyserNode`):
    1. **Immediate Audio Playback Stoppage**: Active `AudioBufferSourceNode` instances are immediately stopped (`source.stop(0)`), silencing the speaker in $< 10\text{ ms}$.
    2. **Buffer Queue Flush**: All upcoming sentence buffers queued in the Web Audio API are cleared instantly.
    3. **Backend Abort Signal**: An immediate cancellation signal (`client_interrupt`) is sent over the active streaming channel, triggering an `AbortController` that terminates pending TTS synthesis and halts Gemini token generation on the server.
* **Unrushed, Thoughtful Pivot (No "Answering in a Hurry")**:
  * The interface does **not** try to squeeze in the rest of the aborted response or awkwardly fast-forward.
  * The UI visualizer smoothly shifts from output playback mode to an attentive listening pulse.
  * The "What You Said" card clears immediately and streams the user's new question word-by-word.
  * Once the user stops speaking, the system initiates a fresh retrieval pass and answers with Andrew Ng's characteristic measured, calm, and pedagogical pacing—never rushing or compromising on depth.

---

## 5. Interactive Citation & Multimodal Artifacts

When Andrew Ng's response is generated, citations and multimodal artifacts are rendered dynamically in both Text Mode and Voice Mode:

### 5.1 Inline Citation Badges & References Section
* **Interactive In-Text Badges (`[^1]`, `[^2]`)**:
  * Embedded directly next to factual statements, metrics, and paper references.
  * Clicking an inline badge smoothly scrolls and highlights the corresponding citation card at the bottom of the response.
* **Citation Card Widget Layout**:
  * Displays the canonical paper or newsletter title (e.g., *"Make3D: Learning 3D Scene Structure from a Single Still Image"*).
  * Shows document type badge (`RESEARCH PAPER` or `EDITORIAL LETTER`), publication year, and specific section heading/page number.
  * Shows the exact supporting passage snippet.
* **1-Click Source Link Verification**:
  * Direct external link button (`↗ View Original Source`) opening the verified open-access arXiv URL, official IEEE/ACM DOI resolver, or DeepLearning.AI canonical issue in a new browser tab.
* **Small-to-Big Context Expander (`⊞ Expand Surrounding Text`)**:
  * Allows the user to click to view the preceding and succeeding chunks from the original PDF directly in a modal without leaving the chat.

### 5.2 Interactive Data Tables (`table_json`)
* **Dynamic Table Component**:
  * When a cited chunk contains structured tabular data (`modality: "table"` with `table_json`), the UI renders an interactive table widget (with column sort, keyword filter, and **"Export to CSV"** button) directly beneath the citation card.
* **Voice vs. Text Mode Audio Handling**:
  * Spoken audio synthesis omits markdown links, brackets, and raw URLs. All citation badges, cards, and interactive tables are presented purely visually on screen.

---

## 6. Client State Management & Smooth Integrations
*(Reserved for conversation history, audio queue states, and smooth UI transitions)*

* **Dialogue History**:
* **Audio Player State Machine**:
* **Error Handling & Graceful Fallbacks**:

---

## 7. Upcoming Frontend Integrations
*(To be populated with user-specified integration requirements and smooth UX workflows)*
