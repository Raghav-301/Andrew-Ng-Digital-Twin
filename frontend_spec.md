# Andrew Ng Digital Twin - Frontend Architecture & UI Specification

## 1. Overview & Purpose
This document defines the frontend architecture, interactive user interface components, and real-time streaming contracts for the **Andrew Ng Digital Twin** conversational application.

It serves as the dedicated design and implementation reference for all client-side integrations (voice input, real-time audio playback, dynamic citations, interactive artifacts, and smooth UX transitions).

---

## 2. Technology Stack & Design System
*(Reserved for upcoming design decisions, framework selection, and visual design tokens)*

* **Core Framework**: TBD
* **Styling & Theme**: TBD
* **Component Library**: TBD
* **Iconography & Typography**: TBD

---

## 3. Dual-Modal Input Bar & User Experience Flow

The user interface provides a unified, frictionless **Dual-Modal Input Bar** at the bottom of the screen, supporting seamless switching between written text and voice dictation.

### 3.1 Input Bar Component Architecture

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                DUAL-MODAL INPUT BAR                                    │
│                                                                                        │
│  [ 🎙️ Mic Icon ]   Ask Andrew about his research papers, The Batch, or ML...    [ ➤ ]  │
│     (Tap to Speak)                                                              (Send) │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

#### A. Written Query Input (Text Bar)
* **Component Type**: Auto-expanding input field / textarea with sleek rounded border and glassmorphic styling.
* **Placeholder**: `"Ask Andrew about his research papers, The Batch letters, or ML concepts..."`
* **Keyboard Interactions**:
  * `Enter`: Submits the query immediately for query rewriting and hybrid retrieval.
  * `Shift + Enter`: Inserts a new line for multi-line technical queries.
* **Send Button (`➤`)**:
  * Visually highlights when text is present.
  * Disabled during active generation or empty input.

#### B. Voice Input Button (Interactive Mic)
* **Component Type**: Dedicated interactive microphone button integrated directly into the input bar.
* **Microphone Interaction Model (Tap-to-Speak)**:
  1. **Idle State**: Clean microphone icon with subtle hover glow.
  2. **Active Listening State (User Taps Mic)**:
     - Mic button transitions to an active red/accent pulsating glow.
     - An animated audio waveform visualizer expands across the input bar to display real-time voice amplitude.
     - Live partial speech-to-text transcription appears in real-time inside the text field as ghost text.
  3. **Stop & Submit (User Taps Mic Again or Stops Speaking)**:
     - Tapping the active mic stops audio recording and automatically submits the finalized transcribed query.
     - Voice activity detection (VAD) automatically submits after 1.5 seconds of silence if the user stops speaking.
  4. **Cancel Control**: A distinct cancel button (`✕`) appears during recording to abort audio capture without sending.

### 3.2 Immersive Voice Conversation Screen (Blurred Background Mode)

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
│   🤖 ANDREW NG (Synchronized Voice Audio + Text Output):                               │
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
    * The user clearly sees exactly what query is being submitted as input to Andrew Ng's digital twin before and during generation.
    * Eliminates ambiguity about what the AI received.
    * An edit button allows quick keyboard correction if speech recognition mishears technical acronyms (e.g., "LoRA" vs "Laura").

#### C. Synchronized Dual Output (Voice Audio + Markdown Text)
* **Real-Time Text Stream**:
  * Andrew Ng's response renders in real time as a structured, streaming Markdown response inside the dialogue panel.
  * Includes clean typography, math formulas, bold concepts, and inline citations.
* **Synchronized Voice Output**:
  * Spoken aloud simultaneously using the **Sentence-Pipelined TTS Architecture** (Section 4.2).
  * Audio synthesis begins immediately on Sentence 1 ($< 600$ ms latency), playing smoothly through the gapless Web Audio API queue while subsequent sentences generate.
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

### 3.3 Visual State Transition Flow

```text
┌─────────────────┐      Tap Mic Button       ┌────────────────────────────────────────────────────────┐
│ Main Chat View  │ ────────────────────────> │      Immersive Voice Screen (Background Blurred)       │
│  (Idle State)   │                           │                                                        │
└─────────────────┘                           │  1. User Speaks ──> Live "What You Said" STT Card      │
        ▲                                     │  2. Pipeline Dispatches Query Rewriting + Multi-Search │
        │ Close Modal [✕]                     │  3. Synchronized Dual Output:                          │
        │ or Switch to Text [⌨️]              │     - Text: Streaming Markdown Response                │
        │                                     │     - Audio: Sentence-Pipelined TTS Voice Playback     │
        └──────────────────────────────────── │                                                        │
                                              │  [ 🎙️ Tap to Speak Again ] (Continuous Dialogue)       │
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

### 4.2 Sentence-Pipelined Voice Output & Audio Playback (Andrew Ng Voice)

To eliminate conversational latency, the frontend and backend employ a **Sentence-Pipelined Streaming Architecture** where text is converted into audio in small incremental pieces:

* **Sentence-Level Chunking**:
  * As Gemini streams text tokens, a sentence boundary detector identifies sentence boundaries (`.`, `!`, `?`, `\n`).
  * The moment the **first sentence** is formed, it is dispatched immediately to the TTS engine for voice synthesis.
* **Overlapped Production & Playback**:
  * The user begins hearing Andrew's voice speak the first sentence in **$< 600$ ms**.
  * While the user is listening to sentence 1 (which takes ~3 to 5 seconds to play), Gemini generates subsequent sentences and the TTS engine synthesizes sentence 2 and 3 concurrently in the background.
* **Gapless Audio Queue (Web Audio API)**:
  * The frontend maintains a queue of decoded audio buffers scheduled seamlessly using `audioContext.currentTime`, preventing clicks, gaps, or buffer underruns between sentences.
* **User Audio Controls**:
  * Users can pause, resume, replay, or mute the spoken audio at any point without interrupting the concurrent Markdown text streaming.

---

## 5. Interactive Citation & Multimodal Artifacts
*(Reserved for citation cards, small-to-big context expanders, interactive tables, and figure viewers)*

* **Citation Card Widget**:
* **Interactive Data Tables (`table_json`)**:
* **Source Link Verification**:

---

## 6. Client State Management & Smooth Integrations
*(Reserved for conversation history, audio queue states, and smooth UI transitions)*

* **Dialogue History**:
* **Audio Player State Machine**:
* **Error Handling & Graceful Fallbacks**:

---

## 7. Upcoming Frontend Integrations
*(To be populated with user-specified integration requirements and smooth UX workflows)*
