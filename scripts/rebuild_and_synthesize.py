"""
================================================================================
  Rebuild Andrew Ng Voice Vectors & Synthesize Sentences (Production Standard)
================================================================================
1. Uses continuous studio reference audio (22.8s) without artificial zeros or splicing.
2. Extracts fresh voice conditioning state and saves to andrew_ng_voice.safetensors
   (both in data/voices/ and mirrored in frontend/public/voices/).
3. Synthesizes the benchmark sentences with 0.95 peak normalization and natural
   punctuation breaks to eliminate clipping distortion and phase drift.
================================================================================
"""

import os
import sys
import shutil
from pathlib import Path
import soundfile as sf
import numpy as np
import torch
from pocket_tts import TTSModel, export_model_state

ROOT = Path(__file__).resolve().parent.parent
DATA_VOICES = ROOT / "data" / "voices"
FE_VOICES = ROOT / "frontend" / "public" / "voices"
CONFIG_PATH = ROOT / "configs" / "english_voice_cloning.yaml"

def save_clean_audio(audio_tensor, path, sample_rate):
    """Normalize peak to 0.95 (leaving 5% headroom) and write 16-bit PCM WAV."""
    if isinstance(audio_tensor, torch.Tensor):
        arr = audio_tensor.detach().squeeze().cpu().numpy()
    else:
        arr = np.asarray(audio_tensor, dtype=np.float32).reshape(-1)
    
    peak = float(np.max(np.abs(arr)))
    if peak > 0:
        arr = (arr / peak) * 0.95
    
    sf.write(str(path), arr, sample_rate, subtype='PCM_16')

def main():
    DATA_VOICES.mkdir(parents=True, exist_ok=True)
    FE_VOICES.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  REBUILDING ANDREW NG VOICE VECTORS (CONTINUOUS STUDIO REFERENCE)")
    print("=" * 80)

    ref_path = DATA_VOICES / "andrew_ng_fewshot_reference.wav"
    if not ref_path.exists():
        print(f"[Error] Missing reference file: {ref_path}")
        sys.exit(1)

    info = sf.info(str(ref_path))
    print(f"\n[Step 1] Loading continuous reference audio: {ref_path.name} ({info.duration:.2f}s, {info.samplerate}Hz)")

    # 2. Load model and extract conditioning vectors
    print("\n[Step 2] Extracting Pocket TTS voice conditioning vector...")
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    model = TTSModel.load_model(config=str(CONFIG_PATH))
    voice_state = model.get_state_for_audio_prompt(str(ref_path), truncate=True)

    out_safetensors = DATA_VOICES / "andrew_ng_voice.safetensors"
    export_model_state(voice_state, str(out_safetensors))
    fe_safetensors = FE_VOICES / "andrew_ng_voice.safetensors"
    shutil.copy2(str(out_safetensors), str(fe_safetensors))
    print(f"  [OK] Saved vector file: {out_safetensors} ({out_safetensors.stat().st_size:,} bytes)")
    print(f"  [OK] Mirrored vector file: {fe_safetensors} ({fe_safetensors.stat().st_size:,} bytes)")

    # 3. Synthesize discussed sentences with natural punctuation
    print("\n[Step 3] Synthesizing sentences with 0.95 peak normalization & natural phrasing...")
    sentences = [
        (
            "raghav_intro.wav",
            "My name is Raghav.",
            60
        ),
        (
            "andrew_ng_generated_test.wav",
            "Welcome to CS229. In this lecture, we will study linear regression and the fundamentals of machine learning.",
            150
        ),
        (
            "andrew_ng_big_sentence.wav",
            "Artificial intelligence is the new electricity. Just as electricity transformed almost everything one hundred years ago, today machine learning is creating immense value across healthcare, climate science, and education. It empowers developers everywhere to build agentic workflows and continuously keep learning.",
            380
        )
    ]

    for filename, text, max_tok in sentences:
        print(f"\nSynthesizing {filename}...")
        print(f"  Prompt: \"{text}\"")
        audio_tensor = model.generate_audio(voice_state, text_to_generate=text, max_tokens=max_tok)
        
        out_wav = DATA_VOICES / filename
        fe_wav = FE_VOICES / filename
        save_clean_audio(audio_tensor, out_wav, model.sample_rate)
        shutil.copy2(str(out_wav), str(fe_wav))
        
        info = sf.info(str(out_wav))
        data, _ = sf.read(str(out_wav))
        peak = np.max(np.abs(data))
        rms = np.sqrt(np.mean(data**2))
        print(f"  [OK] Generated {out_wav.name} -> {info.duration:.2f}s, peak={peak:.4f}, rms={rms:.4f}")

    print("\n" + "=" * 80)
    print("  ALL VECTORS AND AUDIO FILES SUCCESSFULLY GENERATED & REPLACED")
    print("=" * 80)

if __name__ == "__main__":
    main()
