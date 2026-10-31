import os
import sys
import shutil
import torch
import soundfile as sf
import numpy as np
from pathlib import Path
from pocket_tts import TTSModel, export_model_state

# Resolve paths relative to the project root (parent of scripts/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLIPS_DIR    = PROJECT_ROOT / "data" / "voices" / "clips"
DATA_VOICES  = PROJECT_ROOT / "data" / "voices"
# Frontend public dir — where the browser serves /voices/* from
FE_VOICES    = PROJECT_ROOT / "frontend" / "public" / "voices"
CONFIG_PATH  = PROJECT_ROOT / "configs" / "english_voice_cloning.yaml"

def main():
    DATA_VOICES.mkdir(parents=True, exist_ok=True)
    FE_VOICES.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Concatenate selected few-shot reference clips ──────────────
    selected_clips = [
        "clip1_welcome.wav",      # Stanford welcome
        "clip2_teaching.wav",     # Teaching enthusiasm
        "clip4_electricity.wav",  # AI is electricity
        "clip5_transform.wav",    # Transforming healthcare & transport
    ]

    sr = 24000
    combined_audio = []
    for name in selected_clips:
        p = CLIPS_DIR / name
        if not p.exists():
            print(f"[ERROR] Clip not found: {p}", flush=True)
            sys.exit(1)
        audio, s_sr = sf.read(str(p))
        if s_sr != sr:
            print(f"[ERROR] {name} has sample rate {s_sr}, expected {sr}.", flush=True)
            sys.exit(1)
        # Ensure mono float32
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio.astype(np.float32)
        combined_audio.append(audio)
        combined_audio.append(np.zeros(int(sr * 0.25), dtype=np.float32))  # 0.25s gap

    merged = np.concatenate(combined_audio)
    merged_path = DATA_VOICES / "andrew_ng_fewshot_reference.wav"
    sf.write(str(merged_path), merged, sr)
    print(f"Created merged few-shot audio: {merged_path} (Duration: {len(merged)/sr:.2f}s)")

    # ── Step 2: Load Pocket TTS model with voice-cloning config ───────────
    print(f"Loading Pocket TTS model with config: {CONFIG_PATH}", flush=True)
    model = TTSModel.load_model(config=str(CONFIG_PATH))
    print("Model loaded successfully.")

    # ── Step 3: Extract voice conditioning state (truncate to ≤30s) ───────
    print(f"Extracting voice conditioning state from {merged_path} ...", flush=True)
    voice_state = model.get_state_for_audio_prompt(str(merged_path), truncate=True)

    # ── Step 4: Export state to safetensors ────────────────────────────────
    out_safetensors = DATA_VOICES / "andrew_ng_voice.safetensors"
    export_model_state(voice_state, str(out_safetensors))
    size_kb = out_safetensors.stat().st_size / 1024
    print(f"Saved voice conditioning state: {out_safetensors} ({size_kb:.2f} KB)")

    # Copy to frontend/public/voices/ so the browser can serve it at /voices/...
    for src in [out_safetensors, merged_path]:
        dst = FE_VOICES / src.name
        shutil.copy2(str(src), str(dst))
        print(f"Copied -> {dst}")

    # ── Step 5: Smoke-test — load safetensors → generate a sentence ────────
    test_text = (
        "Welcome to CS229. In this lecture, we will study linear regression "
        "and the fundamentals of machine learning."
    )
    print(f"\nSmoke-test generation: '{test_text[:60]}...'", flush=True)

    reloaded_state = model.get_state_for_audio_prompt(str(out_safetensors))
    # Correct arg name confirmed from pocket_tts v4 API: text_to_generate
    generated_audio = model.generate_audio(
        model_state=reloaded_state,
        text_to_generate=test_text,
    )

    if isinstance(generated_audio, torch.Tensor):
        audio_np = generated_audio.squeeze().cpu().numpy()
    else:
        audio_np = np.array(generated_audio, dtype=np.float32)

    test_wav = DATA_VOICES / "andrew_ng_generated_test.wav"
    sf.write(str(test_wav), audio_np, model.sample_rate)

    # Also copy the test wav to frontend/public/voices/ (VoiceModal uses it)
    shutil.copy2(str(test_wav), str(FE_VOICES / test_wav.name))

    info = sf.info(str(test_wav))
    print(f"Generated test speech: {test_wav} ({info.duration:.2f}s, {info.samplerate}Hz)")
    print("SUCCESS: voice state extracted -> safetensors saved -> audio generation verified!")

if __name__ == "__main__":
    main()

