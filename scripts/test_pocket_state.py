"""
Quick smoke-test for Pocket TTS voice-state extraction and safetensors export.
Run from the project root:  python scripts/test_pocket_state.py
"""
import os
import sys
from pathlib import Path
import torch
from pocket_tts import TTSModel, export_model_state

# Resolve paths relative to project root (parent of scripts/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH  = PROJECT_ROOT / "configs" / "english_voice_cloning.yaml"
CLIP_PATH    = PROJECT_ROOT / "data" / "voices" / "clips" / "clip1_welcome.wav"
OUT_DIR      = PROJECT_ROOT / "data" / "voices"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not CLIP_PATH.exists():
    print(f"[ERROR] Reference clip not found: {CLIP_PATH}")
    print("  Run scripts/extract_andrew_clips.py first to download the CS229 clips.")
    sys.exit(1)

print(f"Loading Pocket TTS model with config: {CONFIG_PATH}", flush=True)
model = TTSModel.load_model(config=str(CONFIG_PATH))
print("Model loaded. sample_rate =", model.sample_rate)

print(f"\nGenerating voice state for: {CLIP_PATH}", flush=True)
state = model.get_state_for_audio_prompt(str(CLIP_PATH))

print("State type:", type(state))
if isinstance(state, dict):
    print("State keys:", list(state.keys()))
    for k, v in list(state.items())[:3]:
        if isinstance(v, dict):
            print(f"  {k}: dict of {list(v.keys())}")
            for sub_k, sub_v in list(v.items())[:2]:
                print(f"    {sub_k}: {type(sub_v).__name__} shape {getattr(sub_v, 'shape', None)}")
        else:
            print(f"  {k}: {type(v).__name__} shape {getattr(v, 'shape', None)}")

out_safetensors = OUT_DIR / "andrew_ng_voice_test.safetensors"
export_model_state(state, str(out_safetensors))
print(f"\nExported safetensors → {out_safetensors}")
print(f"File size: {out_safetensors.stat().st_size:,} bytes")
print("SUCCESS")

