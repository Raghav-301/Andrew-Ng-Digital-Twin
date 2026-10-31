import os
import sys
import shutil
from pathlib import Path
import soundfile as sf
import torch
import numpy as np
from pocket_tts import TTSModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "english_voice_cloning.yaml"
SAFETENSORS_PATH = PROJECT_ROOT / "data" / "voices" / "andrew_ng_voice.safetensors"
OUT_DIR = PROJECT_ROOT / "data" / "voices"
FE_DIR = PROJECT_ROOT / "frontend" / "public" / "voices"

def main():
    text = sys.argv[1] if len(sys.argv) > 1 else "Welcome to CS229. In this lecture, we will discuss the intuition behind machine learning."
    out_name = sys.argv[2] if len(sys.argv) > 2 else "andrew_ng_generated_test.wav"
    
    print(f"Loading Pocket TTS model from {CONFIG_PATH}...")
    model = TTSModel.load_model(config=str(CONFIG_PATH))
    
    print(f"Loading pre-computed state from {SAFETENSORS_PATH}...")
    state = model.get_state_for_audio_prompt(str(SAFETENSORS_PATH))
    
    # Dynamically allocate tokens based on input length (~8-10 tokens per word buffer)
    word_count = len(text.split())
    tokens_needed = max(60, int(word_count * 9))
    print(f"Synthesizing speech from pre-computed vector: '{text}' ({word_count} words, max_tokens={tokens_needed})...")
    audio_tensor = model.generate_audio(
        model_state=state,
        text_to_generate=text,
        max_tokens=tokens_needed
    )
    
    out_wav = OUT_DIR / out_name
    if isinstance(audio_tensor, torch.Tensor):
        audio_np = audio_tensor.squeeze().cpu().numpy()
    else:
        audio_np = np.array(audio_tensor, dtype=np.float32)
        
    sf.write(str(out_wav), audio_np, model.sample_rate)
    
    # Mirror to frontend
    fe_wav = FE_DIR / out_name
    FE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(out_wav), str(fe_wav))
    
    info = sf.info(str(out_wav))
    print(f"SUCCESS: Generated {out_wav} and mirrored to {fe_wav}")
    print(f"Duration: {info.duration:.2f}s, SampleRate: {info.samplerate}Hz, Size: {os.path.getsize(str(out_wav))} bytes")

if __name__ == "__main__":
    main()

