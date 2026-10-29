import os
import torch
from pocket_tts import TTSModel, export_model_state

print("Loading pocket-tts model on CPU...")
model = TTSModel.load_model()
print("Model loaded successfully!")

clip_path = os.path.join("data", "voices", "clips", "clip1_welcome.wav")
print(f"Generating voice state for {clip_path}...")
state = model.get_state_for_audio_prompt(clip_path)
print("State type:", type(state))
if isinstance(state, dict):
    print("State keys:", list(state.keys()))
    for k, v in list(state.items())[:3]:
        if isinstance(v, dict):
            print(f"  {k}: dict of {list(v.keys())}")
            for sub_k, sub_v in list(v.items())[:2]:
                print(f"    {sub_k}: {type(sub_v)} shape {getattr(sub_v, 'shape', None)}")
        else:
            print(f"  {k}: {type(v)} shape {getattr(v, 'shape', None)}")

out_safetensors = os.path.join("data", "voices", "andrew_ng_voice_test.safetensors")
export_model_state(state, out_safetensors)
print("Exported safetensors size:", os.path.getsize(out_safetensors), "bytes")

