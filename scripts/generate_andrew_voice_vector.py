import os
import torch
import soundfile as sf
import numpy as np
from pocket_tts import TTSModel, export_model_state

def main():
    clips_dir = os.path.join("data", "voices", "clips")
    output_dir = os.path.join("data", "voices")
    os.makedirs(output_dir, exist_ok=True)
    
    # Selected best few-shot clips
    selected_clips = [
        "clip1_welcome.wav",     # Stanford welcome
        "clip2_teaching.wav",    # Teaching enthusiasm
        "clip4_electricity.wav", # AI is electricity
        "clip5_transform.wav"    # Transforming healthcare & transport
    ]
    
    combined_audio = []
    sr = 24000
    for name in selected_clips:
        p = os.path.join(clips_dir, name)
        audio, s_sr = sf.read(p)
        assert s_sr == sr
        combined_audio.append(audio)
        # Add a short 0.25s silence between clips
        combined_audio.append(np.zeros(int(sr * 0.25), dtype=np.float32))
        
    merged = np.concatenate(combined_audio)
    merged_path = os.path.join(output_dir, "andrew_ng_fewshot_reference.wav")
    sf.write(merged_path, merged, sr)
    print(f"Created merged few-shot audio: {merged_path} (Duration: {len(merged)/sr:.2f}s)")
    
    # Load model with voice cloning config
    custom_cfg_path = os.path.abspath("configs/english_voice_cloning.yaml")
    print("Loading Pocket TTS model with voice cloning...")
    model = TTSModel.load_model(config=custom_cfg_path)
    
    print(f"Extracting voice conditioning state from {merged_path} (truncate=True to 30s)...")
    # truncate=True ensures it stays in the optimal 30-second window
    voice_state = model.get_state_for_audio_prompt(merged_path, truncate=True)
    
    # Export state to safetensors
    out_safetensors = os.path.join(output_dir, "andrew_ng_voice.safetensors")
    export_model_state(voice_state, out_safetensors)
    size_kb = os.path.getsize(out_safetensors) / 1024
    print(f"Saved pre-computed Andrew Ng voice conditioning state: {out_safetensors} ({size_kb:.2f} KB)")
    
    # Also test generation of a sentence using the exported safetensors!
    test_text = "Welcome to CS229. In this lecture, we will study linear regression and the fundamentals of machine learning."
    print(f"Testing generation for text: '{test_text}'...")
    
    # Load state from safetensors to verify instant reload
    reloaded_state = model.get_state_for_audio_prompt(out_safetensors)
    
    generated_audio = model.generate_audio(
        model_state=reloaded_state,
        text=test_text
    )
    
    test_out_path = os.path.join(output_dir, "andrew_ng_generated_test.wav")
    # Convert tensor or numpy to wav
    if isinstance(generated_audio, torch.Tensor):
        audio_np = generated_audio.squeeze().cpu().numpy()
    else:
        audio_np = np.array(generated_audio)
        
    sf.write(test_out_path, audio_np, model.sample_rate)
    test_info = sf.info(test_out_path)
    print(f"Generated test speech: {test_out_path} ({test_info.duration:.2f}s, {test_info.samplerate}Hz)")
    print("SUCCESS: Full pipeline from raw speech -> vector state -> audio generation verified!")

if __name__ == "__main__":
    main()

