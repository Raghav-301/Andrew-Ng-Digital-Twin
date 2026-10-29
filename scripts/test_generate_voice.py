import os
import soundfile as sf
from pocket_tts import TTSModel

model = TTSModel.load_model(config='configs/english_voice_cloning.yaml')
safetensors_path = 'data/voices/andrew_ng_voice.safetensors'
print('Loading pre-computed state from safetensors...')
state = model.get_state_for_audio_prompt(safetensors_path)

test_text = "Welcome to CS229. In this lecture, we will discuss the intuition behind machine learning."
print(f"Synthesizing speech from pre-computed vector: '{test_text}'...")
audio_tensor = model.generate_audio(
    model_state=state,
    text_to_generate=test_text
)

out_wav = 'data/voices/andrew_ng_generated_test.wav'
sf.write(out_wav, audio_tensor.squeeze().cpu().numpy(), model.sample_rate)
info = sf.info(out_wav)
print(f"SUCCESS: Generated {out_wav} (Duration: {info.duration:.2f}s, SampleRate: {info.samplerate}Hz, Size: {os.path.getsize(out_wav)} bytes)")

