import os
import subprocess
import yt_dlp
import imageio_ffmpeg
import soundfile as sf
import numpy as np

def main():
    clips_dir = os.path.join("data", "voices", "clips")
    os.makedirs(clips_dir, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_dir = os.path.dirname(ffmpeg_exe)
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    
    print(f"Using ffmpeg at: {ffmpeg_exe} (dir: {ffmpeg_dir})")
    
    # 1. Download initial 140 seconds of audio from Stanford CS229 Lecture 1
    video_url = "https://www.youtube.com/watch?v=jGwO_UgTS7I"
    
    ydl_opts = {
        'format': 'bestaudio/best',
        'ffmpeg_location': ffmpeg_dir,
        'quiet': False,
        'outtmpl': os.path.join("data", "voices", "raw_download.%(ext)s"),
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        # Limit download to first 140 seconds
        'download_ranges': yt_dlp.utils.download_range_func(None, [(0, 140)])
    }
    
    print("Downloading 140s reference audio segment from CS229...")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])
        
    downloaded_wav = os.path.join("data", "voices", "raw_download.wav")
    if not os.path.exists(downloaded_wav):
        # find any wav in data/voices
        for f in os.listdir(os.path.join("data", "voices")):
            if f.startswith("raw_download") and f.endswith(".wav"):
                downloaded_wav = os.path.join("data", "voices", f)
                break
                
    print(f"Downloaded raw audio file: {downloaded_wav}")
    
    # 2. Slice into 5 clean clips with exact time offsets
    clips_meta = [
        {"name": "clip1_welcome.wav", "start": "00:00:03.0", "duration": "6.5"},
        {"name": "clip2_teaching.wav", "start": "00:00:11.0", "duration": "10.5"},
        {"name": "clip3_logistics.wav", "start": "00:00:34.0", "duration": "8.5"},
        {"name": "clip4_electricity.wav", "start": "00:00:52.0", "duration": "12.0"},
        {"name": "clip5_transform.wav", "start": "00:01:10.0", "duration": "14.0"},
    ]
    
    generated_clips = []
    for meta in clips_meta:
        out_path = os.path.join(clips_dir, meta["name"])
        cmd = [
            ffmpeg_exe, "-y",
            "-i", downloaded_wav,
            "-ss", meta["start"],
            "-t", meta["duration"],
            "-ar", "24000",      # 24 kHz for Pocket TTS / Mimi
            "-ac", "1",          # Mono
            "-af", "highpass=f=60,lowpass=f=7500", # Mild bandpass to clean background room hum
            out_path
        ]
        print(f"Slicing {meta['name']} from {meta['start']} (dur {meta['duration']}s)...")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        info = sf.info(out_path)
        print(f"  -> Generated {out_path} ({info.duration:.2f}s, {info.samplerate}Hz, {info.channels}ch)")
        generated_clips.append(out_path)
        
    # Clean up large intermediate download
    if os.path.exists(downloaded_wav):
        os.remove(downloaded_wav)
        
    print(f"\n✅ All {len(generated_clips)} clips extracted and normalized successfully!")

if __name__ == "__main__":
    main()
