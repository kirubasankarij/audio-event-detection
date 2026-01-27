import sounddevice as sd
import torch
import numpy as np
import librosa
import queue
import threading
from model import AudioCNN
from data_loader import ESC50Dataset

SAMPLE_RATE = 22050
BLOCK_DURATION = 2.0 
BLOCKSIZE = int(SAMPLE_RATE * BLOCK_DURATION)
N_MFCC = 128
CONF_THRESHOLD = 0.4 
audio_queue = queue.Queue()
print("📂 Loading Metadata...")
_ds = ESC50Dataset()
idx_to_class = _ds.idx_to_class

print("📦 Loading Model...")
model = AudioCNN(num_classes=50)
model.load_state_dict(torch.load("model_50class.pth", map_location="cpu"))
model.eval()

def audio_callback(indata, frames, time, status):
    """Only collect data, do not process here"""
    if status:
        print(f"Status: {status}")
    
    audio_data = indata.copy()
    audio_queue.put(audio_data)

def process_audio():
    """Main processing loop"""
    print("🎤 Listening... (Press Ctrl+C to stop)")
    while True:
        try:
            indata = audio_queue.get()
            audio = indata[:, 0]
            
            rms = np.sqrt(np.mean(audio**2))
            if rms < 0.01: 
                continue

            mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
            feat = np.mean(mfcc, axis=1).astype(np.float32)
            
            feat_tensor = torch.from_numpy(feat).view(1, 1, 128)

            with torch.no_grad():
                logits = model(feat_tensor)
                probs = torch.softmax(logits, dim=1)
                conf, cls_id = probs.max(dim=1)
                
                label = idx_to_class.get(cls_id.item(), "Unknown")
                
                if conf.item() >= CONF_THRESHOLD:
                    print(f"🚨 {label:20} | Confidence: {conf.item():.2f}")

        except Exception as e:
            print(f"Error: {e}")
            break

threading.Thread(target=process_audio, daemon=True).start()

try:
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=BLOCKSIZE,
        callback=audio_callback,
        dtype="float32"
    ):
        while True:
            sd.sleep(100)
except KeyboardInterrupt:
    print("\n👋 Stopped by user.")
