import sounddevice as sd
import torch
import numpy as np
import librosa

from model import AudioCNN
from data_loader import ESC50Dataset

SAMPLE_RATE = 22050
BLOCKSIZE = SAMPLE_RATE * 2  # 2 seconds for faster response
N_MFCC = 128
CONF_THRESHOLD = 0.6  # adjust later

# Build idx_to_class from dataset
_ds = ESC50Dataset()
idx_to_class = _ds.idx_to_class  # dict: index -> category name

# Load 50-class model
model = AudioCNN(num_classes=50)
model.load_state_dict(torch.load("model_50class.pth"))
model.eval()

def audio_callback(indata, frames, time, status):
    if status:
        print("Status:", status)
    audio = indata[:, 0]
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
    feat = torch.FloatTensor(np.mean(mfcc, axis=1)).unsqueeze(0)
    with torch.no_grad():
        probs = model(feat).softmax(1)
        conf, cls_id = probs.max(1)
        label = idx_to_class[cls_id.item()]
        if conf.item() >= CONF_THRESHOLD:
            print(f"🚨 {label} ({conf.item():.2f})")

print("🔊 Input devices:")
print(sd.query_devices())
print("🎤 Listening on default mic... Press Ctrl+C to stop")

try:
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=BLOCKSIZE,
        callback=audio_callback,
        dtype='float32',
        device=None
    ):
        while True:
            sd.sleep(500)
except KeyboardInterrupt:
    print("\n👋 Stopped by user.")
