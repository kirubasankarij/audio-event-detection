import torch
import librosa
import numpy as np

from model import AudioCNN
from data_loader import idx_to_class

model = AudioCNN(num_classes=3)
model.load_state_dict(torch.load('model_3class.pth'))
model.eval()

path = input("Audio path: ") or "data/ESC50/audio/1-100032-A-0.wav"

waveform, sr = librosa.load(path, sr=22050, mono=True)
mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=128)
features = torch.FloatTensor(np.mean(mfcc, axis=1)).unsqueeze(0)

with torch.no_grad():
    probs = model(features).softmax(1)
    conf, pred = probs.max(1)

label = idx_to_class[pred.item()]
print(f"✅ Predicted: {label} ({conf.item():.2f})")
