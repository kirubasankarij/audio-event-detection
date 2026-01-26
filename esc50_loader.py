import os
import pandas as pd
import librosa
import torch
import numpy as np
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

CSV_PATH = "data/ESC50/meta/esc50.csv"
AUDIO_DIR = "data/ESC50/audio"

class ESC50Dataset(Dataset):
    def __init__(self, csv_path=CSV_PATH, audio_dir=AUDIO_DIR):
        self.data = pd.read_csv(csv_path)
        self.audio_dir = audio_dir
        # ESC-50: 'target' 0..49, 'category' string
        self.targets = self.data["target"].values
        # mapping index -> class name
        self.idx_to_class = (
            self.data.groupby("target")["category"]
            .first()
            .sort_index()
            .to_dict()
        )
        # shuffle
        self.data = self.data.sample(frac=1, random_state=42).reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        filename = row["filename"]
        label = int(row["target"])
        path = os.path.join(self.audio_dir, filename)

        waveform, sr = librosa.load(path, sr=22050, mono=True)
        mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=128)
        feat = torch.FloatTensor(np.mean(mfcc, axis=1)).unsqueeze(0)  # (1,128)
        return feat, torch.tensor(label)

# train/val split based on 50-class target
_df = pd.read_csv(CSV_PATH)
train_idx, val_idx = train_test_split(
    range(len(_df)),
    test_size=0.2,
    stratify=_df["target"],
    random_s
)