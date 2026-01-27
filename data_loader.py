import os
import pandas as pd
import librosa
import torch
import numpy as np
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "ESC50", "meta", "esc50.csv")
AUDIO_DIR = os.path.join(BASE_DIR, "data", "ESC50", "audio")

class ESC50Dataset(Dataset):
    def __init__(self, csv_path=CSV_PATH, audio_dir=AUDIO_DIR, sr=22050, n_mfcc=128):
        self.csv_path = csv_path
        self.audio_dir = audio_dir
        self.sr = sr
        self.n_mfcc = n_mfcc

        self.data = pd.read_csv(self.csv_path)
        self.targets = self.data["target"].values

        self.idx_to_class = (
            self.data.groupby("target")["category"]
            .first()
            .sort_index()
            .to_dict()
        )

        self.data = self.data.sample(frac=1, random_state=42).reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        filename = row["filename"]
        label = int(row["target"])

        path = os.path.join(self.audio_dir, filename)

        waveform, sr = librosa.load(path, sr=self.sr, mono=True)

        mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=self.n_mfcc)
        feat = np.mean(mfcc, axis=1).astype(np.float32)

        feat_tensor = torch.from_numpy(feat).unsqueeze(0)

        return feat_tensor, torch.tensor(label, dtype=torch.long)

_meta = pd.read_csv(CSV_PATH)
train_idx, val_idx = train_test_split(
    range(len(_meta)),
    test_size=0.2,
    stratify=_meta["target"],
    random_state=42,
)
