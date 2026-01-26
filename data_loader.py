import pandas as pd
import librosa
import torch
import numpy as np
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

DOG_LABEL = 0
GLASS_LABEL = 1
OTHER_LABEL = 2

class ESC50Dataset(Dataset):
    def __init__(self, csv_file='data/ESC50/meta/esc50.csv'):
        self.data = pd.read_csv(csv_file)
        # map original category to 3 classes
        self.data['three_class_target'] = self.data['category'].apply(self._map_category)
        self.data = self.data.sample(frac=1, random_state=42).reset_index(drop=True)

    def _map_category(self, cat):
        if cat == 'dog':
            return DOG_LABEL
        if cat == 'glass_breaking':
            return GLASS_LABEL
        return OTHER_LABEL

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        path = f"data/ESC50/audio/{row['filename']}"
        waveform, sr = librosa.load(path, sr=22050, mono=True)
        mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=128)
        features = torch.FloatTensor(np.mean(mfcc, axis=1)).unsqueeze(0)  # (1,128)
        label = int(row['three_class_target'])  # 0,1,2
        return features, torch.tensor(label)

# train/val split must also use three_class_target
df = pd.read_csv('data/ESC50/meta/esc50.csv')
three_class = df['category'].apply(
    lambda c: DOG_LABEL if c == 'dog' else GLASS_LABEL if c == 'glass_breaking' else OTHER_LABEL
)
train_idx, val_idx = train_test_split(
    range(len(df)), test_size=0.2, stratify=three_class, random_state=42
)

idx_to_class = {
    DOG_LABEL: 'dog',
    GLASS_LABEL: 'glass_breaking',
    OTHER_LABEL: 'other',
}
