import numpy as np
import librosa
from data_loader import load_metadata

def extract_mfcc(file_path, n_mfcc=40, max_len=173):
    y, sr = librosa.load(file_path, sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc

def build_feature_dataset():
    meta = load_metadata()
    X, y = [], []
    for idx, row in meta.iterrows():
        mfcc = extract_mfcc(row["file_path"])
        X.append(mfcc)
        y.append(row["classID"])
        if (idx + 1) % 200 == 0:
            print("Processed", idx + 1, "files")
    X = np.array(X)
    y = np.array(y)
    np.save("features_X.npy", X)
    np.save("features_y.npy", y)
    print("Saved:", X.shape, y.shape)

if __name__ == "__main__":
    build_feature_dataset()
