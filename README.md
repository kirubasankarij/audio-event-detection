# 🎧 Real-Time Audio Event Detection
A **Real-Time Audio Event Detection System** built using **Python, PyTorch, and Streamlit**. This project can detect and classify environmental sounds from **live microphone input** or **uploaded audio files**, providing confidence scores and prediction history.

<img width="1911" height="1043" alt="Screenshot 2026-01-27 202429" src="https://github.com/user-attachments/assets/1e15a6e0-4e2a-43bf-ba5c-76019b6d0a3d" /> <img width="1914" height="1090" alt="Screenshot 2026-01-27 202404" src="https://github.com/user-attachments/assets/93de9075-b98a-4cdd-b5a4-ad4357d3aa0a" /><img width="1913" height="1035" alt="Screenshot 2026-01-27 202453" src="https://github.com/user-attachments/assets/9132e624-ba1d-4175-a702-200b4980e107" /><img width="1916" height="1038" alt="Screenshot 2026-01-27 202309" src="https://github.com/user-attachments/assets/57ed1e0d-870e-4d73-bd34-ae6814cf5f42" />

## Output Explanation

The output of the Real-Time Audio Event Detection System displays the detected sound along with its confidence level after analyzing the input audio.

When the user provides an audio input (either through a live microphone or by uploading an audio file), the system processes the sound and predicts the most likely sound category.

---

## 🚀 Features

* 🎙️ Real-time sound detection using microphone (2-second window)
* 📂 Upload and analyze audio files (WAV, MP3, OGG, FLAC)
* 🧠 Deep learning model trained on ESC-50 dataset
* 📊 Top-5 predictions with confidence scores
* 🕒 Detection history tracking
* 🌐 Interactive Streamlit web interface

---

## 🧠 Model & Dataset

* **Dataset:** ESC-50 (Environmental Sound Classification)
* **Framework:** PyTorch
* **Input Features:** Log-Mel Spectrograms
* **Output:** Multi-class sound classification

---

## 🗂️ Project Structure

```
realtime-audio-event-detection/
│
├── app.py                  # Streamlit web application
├── realtime_mic.py         # Real-time microphone detection
├── train.py                # Model training script
├── model.py                # Neural network architecture
├── data_loader.py          # Dataset loader
├── features.py             # Feature extraction
├── predict_one.py          # Single audio prediction
│
├── data/                   # Dataset files
├── audio/                  # Test audio samples
│
├── model.pth               # Trained model
├── requirements.txt        # Dependencies
├── README.md               # Documentation
└── .gitignore
```

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/realtime-audio-event-detection.git
cd realtime-audio-event-detection

python -m venv venv
source venv/bin/activate   # Linux / Mac
venv\\Scripts\\activate    # Windows

pip install -r requirements.txt
```

---
## ▶️ How to Run

### Run Streamlit App

```bash
streamlit run app.py
```

Open in browser:

```
http://localhost:8501
```

### Run Real-Time Microphone Detection (CLI)

```bash
python realtime_mic.py
```

Press **Ctrl + C** to stop.

---
##  Live Demo 
👉 Application URL:https:https://audio-event-detection.streamlit.app/
```

---
```

---

### You Tube Link
👉 https://youtu.be/pfhYpYCKW-Y
<!-- Add Screenshot Here -->

---

## 🧪 Sample Output

```
Detected Sound: cow
Confidence: 62%
```

```
Top Predictions:
1. crying_baby – 52.3%
2. dog – 22.3%
3. laughing – 11.9%
4. siren – 7.6%
5. clock_tick – 5.9%
```

---

## 📦 Requirements

* Python 3.8+
* PyTorch
* Streamlit
* Librosa
* NumPy
* Pandas
* SoundDevice

---

## 🌱 Future Enhancements

* 🔔 Sound-based alert system
* 📈 Live waveform & spectrogram visualization
* ☁️ Cloud deployment
* 📱 Mobile responsive UI

---

## 👩‍💻 Author

**Kiruba Sankari J**

---

## 📜 License

This project is licensed under the **MIT License**.


