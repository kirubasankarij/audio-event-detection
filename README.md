# 🎧 Real-Time Audio Event Detection

A **Real-Time Audio Event Detection System** built using **Python, PyTorch, and Streamlit**. This project can detect and classify environmental sounds from **live microphone input** or **uploaded audio files**, providing confidence scores and prediction history.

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

## 📸 Screenshots

> 📌 **Add your screenshots below**

### 1️⃣ Streamlit Home Page

<!-- Add Screenshot Here -->

```
[SCREENSHOT – Streamlit Home Page]
```

**Explanation:**

> Write explanation here...

---

### 2️⃣ Audio File Upload & Analysis

<!-- Add Screenshot Here -->

```
[SCREENSHOT – Audio Upload & Prediction]
```

**Explanation:**

> Write explanation here...

---

### 3️⃣ Real-Time Sound Detection

<!-- Add Screenshot Here -->

```
[SCREENSHOT – Live Microphone Detection]
```

**Explanation:**

> Write explanation here...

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
