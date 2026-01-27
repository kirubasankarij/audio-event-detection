import streamlit as st
import torch
import numpy as np
import librosa
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
import time
import io
import os
from model import AudioCNN
from data_loader import ESC50Dataset
# from streamlit_mic_recorder import mic_recorder


st.set_page_config(
    page_title="Audio Event Detection",
    #page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    .main {
        background-color: #f8f9fa;
    }
    
    .stApp {
        background-color: #f8f9fa;
    }
    
    h1 {
        color: #2c3e50;
        font-weight: 600;
        text-align: center;
        padding: 1rem 0;
    }
    
    h2, h3 {
        color: #34495e;
        font-weight: 600;
    }
    
    .info-box {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .success-box {
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .warning-box {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .stButton>button {
        background-color: #2196f3;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: background-color 0.3s ease;
    }
    
    .stButton>button:hover {
        background-color: #1976d2;
    }
    
    .big-text {
        font-size: 2.5rem;
        font-weight: 600;
        color: #2c3e50;
        text-align: center;
        margin: 2rem 0;
    }
    
    .confidence-text {
        font-size: 1.5rem;
        color: #4caf50;
        text-align: center;
        font-weight: 600;
    }
    
    .status-listening {
        background-color: #4caf50;
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    
    .status-stopped {
        background-color: #9e9e9e;
        color: white;
        padding: 0.5rem 1.5rem;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    
    .instruction-card {
        background-color: white;
        border: 2px solid #e0e0e0;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .step-number {
        background-color: #2196f3;
        color: white;
        width: 30px;
        height: 30px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 600;
        margin-right: 10px;
    }
    .recording-container {
        background-color: #ffffff;
        border: 2px solid #e0e0e0;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }
    
    /* Specific style for the Clear button to make it red */
    div[data-testid="stButton"] button:has(div:contains("Clear")) {
        background-color: #ff4b4b !important;
        color: white !important;
        border: none !important;
    }
    
    div[data-testid="stButton"] button:has(div:contains("Clear")):hover {
        background-color: #ff3333 !important;
        box-shadow: 0 4px 8px rgba(255, 75, 75, 0.3) !important;
    }

    /* Style for the audio input container */
    .stAudioInput {
        background-color: #f0f7ff;
        border-radius: 10px;
        padding: 5px;
    }
</style>
""", unsafe_allow_html=True)

if 'is_listening' not in st.session_state:
    st.session_state.is_listening = False
if 'event_history' not in st.session_state:
    st.session_state.event_history = []
if 'current_event' not in st.session_state:
    st.session_state.current_event = None
if 'confidence' not in st.session_state:
    st.session_state.confidence = 0.0
if 'audio_buffer' not in st.session_state:
    st.session_state.audio_buffer = []
if 'recorder_id' not in st.session_state:
    st.session_state.recorder_id = 0


SAMPLE_RATE = 22050
DURATION = 2.0  
N_MFCC = 128

@st.cache_resource
def load_model():
    """Load the trained model and class mappings"""
    try:
        _ds = ESC50Dataset()
        idx_to_class = _ds.idx_to_class
        
        model = AudioCNN(num_classes=50)
        model_path = os.path.join(os.path.dirname(__file__), "model_50class.pth")
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict)
        model.eval()
        
        return model, idx_to_class
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None, None

def predict_audio(audio_data, model, idx_to_class):
    """Predict event from audio data"""
    try:
    
        if np.max(np.abs(audio_data)) > 0:
            audio_data = audio_data / np.max(np.abs(audio_data))
    
        rms = np.sqrt(np.mean(audio_data**2))
        if rms < 0.01:
            return "Silence/Background Noise", 0.0, None
        
        mfcc = librosa.feature.mfcc(y=audio_data, sr=SAMPLE_RATE, n_mfcc=N_MFCC)
        
        feat = np.mean(mfcc, axis=1).astype(np.float32)
        
        feat_tensor = torch.from_numpy(feat).view(1, 1, N_MFCC)
        
        with torch.no_grad():
            logits = model(feat_tensor)
            probs = torch.softmax(logits, dim=1)
            conf, cls_id = probs.max(dim=1)
            conf = conf.item()
            cls_id = cls_id.item()
            label = idx_to_class.get(cls_id, f"class_{cls_id}")
        
        return label, conf, probs[0].numpy()
    except Exception as e:
        st.error(f"❌ Prediction error: {str(e)}")
        return None, 0.0, None



st.markdown("# 🎵 Audio Event Detection System")
st.markdown("### Detect sounds in real-time or analyze audio files")

model, idx_to_class = load_model()

if model is None:
    st.error("❌ Model not found. Please make sure 'model_50class.pth' exists in the project folder.")
    st.stop()

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.caption("🚀 Version 1.1")

    
    confidence_threshold = st.slider(
        "Confidence Level",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="How confident should the system be before showing a detection?"
    )
    
    st.markdown("---")
    


    st.markdown("---")
    
    st.markdown("## ℹ️ About This ")
    st.info("""
    This app can detect **50 different sounds** including:
    
    🐕 Animals (dogs, cats, birds)
    
    🌧️ Nature (rain, wind, water)
    
    👤 Human sounds (coughing, laughing)
    
    🏠 Indoor sounds (door, clock, keyboard)
    
    🚗 Outdoor sounds (car, siren, engine)
    """)
    
    st.markdown("---")
    st.markdown("**Model Info:**")
    st.text("✓ 50 sound classes")
    st.text("✓ Real-time detection")
    st.text("✓ High accuracy")
    
    st.markdown("---")
    


tab1, tab2 = st.tabs(["🎤 Live Detection", "📁 Upload File"])

with tab1:
    st.markdown("## 🎤 Detect Sounds from Microphone")
    
    st.markdown("""
    <div class="instruction-card">
        <h3>How to Use:</h3>
        <p><span class="step-number">1</span> Click the "🎙️ Start Recording" button below</p>
        <p><span class="step-number">2</span> Make the sound you want to detect</p>
        <p><span class="step-number">3</span> Click "⏹️ Stop & Analyze" when you are finished</p>
        <p><span class="step-number">4</span> The system will show what sound it detected</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown('<div class="recording-container">', unsafe_allow_html=True)
    st.markdown("<p style='font-weight: 600; color: #34495e; margin-bottom: 10px;'>🎤 Record or Capture Sound:</p>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([4, 1])
    
    with col1:


        # Use a dynamic key to allow resetting the widget
        audio_record = st.audio_input(
            "Record sounds here",
            key=f'recorder_{st.session_state.recorder_id}',
            label_visibility="collapsed"
        )

        
        if audio_record:
            # Process the recorded audio
            audio_bytes = audio_record.read()
            
            if not audio_bytes or len(audio_bytes) < 100:
                st.warning("⚠️ Recorded audio is too short or empty. Please try again.")
            else:
                with st.spinner("🔄 Analyzing audio..."):
                    label, conf, probs = None, 0.0, None
                    try:
                        import soundfile as sf
                        # Try reading with soundfile first (fastest for WAV)
                        audio_data, sr = sf.read(io.BytesIO(audio_bytes))
                        
                        if len(audio_data.shape) > 1:
                            audio_data = np.mean(audio_data, axis=1)
                        if sr != SAMPLE_RATE:
                            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=SAMPLE_RATE)
                        
                        label, conf, probs = predict_audio(audio_data, model, idx_to_class)
                    except Exception as e:
                        # Fallback to saving to a temp file and using librosa.load
                        # This allows ffmpeg to handle the decoding if it's not a standard WAV
                        try:
                            import tempfile
                            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                                tmp.write(audio_bytes)
                                tmp_path = tmp.name
                            
                            audio_data, _ = librosa.load(tmp_path, sr=SAMPLE_RATE, mono=True)
                            os.unlink(tmp_path)
                            label, conf, probs = predict_audio(audio_data, model, idx_to_class)
                        except Exception as e2:
                            st.error(f"❌ Could not decode audio: {str(e2)}")
                            st.info("💡 If you are running locally on Windows, you might need to install **ffmpeg** to handle different audio formats.")

                
                if label and conf >= confidence_threshold:
                    st.session_state.current_event = label
                    st.session_state.confidence = conf
                    
                    st.session_state.event_history.append({
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "Event": label,
                        "Confidence": conf * 100
                    })
                    
                    st.success(f"✅ Detected: **{label}** with {conf:.0%} confidence!")
                else:
                    st.warning(" No clear sound detected. Try:\n- Speaking louder\n- Lowering the confidence threshold in settings")
                    st.session_state.current_event = None
                    st.session_state.confidence = 0.0
    
    with col2:
        # Add a tiny bit of padding to center the button vertically with the recorder
        st.markdown("<div style='margin-top: 5px;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear", key="clear_btn", use_container_width=True, help="Wipe history and reset recorder"):
            st.session_state.event_history = []
            st.session_state.current_event = None
            st.session_state.confidence = 0.0
            # Incrementing this ID forces the audio_input widget to reset
            st.session_state.recorder_id += 1
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)



    
    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.session_state.current_event:
        st.markdown(f'<div class="big-text"> {st.session_state.current_event}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="confidence-text">Confidence: {st.session_state.confidence:.0%}</div>', unsafe_allow_html=True)
        
        st.progress(st.session_state.confidence)
    else:
        st.markdown("""
        <div class="info-box">
            <h3 style="margin: 0;"> Ready to listen...</h3>
            <p style="margin: 0.5rem 0 0 0;">Click the "Listen for Sound" button and make a sound to see the detection.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("###  Detection History")
    
    if st.session_state.event_history:
        df = pd.DataFrame(st.session_state.event_history).tail(10)
        df['Confidence'] = df['Confidence'].apply(lambda x: f"{x:.1f}%")
        
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Time": "🕐 Time",
                "Event": "🎵 Sound Detected",
                "Confidence": "📊 Confidence"
            }
        )
    else:
        st.info("No sounds detected yet. Click 'Listen for Sound' to start detecting.")

with tab2:
    st.markdown("## 📁 Analyze an Audio File")

    st.markdown("""
    <div class="instruction-card">
        <h3>📋 How to Use:</h3>
        <p><span class="step-number">1</span> Click "Browse files" below to select an audio file</p>
        <p><span class="step-number">2</span> Supported formats: WAV, MP3, OGG, FLAC</p>
        <p><span class="step-number">3</span> Click "Analyze Audio" to detect the sound</p>
        <p><span class="step-number">4</span> View the results and confidence scores</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=['wav', 'mp3', 'ogg', 'flac'],
        help="Upload an audio file to analyze what sound it contains"
    )
    
    if uploaded_file is not None:
        st.success(f"✅ File uploaded: {uploaded_file.name}")
        
        try:
        
            audio_bytes = uploaded_file.read()
            
            # Use soundfile first for robustness on Windows without ffmpeg
            audio_data = None
            try:
                import soundfile as sf
                audio_data, sr = sf.read(io.BytesIO(audio_bytes))
                if len(audio_data.shape) > 1:
                    audio_data = np.mean(audio_data, axis=1)
                if sr != SAMPLE_RATE:
                    audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=SAMPLE_RATE)
            except Exception:
                # Fallback to saving to a temp file for librosa.load
                # This is more robust than BytesIO for librosa on many systems
                try:
                    import tempfile
                    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                        tmp.write(audio_bytes)
                        tmp_path = tmp.name
                    
                    audio_data, _ = librosa.load(tmp_path, sr=SAMPLE_RATE, mono=True)
                    os.unlink(tmp_path)
                except Exception as e3:
                    st.error(f"❌ Could not process uploaded file: {str(e3)}")

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Duration", f"{len(audio_data) / SAMPLE_RATE:.2f} seconds")
            with col2:
                st.metric("Sample Rate", f"{SAMPLE_RATE} Hz")
            st.audio(audio_bytes, format=uploaded_file.type)
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔍Analyze Audio", key="analyze_btn", use_container_width=True):
                with st.spinner("🔄 Analyzing audio..."):
                    label, conf, probs = predict_audio(audio_data, model, idx_to_class)
                    
                    if label:
                    
                        st.markdown(f'<div class="big-text"> {label}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="confidence-text">Confidence: {conf:.0%}</div>', unsafe_allow_html=True)
                        st.progress(conf)
                        
                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        st.markdown("###  Top 5 Predictions")
                        
                        top_indices = np.argsort(probs)[-5:][::-1]
                        top_probs = probs[top_indices]
                        top_labels = [idx_to_class[i] for i in top_indices]
                        
                        # Create a simple table
                        results_df = pd.DataFrame({
                            'Rank': [' 1st', ' 2nd', ' 3rd', '4th', '5th'],
                            'Sound': top_labels,
                            'Confidence': [f"{p:.1%}" for p in top_probs]
                        })
                        
                        st.dataframe(
                            results_df,
                            use_container_width=True,
                            hide_index=True
                        )
                        
                        # Bar chart
                        fig = go.Figure(go.Bar(
                            x=top_probs * 100,
                            y=top_labels,
                            orientation='h',
                            marker=dict(color='#2196f3'),
                            text=[f"{p:.1%}" for p in top_probs],
                            textposition='auto'
                        ))
                        
                        fig.update_layout(
                            xaxis_title="Confidence (%)",
                            yaxis_title="",
                            height=300,
                            margin=dict(l=20, r=20, t=20, b=40),
                            paper_bgcolor='white',
                            plot_bgcolor='white',
                            font={'color': "#2c3e50", 'family': "Poppins"}
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
    else:
        st.info(" Please upload an audio file to get started")

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #7f8c8d; padding: 1rem;'>
    <p>🎵 Audio Event Detection System | Built with Streamlit & PyTorch</p>
    <p>Detects 50 different environmental sounds using deep learning</p>
</div>
""", unsafe_allow_html=True)
