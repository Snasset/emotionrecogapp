import os
import tempfile
import numpy as np
import librosa
import wave
import json
from flask import Flask, request, jsonify, render_template
from keras.models import load_model
from vosk import Model as VoskModel, KaldiRecognizer, SetLogLevel
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64

app = Flask(__name__)


try:
    print("(Log) Loading Keras Model")
    EMOTION_MODEL = load_model('model/emotion_recog/model_emotion_recog_audio.keras')
    EMOTION_LABELS = ['fear', 'angry', 'disgust', 'ps', 'happy', 'neutral', 'sad'] 
    print("(Log) Keras Model Loaded")
except Exception as e:
    print(f"(Log) Error: {e}")
    EMOTION_MODEL = None

VOSK_MODEL_PATH = "model/vosk-model-small-en-us-0.15" 
try:
    print("(Log) Loading Vosk (STT)")
    if not os.path.exists(VOSK_MODEL_PATH):
        raise IOError(f"Folder not found: {VOSK_MODEL_PATH}")
    SetLogLevel(-1)
    STT_MODEL = VoskModel(VOSK_MODEL_PATH)
    print("(Log) Vosk (STT) Loaded")
except Exception as e:
    print(f"(Log) Error: {e}")
    STT_MODEL = None


@app.route('/')
def home():
    return render_template('index.html')

def extract_mfcc(y, sr):
    try:
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        return mfcc
    except Exception as e:
        print(f"(Log) Error MFCC: {e}")
        return None

def transcribe_audio_vosk(filename):
    temp_wav = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
    temp_wav_name = temp_wav.name
    temp_wav.close()
    ffmpeg_command = f"ffmpeg -i \"{filename}\" -ar 16000 -ac 1 -c:a pcm_s16le \"{temp_wav_name}\" -y"
    full_text = "" 
    try:
        os.system(f"{ffmpeg_command} > nul 2>&1") 
        with wave.open(temp_wav_name, "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
                raise Exception(f"Failed to convert. File: {temp_wav_name}")

            rec = KaldiRecognizer(STT_MODEL, wf.getframerate())
            rec.SetWords(True)
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    result = json.loads(rec.Result())
                    full_text += result.get('text', '') + " "
            final_result = json.loads(rec.FinalResult())
            full_text += final_result.get('text', '')

    except Exception as e:
        print(f"(Log) Error Vosk: {e}")
        return f"Error: {e}]"
    finally:
        if os.path.exists(temp_wav_name):
            os.remove(temp_wav_name)

    return full_text.strip()

def create_plots(y, sr):
    sns.set_theme(style="white")
    plt.figure(figsize=(10, 3))
    librosa.display.waveshow(y, sr=sr, color="#007bff")
    plt.title('Waveplot')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.tight_layout()
    buf_wave = io.BytesIO()
    plt.savefig(buf_wave, format='png')
    plt.close()
    buf_wave.seek(0)
    
    waveplot_base64 = base64.b64encode(buf_wave.getvalue()).decode('utf-8')
    waveplot_data_url = f"data:image/png;base64,{waveplot_base64}"
    buf_wave.close()

    plt.figure(figsize=(10, 3))
    S_db = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr), ref=np.max)
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel')
    plt.title('Mel Spectrogram')
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (Mel)')
    plt.tight_layout()

    buf_spec = io.BytesIO()
    plt.savefig(buf_spec, format='png')
    plt.close() # Tutup figure
    buf_spec.seek(0)
    
    spectrogram_base64 = base64.b64encode(buf_spec.getvalue()).decode('utf-8')
    spectrogram_data_url = f"data:image/png;base64,{spectrogram_base64}"
    buf_spec.close()
    
    return waveplot_data_url, spectrogram_data_url


@app.route('/analyze_audio', methods=['POST'])
def analyze_audio():
    if 'file' not in request.files:
        return jsonify({'error': 'No Audio File'}), 400
    
    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'Invalid File'}), 400

    if not EMOTION_MODEL or not STT_MODEL:
        return jsonify({'error': 'Model Failed to Load'}), 500

    temp_audio = None
    try:
        file_suffix = os.path.splitext(file.filename)[1]
        temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix)
        file.save(temp_audio.name)
        temp_audio.close() 
        y, sr = librosa.load(temp_audio.name, duration=5, sr=22050) 

        print(f"(Log) Creating plots for {temp_audio.name}...")
        waveplot_b64, spectrogram_b64 = create_plots(y, sr)

        print(f"(Log) Running STT (Vosk) on {temp_audio.name}...")
        transcribed_text = transcribe_audio_vosk(temp_audio.name)
        
        print(f"(Log) Running Keras Model on {temp_audio.name}...")
        mfcc = extract_mfcc(y, sr) 
        
        if mfcc is None:
            return jsonify({'error': 'Failed to Extract MFCC'}), 500
            
        mfcc_reshaped = np.expand_dims(mfcc, axis=0)
        mfcc_reshaped = np.expand_dims(mfcc_reshaped, axis=-1)
        
        emotion_prediction = EMOTION_MODEL.predict(mfcc_reshaped)
        predicted_class_index = np.argmax(emotion_prediction, axis=1)
        predicted_emotion = EMOTION_LABELS[predicted_class_index[0]]
        return jsonify({
            'text': transcribed_text,
            'emotion': predicted_emotion,
            'waveplot': waveplot_b64,       # DATA BARU
            'spectrogram': spectrogram_b64   # DATA BARU
        })


    except Exception as e:
        return jsonify({'error': f': {str(e)}'}), 500
    finally:
        if temp_audio and os.path.exists(temp_audio.name):
            os.remove(temp_audio.name)

if __name__ == '__main__':
    app.run(debug=True, port=5000)