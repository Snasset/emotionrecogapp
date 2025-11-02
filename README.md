# Audio Analysis App (STT + Emotion)

A Flask-based web application that transcribes speech (STT) and detects emotion from uploaded or directly recorded audio files.

## Installation & Setup

1.  **Clone the repository:**
    ```bash
    git clone [YOUR_REPO_URL]
    cd [YOUR_REPO_FOLDER_NAME]
    ```

2.  **Create & Activate Virtual Environment:**
    ```bash
    # Windows
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **Install Python Libraries:**
    ```bash
    pip install flask tensorflow keras librosa vosk matplotlib seaborn numpy
    ```

4.  **Install FFMPEG (Required):**
    * Download FFMPEG from its [official site](https://www.gyan.dev/ffmpeg/builds/) (get the `ffmpeg-release-full.zip`).
    * Extract and place it in `C:\ffmpeg`.
    * Add `C:\ffmpeg\bin` to your Windows **Environment Variables (PATH)**.
    * Restart your terminal/VS Code.

5.  **Download Models:**
    * **Emotion Model:** Place your `.keras` file inside `model/emotion_recog/`.
    * **Vosk Model:**
        * Download the Vosk model (e.g., `vosk-model-small-en-us-0.15`) from the [official Vosk site](https://alphacephei.com/vosk/models).
        * Extract and place the folder inside `model/`.
        * The final path structure should be: `model/vosk-model-small-en-us-0.15/`

## Running the Application

1.  Run the Flask server:
    ```bash
    flask --app app.py --debug run
    ```
2.  Open your browser and access:
    `http://127.0.0.1:5000`"# emotionrecogapp" 
