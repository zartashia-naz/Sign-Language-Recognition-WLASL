# SLRS - Sign Language Recognition System

SLRS is a real-time sign language recognition project that uses a webcam, MediaPipe hand landmarks, and a TensorFlow/Keras sequence model to classify signs. The inference script captures 30 frames of hand landmarks, normalizes the sequence, and displays the top predicted signs with confidence scores.

## Features

- Real-time webcam capture with OpenCV
- Hand landmark extraction with MediaPipe Hands
- Sequence preprocessing for 30-frame sign clips
- Bidirectional LSTM model for sign classification
- Top-3 predictions displayed on the video feed

## Project Structure

```text
SLRS/
+-- inference.py
+-- requirements.txt
+-- sign_to_prediction_index_map.json
+-- model/
|   +-- wlasl_weights.weights.h5
|   +-- best_model.keras
|   +-- wlasl_model_savedmodel/
+-- README.md
```

## Requirements

- Python 3.10 or compatible Python version
- Webcam
- Windows, macOS, or Linux with camera access

Install the Python packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Setup

1. Clone or open this project folder.
2. Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Make sure these files exist:

```text
model/wlasl_weights.weights.h5
sign_to_prediction_index_map.json
```

## Running Inference

Run the webcam inference script:

```bash
python inference.py
```

Controls:

- `SPACE`: start collecting a 30-frame sign sample
- `Q`: quit the application

After collection, the app shows the top three predicted signs and their confidence scores.

## Important Path Note

`inference.py` currently loads the model weights and sign map using absolute paths:

```python
model.load_weights('C:\\Users\\User\\Desktop\\SLRS\\model\\wlasl_weights.weights.h5')
with open('C:\\Users\\User\\Desktop\\SLRS\\sign_to_prediction_index_map.json') as f:
```

If you move the project to another folder, update these paths or replace them with relative paths.

## How It Works

1. MediaPipe detects hand landmarks from the webcam frame.
2. Each frame is converted into a 126-value vector:
   - 63 values for the left hand
   - 63 values for the right hand
3. A 30-frame sequence is collected.
4. The sequence is resampled, normalized, and adjusted for handedness.
5. The TensorFlow model predicts the most likely signs.

## Notes

- Good lighting improves hand detection.
- Keep both hands visible when signing two-handed signs.
- The model output depends on the signs available in `sign_to_prediction_index_map.json`.
