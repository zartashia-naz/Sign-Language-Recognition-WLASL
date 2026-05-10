import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json

# ── Load Model ─────────────────────────────────────────────
print("Loading model...")
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(30, 126)),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=False)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(250, activation='softmax')
])
model.load_weights('C:\\Users\\User\\Desktop\\SLRS\\model\\wlasl_weights.weights.h5')
print("Model loaded")

# ── Load Sign Map ───────────────────────────────────────────
with open('C:\\Users\\User\\Desktop\\SLRS\\sign_to_prediction_index_map.json') as f:
    sign_map = json.load(f)
index_to_sign = {v: k for k, v in sign_map.items()}
print(f"Loaded {len(index_to_sign)} signs")

# ── MediaPipe Hands Setup ───────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ── Preprocessing Functions ─────────────────────────────────
def extract_landmarks_from_hands(hand_results):
    """
    Extract left and right hand landmarks from MediaPipe Hands result.
    Returns flat vector of 126 values (63 left + 63 right).
    """
    left_coords  = [0.0] * 63
    right_coords = [0.0] * 63

    if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
        for hand_lm, handedness in zip(
            hand_results.multi_hand_landmarks,
            hand_results.multi_handedness
        ):
            coords = []
            for lm in hand_lm.landmark:
                coords.extend([lm.x, lm.y, lm.z])

            label = handedness.classification[0].label
            if label == 'Left':
                left_coords  = coords
            else:
                right_coords = coords

    return np.array(left_coords + right_coords, dtype=np.float32)


def resample_sequence(sequence, n_frames=30):
    current = sequence.shape[0]
    if current == 0:
        return np.zeros((n_frames, 126), dtype=np.float32)
    if current == n_frames:
        return sequence
    old_idx = np.linspace(0, current - 1, current)
    new_idx = np.linspace(0, current - 1, n_frames)
    resampled = np.zeros((n_frames, 126), dtype=np.float32)
    for i in range(126):
        resampled[:, i] = np.interp(new_idx, old_idx, sequence[:, i])
    return resampled


def normalize_sequence(sequence):
    normalized = sequence.copy()
    for frame_idx in range(sequence.shape[0]):
        frame = sequence[frame_idx]
        left  = frame[:63].reshape(21, 3)
        right = frame[63:].reshape(21, 3)
        left_active  = not np.all(left  == 0)
        right_active = not np.all(right == 0)
        active = []
        if left_active:  active.append(left)
        if right_active: active.append(right)
        if not active:
            continue
        all_lm    = np.concatenate(active, axis=0)
        mean_pos  = all_lm.mean(axis=0)
        range_pos = all_lm.max(axis=0) - all_lm.min(axis=0)
        range_pos = np.where(range_pos == 0, 1, range_pos)
        if left_active:
            normalized[frame_idx, :63] = ((left  - mean_pos) / range_pos).flatten()
        if right_active:
            normalized[frame_idx, 63:] = ((right - mean_pos) / range_pos).flatten()
    return normalized


def normalize_handedness(sequence):
    left_active  = sum(1 for f in sequence if not np.all(f[:63] == 0))
    right_active = sum(1 for f in sequence if not np.all(f[63:] == 0))
    if left_active > right_active:
        flipped = sequence.copy()
        flipped[:, :63], flipped[:, 63:] = \
            sequence[:, 63:].copy(), sequence[:, :63].copy()
        for i in [0, 3, 6, 9]:
            flipped[:, i]    = -flipped[:, i]
            flipped[:, 63+i] = -flipped[:, 63+i]
        return flipped
    return sequence


def predict_sign(frame_buffer):
    sequence   = np.array(frame_buffer, dtype=np.float32)
    resampled  = resample_sequence(sequence, 30)
    normalized = normalize_sequence(resampled)
    final      = normalize_handedness(normalized)
    input_data = np.expand_dims(final, axis=0)
    predictions = model.predict(input_data, verbose=0)[0]
    top3_idx = np.argsort(predictions)[::-1][:3]
    return [(index_to_sign[i], float(predictions[i])) for i in top3_idx]


# ── Main Loop ───────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_buffer    = []
    last_prediction = []
    collecting      = False
    COLLECT_FRAMES  = 30
    status          = "Press SPACE to sign"

    print("\nControls:")
    print("  SPACE — start collecting")
    print("  Q     — quit\n")

    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame  = cv2.flip(frame, 1)
            h, w   = frame.shape[:2]
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = hands.process(rgb)
            rgb.flags.writeable = True

            # Draw hand landmarks
            if result.multi_hand_landmarks:
                for hand_lm in result.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_lm,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(
                            color=(0,255,0), thickness=2, circle_radius=3),
                        mp_drawing.DrawingSpec(
                            color=(0,200,0), thickness=2)
                    )

            # ── Collection Logic ────────────────────────────
            if collecting:
                landmarks = extract_landmarks_from_hands(result)
                frame_buffer.append(landmarks)

                # Progress bar
                progress = len(frame_buffer) / COLLECT_FRAMES
                bar_w    = int(w * 0.6 * progress)
                cv2.rectangle(frame, (w//5, h-40),
                              (w//5 + int(w*0.6), h-15), (50,50,50), -1)
                cv2.rectangle(frame, (w//5, h-40),
                              (w//5 + bar_w, h-15), (0,255,0), -1)
                status = f"Collecting... {len(frame_buffer)}/{COLLECT_FRAMES}"

                if len(frame_buffer) >= COLLECT_FRAMES:
                    collecting      = False
                    last_prediction = predict_sign(frame_buffer)
                    frame_buffer    = []
                    status          = "Press SPACE to sign again"

            # ── Display ─────────────────────────────────────
            cv2.rectangle(frame, (0, 0), (w, 50), (0,0,0), -1)
            cv2.putText(frame, status, (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            if last_prediction:
                cv2.rectangle(frame, (0, 60), (320, 210), (0,0,0), -1)
                cv2.putText(frame, "Top Predictions:", (10, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
                colors = [(0,255,0), (0,200,255), (100,100,255)]
                for i, (sign, conf) in enumerate(last_prediction):
                    y       = 115 + i * 35
                    bar_len = int(conf * 250)
                    cv2.rectangle(frame, (10, y-18),
                                  (10+bar_len, y+2), colors[i], -1)
                    label = f"{i+1}. {sign}: {conf*100:.1f}%"
                    cv2.putText(frame, label, (10, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                                (255,255,255), 2)

            cv2.imshow('SLRS — Sign Recognition', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                frame_buffer = []
                collecting   = True
                last_prediction = []
                status       = "Collecting..."

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()