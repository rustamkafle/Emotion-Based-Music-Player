import os
import cv2
import random
import threading
import pygame
import numpy as np
import joblib

# ------------------ PYGAME INIT ------------------
pygame.mixer.init()

# ------------------ LOAD MODEL ------------------
knn = joblib.load("data/knn_model.pkl")

# ------------------ GLOBAL STATE ------------------
current_emotion = None
current_song_path = None
music_lock = threading.Lock()

# ------------------ MUSIC PLAYER ------------------
def play_music_loop(directory, emotion):
    global current_emotion, current_song_path

    if not os.path.exists(directory):
        print(f"Directory not found: {directory}")
        return

    songs = [f for f in os.listdir(directory) if f.endswith(('.mp3', '.wav', '.ogg'))]
    if not songs:
        print(f"No songs found in {directory}")
        return

    while current_emotion == emotion:
        song = random.choice(songs)
        full_path = os.path.join(directory, song)

        try:
            with music_lock:
                if current_emotion != emotion:
                    break

                current_song_path = full_path
                pygame.mixer.music.load(full_path)
                pygame.mixer.music.play()
                print(f"Playing: {song} | Emotion: {emotion}")

            while pygame.mixer.music.get_busy() and current_emotion == emotion:
                pygame.time.Clock().tick(10)

        except Exception as e:
            print(f"Music error: {e}")
            break

# ------------------ EMOTION CHANGE HANDLER ------------------
def change_emotion_music(new_emotion):
    global current_emotion, current_song_path

    with music_lock:
        if new_emotion == current_emotion:
            return

        pygame.mixer.music.stop()
        current_emotion = new_emotion
        current_song_path = None

    threading.Thread(
        target=play_music_loop,
        args=(f"songs/{new_emotion}/", new_emotion),
        daemon=True
    ).start()

# ------------------ MAIN APP ------------------
def emotion_based_music_player():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam not found")
        return

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    frame_skip = 0
    detection_frequency = 15
    last_pred = "Detecting..."

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        # ----------- EMOTION DETECTION (EVERY N FRAMES) -----------
        if frame_skip % detection_frequency == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(150, 150)
            )

            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

                # Safe crop
                x1 = max(0, x - 50)
                y1 = max(0, y - 50)
                x2 = min(frame.shape[1], x + w + 50)
                y2 = min(frame.shape[0], y + h + 50)

                face_img = frame[y1:y2, x1:x2]
                face_img = cv2.resize(face_img, (50, 50))

                face_img = face_img / 255.0   # 🔥 REQUIRED
                pred = knn.predict([face_img.flatten()])[0]
                last_pred = pred

                change_emotion_music(pred)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            else:
                last_pred = "No face"

        frame_skip += 1

        # ----------- ALWAYS DRAW TEXT -----------
        cv2.putText(
            frame,
            f"Emotion: {last_pred}",
            (40, 40),
            cv2.FONT_HERSHEY_COMPLEX,
            1,
            (0, 0, 0),
            2
        )

        cv2.imshow("Emotion-Based Music Player", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ------------------ CLEANUP ------------------
    pygame.mixer.music.stop()
    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()

# ------------------ ENTRY POINT ------------------
if __name__ == "__main__":
    emotion_based_music_player()
