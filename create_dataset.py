import os
import cv2
import numpy as np
import pickle

def get_ready(emotionName):
    cap = cv2.VideoCapture(0) 
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        exit()

    while True:
        _, frame = cap.read()
        cv2.putText(frame, f"Train \"{emotionName}\" Emotion", (50,50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,0,0),4)
        cv2.putText(frame, f"Press s to start", (50,100), cv2.FONT_HERSHEY_COMPLEX, 1, (0,0,0),4)
        cv2.putText(frame, f"Press q to quit", (50,150), cv2.FONT_HERSHEY_COMPLEX, 1, (0,0,0),4)
        cv2.imshow("give emotion", frame)
        keypressed = cv2.waitKey(1)
        if keypressed==ord('s'):
            cap.release()
            cv2.destroyAllWindows()
            train_my_emotion(emotionName)
            break
        if keypressed==ord('q'):
            break


    cap.release()
    cv2.destroyAllWindows()


def train_my_emotion(emotionName):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        exit()
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    count=1
    features = []
    labels = []
    while True:
        _, frame = cap.read()
        frame = cv2.resize(frame, (640, 480))  # Resize for faster processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(150, 150))  # Adjust minSize

        if len(faces) == 0:
            pass
        elif len(faces) == 1:
            x, y, w, h = faces[0]
        else:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

        cv2.rectangle(frame, (x-50, y-50), (x + w+50, y + h+50), (255, 0, 0), 2)
        sample = frame[y-50:y+h+50, x-50:x+w+50] 
        sample_resized = cv2.resize(sample, (50,50))
        cv2.putText(frame, "Press 's' to Save", (50,25), cv2.FONT_HERSHEY_COMPLEX, 1, (0,0,0),2)
        cv2.putText(frame, f"{count}", (50,50), cv2.FONT_HERSHEY_COMPLEX, 1, (0,0,0),2)

        if cv2.waitKey(1)==ord('s'):
            cv2.imwrite(f"emotions/{emotionName}-{count}.jpg", sample_resized)

            features.append(sample_resized.flatten())
            labels.append(emotionName)
            count += 1

        cv2.imshow("give emotion", frame)
        if cv2.waitKey(1)==ord('q') or len(labels)==2000:
            break

    features = np.asarray(features)
    labels = np.array(labels)

    feature_file = "data/features.pkl"
    label_file = "data/labels.pkl"

    if os.path.exists(feature_file):
        with open(feature_file, "rb") as f:
            old_features = pickle.load(f)
        
        if old_features.size > 0:
            features = np.vstack([old_features, features])
    
    if os.path.exists(label_file):
        with open(label_file, "rb") as f:
            old_labels = pickle.load(f)
        
        if old_labels.size > 0:
            labels = np.hstack([old_labels, labels])

    # Save features and labels
    with open(feature_file, "wb") as f:
        pickle.dump(features, f)

    with open(label_file, "wb") as f:
        pickle.dump(labels, f)


if __name__=="__main__":
    get_ready("sad")
    get_ready("normal")
    get_ready("excited")
    print("Thank you for your time!")
