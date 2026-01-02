# Emotion-Based Music Player 🎵🙂

A real-time emotion-based music player using OpenCV, KNN, and Pygame.

## Features
- Face detection using Haar Cascade
- Emotion classification using KNN
- Real-time webcam inference
- Automatic music switching based on emotion

## Setup
```bash
python -m venv myenv
source myenv/bin/activate
pip install -r requirements.txt

## Steps to Follow to Properly run the program:

mkdir data emotions songs
mkdir songs/sad songs/normal songs/excited

## Run
python create_dataset.py
python train_the_model.py
python emotion_based_music_player.py

## Required Folder Structure
Emotion-Based-Music-Player/
├── create_dataset.py
├── train_the_model.py
├── emotion_based_music_player.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── features.pkl        # auto-generated after training
│   ├── labels.pkl          # auto-generated after training
│   └── knn_model.pkl       # auto-generated after training
│
├── emotions/
│   ├── sad-1.jpg
│   ├── normal-1.jpg
│   ├── excited-1.jpg
│   └── ...                 # auto-generated during dataset creation
│
├── songs/
│   ├── sad/
│   │   ├── song1.mp3
│   │   └── song2.mp3
│   ├── normal/
│   │   ├── song1.mp3
│   │   └── song2.mp3
│   └── excited/
│       ├── song1.mp3
│       └── song2.mp3
