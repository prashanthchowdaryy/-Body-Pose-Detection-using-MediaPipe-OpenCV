Real-Time Body Pose Detection using MediaPipe & OpenCV
📌 Overview

This project implements real-time human body pose detection using MediaPipe Pose and OpenCV in Python.

The system detects 33 body landmarks from a live webcam feed and tracks body movements with high accuracy. It can be extended for fitness tracking, posture correction, sports analytics, and AI-based motion systems.

This project demonstrates practical implementation of Computer Vision and real-time ML models.

🚀 Features

✅ Real-time full body tracking

✅ 33 body landmark detection

✅ Live webcam feed integration

✅ Fast and lightweight execution

✅ Accurate ML-based pose estimation

✅ FPS display support

🛠️ Tech Stack

Python

OpenCV

MediaPipe

NumPy

📂 Project Structure
mediapipe-body-detection/
│
├── pose_detection.py
├── requirements.txt
├── README.md
└── screenshots/
⚙️ Installation
1️⃣ Clone the Repository
git clone https://github.com/your-username/mediapipe-body-detection.git
cd mediapipe-body-detection
2️⃣ Install Dependencies
pip install -r requirements.txt

Or install manually:

pip install opencv-python mediapipe numpy
▶️ How to Run
python pose_detection.py

Your webcam will start.

Body landmarks will be detected in real time.

Press Q to exit.

🧠 How It Works

MediaPipe Pose uses a pre-trained ML model to detect 33 body landmarks.

OpenCV captures video frames from the webcam.

Each frame is processed and annotated with pose landmarks.

Landmark coordinates are used for tracking movement.

The processed output is displayed in real time.

📸 Demo

(Add screenshots or demo GIF here)

Example Output:

Full body skeleton overlay

Real-time landmark tracking

FPS counter display

📈 Applications

🏋️ Fitness Repetition Counter

🧘 Posture Correction System

🏃 Sports Performance Analysis

🎮 Gesture-Based Gaming

🤖 Human Motion Tracking

🧠 AI-powered Movement Analysis

🔮 Future Improvements

Angle calculation for joint tracking

Exercise repetition counter

Real-time posture alert system

GUI dashboard

Web deployment

📚 Learning Outcomes

Understanding pose estimation models

Real-time video frame processing

Landmark coordinate extraction

Human motion analysis basics

Integrating ML models into applications

👨‍💻 Author

Prashanth
BCA Student | Data Science Enthusiast
Building real-world AI & Computer Vision projects

⭐ Support

If you found this helpful, consider giving it a ⭐ on GitHub.
