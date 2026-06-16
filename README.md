# GestureOS

Control your computer using hand gestures and a webcam.

GestureOS is a real-time hand gesture recognition system that combines Computer Vision, Machine Learning, and system automation to allow users to interact with their computer without touching a mouse or keyboard.

Using a webcam, the system tracks hand movements, recognizes gestures, and performs actions such as controlling the cursor, clicking, scrolling, adjusting volume, taking screenshots, and more.


# Features

    # Air Mouse

    * Move the cursor using your index finger
    * Smooth cursor movement using Kalman Filtering and Exponential Smoothing
    * Click using hand gestures
    * Scroll up and down using pinch gestures

    #Gesture Controls

    * 👍 Thumb Up → Volume Up
    * 🖐 Open Palm → Play / Pause Media
    * ✌️ V Sign → Screenshot
    * ✊ Fist → Toggle Modes
    * 🤌 Pinch Up → Scroll Up
    * 🤏 Pinch Down → Scroll Down

    # Smart Controls

    * Noise reduction using Kalman Filters
    * Jitter reduction using EMA smoothing
    * Gesture cooldown system to prevent accidental repeated actions
    * Dual operating modes for safer control


#  How It Works


Webcam
   ↓
Hand Tracking (MediaPipe)
   ↓
Landmark Processing
   ↓
Noise Reduction
   ↓
Gesture Recognition
   ↓
System Actions


The webcam captures your hand movements, MediaPipe detects hand landmarks, the data is smoothed and processed, and gestures are translated into mouse or system actions.



#  Modes

    # Mouse Mode

    Use your hand like a virtual mouse.

    * Cursor Movement
    * Click
    * Scroll

    # Gesture Mode

    Use gestures as system commands.

    * Volume Control
    * Media Control
    * Screenshots

    Switch between modes using a **Fist (✊)** gesture.



# Technologies Used

* Python
* OpenCV
* MediaPipe
* PyTorch
* NumPy
* PyAutoGUI



# Project Structure


gestureOS/
│
├── main.py
│
├── config/
│   └── settings.py
│
├── vision/
│   ├── hand_tracker.py
│   ├── landmark_utils.py
│   └── gesture_classifier.py
│
├── filters/
│   ├── kalman_filter.py
│   ├── smoothing.py
│   └── cooldown.py
│
├── controllers/
│   ├── air_mouse.py
│   ├── gesture_actions.py
│   └── mode_manager.py
│
├── models/
│   ├── gesture_net.py
│   ├── gesture_model.pth
│   └── train.py
│
├── data/
│   └── collect_data.py
│
└── assets/
    └── hand_landmarker.task


# Installation

Clone the repository:

git clone https://github.com/yourusername/gestureOS.git
cd gestureOS


Install dependencies:

pip install -r requirements.txt


Download the MediaPipe hand landmark model and place it in:

assets/hand_landmarker.task


# Run

python main.py


The system will automatically use the trained model if available. Otherwise, it will fall back to rule-based gesture recognition.


# Future Improvements

* Voice + Gesture Controls
* Application Launcher
* Browser Navigation
* Presentation Controller
* Smart Home Integration
* Custom User-Trained Gestures


# Demo

Add GIFs or screenshots here showing:

* Cursor Control
* Gesture Recognition
* Screenshot Capture
* Volume Control



# Resume Description

Built a real-time gesture-controlled computer interface using MediaPipe, OpenCV, PyTorch, and Kalman Filtering, enabling webcam-based cursor control and system automation through hand gestures.



# Motivation

The goal of GestureOS was to explore Human-Computer Interaction (HCI) by creating a touchless control system that combines computer vision, machine learning, and real-time system automation in a modular and extensible architecture.
