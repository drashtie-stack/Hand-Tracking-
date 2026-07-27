# Hand Tracking

Real-time hand tracking and gesture recognition using [MediaPipe](https://developers.google.com/mediapipe) and OpenCV.

Tracks up to two hands from a webcam feed, draws the 21-point landmark skeleton on each hand, and classifies simple gestures in real time.

## Features

- Live webcam hand landmark detection (MediaPipe Hands)
- Left/right hand labeling
- Gesture recognition:
  - ✊ Fist
  - ✋ Open palm
  - ✌️ Peace sign
  - 👍 Thumbs up
  - 🤏 Pinch (thumb + index tip together)
- FPS counter overlay

## Setup

```bash
git clone <your-repo-url>
cd hand-tracking
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python src/main.py
```

Press `q` to quit the video window.

Optional flags:

```bash
python src/main.py --camera 0 --max-hands 2 --detection-confidence 0.7 --tracking-confidence 0.6
```

## Project structure

```
hand-tracking/
├── src/
│   ├── main.py       # Webcam capture, landmark drawing, main loop
│   └── gestures.py   # Rule-based gesture classification
├── requirements.txt
└── README.md
```

## How gesture detection works

`gestures.py` uses simple geometric rules on the MediaPipe landmark coordinates — e.g. a finger is considered "extended" if its tip is above its PIP joint, and a pinch is detected when the thumb and index fingertips are within a small distance of each other. No ML training required; it's a good base to extend with your own gestures or swap in a trained classifier.

## License

MIT
