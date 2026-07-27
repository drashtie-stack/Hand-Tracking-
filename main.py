"""
main.py

Real-time hand tracking and gesture recognition using MediaPipe Hands
and OpenCV. Opens the default webcam, draws hand landmarks, and labels
the detected gesture on screen.

Usage:
    python src/main.py [--camera 0] [--max-hands 2]

Press 'q' to quit.
"""

import argparse
import time

import cv2
import mediapipe as mp

from gestures import classify_gesture


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time hand gesture recognition")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--max-hands", type=int, default=2, help="Max hands to track")
    parser.add_argument(
        "--detection-confidence", type=float, default=0.7, help="Min detection confidence"
    )
    parser.add_argument(
        "--tracking-confidence", type=float, default=0.6, help="Min tracking confidence"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    prev_time = 0.0

    with mp_hands.Hands(
        max_num_hands=args.max_hands,
        min_detection_confidence=args.detection_confidence,
        min_tracking_confidence=args.tracking_confidence,
    ) as hands:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks, results.multi_handedness
                ):
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                    label = handedness.classification[0].label  # "Left" or "Right"
                    gesture = classify_gesture(hand_landmarks.landmark, label)

                    wrist = hand_landmarks.landmark[0]
                    h, w, _ = frame.shape
                    text_x, text_y = int(wrist.x * w), int(wrist.y * h) - 20
                    cv2.putText(
                        frame,
                        f"{label}: {gesture}",
                        (max(text_x, 10), max(text_y, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )

            # FPS counter
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time else 0
            prev_time = curr_time
            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2,
            )

            cv2.imshow("Hand Tracking", frame)
            if cv2.waitKey(5) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
