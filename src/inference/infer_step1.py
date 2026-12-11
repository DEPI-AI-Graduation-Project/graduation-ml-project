"""
Step 1 of T4.1: a first inference script with NO real AI model yet.

What it does:
  1. Opens a video file (or webcam / RTSP stream).
  2. Every frame, asks a "predictor" for a fight probability.
  3. Draws the label and probability on the frame.
  4. Saves an annotated video and a JSON event log.

Right now the predictor is a DUMMY (random-looking numbers), so you can test
the whole pipeline (reading, drawing, saving, logging) before the trained model
is ready. Later, you replace DummyPredictor with the real model (Step 3).

Run:
  python infer_step1.py --source my_video.avi --out out.mp4 --log events.json
  python infer_step1.py --source 0 --out webcam.mp4      # webcam
"""
import argparse
import json
import math
import time

import cv2


# ----------------------------------------------------------------------------
# 1) The predictor. Anything with a .predict(frame) method that returns a
#    number between 0 and 1 can be used here. This is the "Classifier"
#    interface from the issues, kept very simple for now.
# ----------------------------------------------------------------------------
class DummyPredictor:
    """Fake predictor: a smooth wave between 0 and 1, so we can see alerts start/stop."""

    def __init__(self):
        self.t = 0

    def predict(self, frame):
        self.t += 1
        return 0.5 + 0.5 * math.sin(self.t / 40.0)


# ----------------------------------------------------------------------------
# 2) Drawing helper: writes the label on a frame.
# ----------------------------------------------------------------------------
def draw_overlay(frame, prob, is_alert):
    color = (0, 0, 255) if is_alert else (0, 180, 0)  # OpenCV colors are BGR, not RGB
    label = f"{'FIGHT' if is_alert else 'No fight'}  {prob:.2f}"
    cv2.rectangle(frame, (0, 0), (260, 40), (0, 0, 0), -1)
    cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    if is_alert:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)  # red border
    return frame


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video file path, webcam index (0), or rtsp:// URL")
    p.add_argument("--out", default="out.mp4", help="annotated output video")
    p.add_argument("--log", default="events.json", help="JSON event log")
    p.add_argument("--threshold", type=float, default=0.7, help="alert when prob >= this")
    return p.parse_args()


def main():
    args = parse_args()

    # A webcam index like "0" must be an int; a file path or URL stays a string.
    source = int(args.source) if args.source.isdigit() else args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: could not open source: {args.source}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:      # webcams/streams sometimes report 0
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    predictor = DummyPredictor()
    events = []           # finished alerts: start, end, peak probability
    current = None        # the alert that is happening right now, if any
    frame_idx = 0
    t0 = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:            # end of file, or the stream stopped
                break

            prob = predictor.predict(frame)
            is_alert = prob >= args.threshold
            timestamp = frame_idx / fps

            # --- Track alert start / end -------------------------------------
            if is_alert and current is None:
                current = {"start_s": round(timestamp, 2), "peak_prob": prob}
            elif is_alert and current is not None:
                current["peak_prob"] = max(current["peak_prob"], prob)
            elif not is_alert and current is not None:
                current["end_s"] = round(timestamp, 2)
                current["peak_prob"] = round(current["peak_prob"], 3)
                events.append(current)
                current = None

            writer.write(draw_overlay(frame, prob, is_alert))
            frame_idx += 1

    except KeyboardInterrupt:     # Ctrl+C: stop cleanly and still save everything
        print("Stopped by user.")

    finally:
        # If an alert was still active when the video ended, close it.
        if current is not None:
            current["end_s"] = round(frame_idx / fps, 2)
            current["peak_prob"] = round(current["peak_prob"], 3)
            events.append(current)
        cap.release()
        writer.release()

    with open(args.log, "w") as f:
        json.dump({"source": args.source, "frames": frame_idx, "events": events}, f, indent=2)

    elapsed = time.time() - t0
    print(f"Processed {frame_idx} frames in {elapsed:.1f}s ({frame_idx / max(elapsed, 1e-9):.1f} FPS)")
    print(f"Saved video: {args.out}   Saved log: {args.log}   Alerts: {len(events)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
