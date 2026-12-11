"""
T4.2: Live-video friendly inference script (still using DummyPredictor).

Improvements over T4.1:
1. --stride N: run predictor every N frames and reuse the latest score in between.
2. --no-save: skip writing an output video file when you only want live speed / JSON log.
3. --show: optionally display a live preview window (press 'q' or ESC to quit).
4. Stream-safe read handling: tolerates brief frame drops on live cameras/RTSP without crashing immediately.
"""
import argparse
import json
import math
import time

import cv2


class DummyPredictor:
    """Fake predictor: a smooth wave between 0 and 1, so we can see alerts start/stop."""

    def __init__(self):
        self.t = 0

    def predict(self, frame):
        self.t += 1
        return 0.5 + 0.5 * math.sin(self.t / 40.0)


def draw_overlay(frame, prob, is_alert, fps_est=None):
    color = (0, 0, 255) if is_alert else (0, 180, 0)  # OpenCV colors are BGR
    label = f"{'FIGHT' if is_alert else 'No fight'}  {prob:.2f}"
    if fps_est is not None:
        label += f" | {fps_est:.1f} FPS"

    cv2.rectangle(frame, (0, 0), (360, 40), (0, 0, 0), -1)
    cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    if is_alert:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)
    return frame


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video file path, webcam index (0), or rtsp:// URL")
    p.add_argument("--out", default="out.mp4", help="annotated output video")
    p.add_argument("--no-save", action="store_true", help="do not write output video (faster for live use)")
    p.add_argument("--show", action="store_true", help="show live preview window (press q or ESC to quit)")
    p.add_argument("--stride", type=int, default=1, help="run prediction every N frames (default: 1)")
    p.add_argument("--log", default="events.json", help="JSON event log")
    p.add_argument("--threshold", type=float, default=0.7, help="alert when prob >= this")
    return p.parse_args()


def main():
    args = parse_args()
    if args.stride < 1:
        print("ERROR: --stride must be >= 1")
        return 1

    is_live = args.source.isdigit() or args.source.startswith(("rtsp://", "http://", "https://"))
    source = int(args.source) if args.source.isdigit() else args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: could not open source: {args.source}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if not args.no_save:
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    predictor = DummyPredictor()
    events = []
    current = None
    frame_idx = 0
    last_prob = 0.0
    failed_reads = 0
    t0 = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                # For live camera/RTSP, allow a few transient dropped frames before stopping
                if is_live and failed_reads < 10:
                    failed_reads += 1
                    time.sleep(0.01)
                    continue
                break

            failed_reads = 0

            # Predict only every `stride` frames; reuse last_prob in between
            if frame_idx % args.stride == 0:
                last_prob = predictor.predict(frame)

            prob = last_prob
            is_alert = prob >= args.threshold
            timestamp = frame_idx / fps

            if is_alert and current is None:
                current = {"start_s": round(timestamp, 2), "peak_prob": prob}
            elif is_alert and current is not None:
                current["peak_prob"] = max(current["peak_prob"], prob)
            elif not is_alert and current is not None:
                current["end_s"] = round(timestamp, 2)
                current["peak_prob"] = round(current["peak_prob"], 3)
                events.append(current)
                current = None

            elapsed_now = max(time.time() - t0, 1e-9)
            fps_est = (frame_idx + 1) / elapsed_now

            # Draw overlay only if we are saving video or showing a window
            if writer is not None or args.show:
                annotated = draw_overlay(frame, prob, is_alert, fps_est=fps_est)
                if writer is not None:
                    writer.write(annotated)
                if args.show:
                    cv2.imshow("Fight Detection (Live)", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # 'q' or ESC
                        break

            frame_idx += 1

    except KeyboardInterrupt:
        print("Stopped by user.")

    finally:
        if current is not None:
            current["end_s"] = round(frame_idx / fps, 2)
            current["peak_prob"] = round(current["peak_prob"], 3)
            events.append(current)
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    with open(args.log, "w") as f:
        json.dump(
            {
                "source": args.source,
                "frames": frame_idx,
                "stride": args.stride,
                "events": events,
            },
            f,
            indent=2,
        )

    elapsed = time.time() - t0
    saved_msg = "Disabled (--no-save)" if args.no_save else args.out
    print(f"Processed {frame_idx} frames in {elapsed:.2f}s ({frame_idx / max(elapsed, 1e-9):.1f} FPS)")
    print(f"Saved video: {saved_msg}   Saved log: {args.log}   Alerts: {len(events)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())