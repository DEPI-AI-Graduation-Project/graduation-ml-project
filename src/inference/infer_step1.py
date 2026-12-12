"""
T4.4: Speed tuning options (--device, --imgsz) and clearer FPS benchmarking
for local testing and Azure GPU runs.
"""
import argparse
import json
import math
import os
import sys
import time

import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.detection.yolo_detector import PersonDetector


class DummyPredictor:
    """Fake predictor: a smooth wave between 0 and 1, so we can see alerts start/stop."""

    def __init__(self):
        self.t = 0

    def predict(self, frame):
        self.t += 1
        return 0.5 + 0.5 * math.sin(self.t / 40.0)


def draw_person_boxes(frame, detections):
    """Draw bounding boxes and optional track_id/score for detected persons."""
    for det in detections:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        track_id = det.get("track_id")
        score = det.get("score", 0.0)

        box_color = (0, 215, 255)  # Yellow/amber in BGR
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        tag = f"ID {track_id} ({score:.2f})" if track_id is not None else f"Person ({score:.2f})"
        text_y = max(18, y1 - 8)
        cv2.putText(frame, tag, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2)
    return frame


def draw_overlay(frame, prob, is_alert, detections=None, fps_est=None):
    if detections:
        draw_person_boxes(frame, detections)

    color = (0, 0, 255) if is_alert else (0, 180, 0)  # OpenCV colors are BGR
    persons_count = len(detections) if detections is not None else 0
    label = f"{'FIGHT' if is_alert else 'No fight'}  {prob:.2f} | Persons: {persons_count}"
    if fps_est is not None:
        label += f" | {fps_est:.1f} FPS"

    cv2.rectangle(frame, (0, 0), (470, 40), (0, 0, 0), -1)
    cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    if is_alert:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)
    return frame


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video file path, webcam index (0), or rtsp:// URL")
    p.add_argument("--out", default="out.mp4", help="annotated output video")
    p.add_argument("--no-save", action="store_true", help="do not write output video (faster for live/benchmark)")
    p.add_argument("--show", action="store_true", help="show live preview window (press q or ESC to quit)")
    p.add_argument("--stride", type=int, default=1, help="run fight prediction every N frames (default: 1)")
    p.add_argument("--detect-stride", type=int, default=1, help="run person detector every N frames (default: 1)")
    p.add_argument("--no-persons", action="store_true", help="disable person detection boxes")
    p.add_argument("--yolo-model", default="yolo11n.pt", help="YOLO model path or weight name")
    p.add_argument("--yolo-conf", type=float, default=0.25, help="YOLO confidence threshold")
    p.add_argument("--device", default=None, help="device for YOLO, e.g. 0, cuda, cpu (default: auto)")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size (default: 640)")
    p.add_argument("--log", default="events.json", help="JSON event log")
    p.add_argument("--threshold", type=float, default=0.7, help="alert when prob >= this")
    return p.parse_args()


def main():
    args = parse_args()
    if args.stride < 1 or args.detect_stride < 1 or args.imgsz < 32:
        print("ERROR: --stride and --detect-stride must be >= 1, and --imgsz must be >= 32")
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
    person_detector = None
    if not args.no_persons:
        person_detector = PersonDetector(
            model_path=args.yolo_model,
            confidence=args.yolo_conf,
            image_size=args.imgsz,
            device=args.device,
        )

    events = []
    current = None
    frame_idx = 0
    last_prob = 0.0
    last_detections = []
    failed_reads = 0
    detect_time_s = 0.0
    predict_time_s = 0.0
    t0 = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_live and failed_reads < 10:
                    failed_reads += 1
                    time.sleep(0.01)
                    continue
                break

            failed_reads = 0

            if person_detector is not None and (frame_idx % args.detect_stride == 0):
                td0 = time.time()
                last_detections = person_detector.detect(frame)
                detect_time_s += time.time() - td0

            if frame_idx % args.stride == 0:
                tp0 = time.time()
                last_prob = predictor.predict(frame)
                predict_time_s += time.time() - tp0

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

            detections_to_draw = None if args.no_persons else last_detections
            if writer is not None or args.show:
                annotated = draw_overlay(
                    frame,
                    prob,
                    is_alert,
                    detections=detections_to_draw,
                    fps_est=fps_est,
                )
                if writer is not None:
                    writer.write(annotated)
                if args.show:
                    cv2.imshow("Fight Detection (Live)", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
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

    elapsed = time.time() - t0
    overall_fps = frame_idx / max(elapsed, 1e-9)
    detect_fps = (frame_idx / max(detect_time_s, 1e-9)) if detect_time_s > 0 else None

    with open(args.log, "w") as f:
        json.dump(
            {
                "source": args.source,
                "frames": frame_idx,
                "elapsed_s": round(elapsed, 3),
                "overall_fps": round(overall_fps, 2),
                "detect_time_s": round(detect_time_s, 3),
                "detect_fps": round(detect_fps, 2) if detect_fps is not None else None,
                "stride": args.stride,
                "detect_stride": args.detect_stride,
                "persons_enabled": not args.no_persons,
                "device": args.device or "auto",
                "imgsz": args.imgsz,
                "events": events,
            },
            f,
            indent=2,
        )

    saved_msg = "Disabled (--no-save)" if args.no_save else args.out
    print(f"Processed {frame_idx} frames in {elapsed:.2f}s ({overall_fps:.1f} FPS overall)")
    if detect_fps is not None:
        print(f"Detection time: {detect_time_s:.2f}s ({detect_fps:.1f} FPS equivalent)")
    print(f"Saved video: {saved_msg}   Saved log: {args.log}   Alerts: {len(events)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())