
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO


class PersonTracker:

    def __init__(
        self,
        model_name="yolo11n.pt",
        confidence=0.35,
        device=None
    ):
        self.confidence = confidence

        self.device = (
            device if device is not None
            else (0 if torch.cuda.is_available() else "cpu")
        )

        self.model = YOLO(model_name)

        print(f"YOLO loaded successfully!")
        print(f"Device: {self.device}")

    def process_frame(self, frame):

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=self.confidence,
            device=self.device,
            verbose=False
        )

        result = results[0]

        annotated_frame = result.plot()

        people = []

        if result.boxes is not None and result.boxes.id is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.int().cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()

            for box, track_id, conf in zip(
                boxes, track_ids, confidences
            ):
                people.append({
                    "track_id": track_id,
                    "bbox": box.tolist(),
                    "confidence": conf
                })

        return annotated_frame, people

    def track_video(self, video_path, output_path=None):

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(video_path)

        if output_path is None:
            output_dir = Path("outputs/tracking")
            output_dir.mkdir(parents=True, exist_ok=True)

            output_path = (
                output_dir / f"{video_path.stem}_tracked.mp4"
            )
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open video: {video_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0:
            fps = 30

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Cannot create output video")

        unique_ids = set()
        frame_count = 0

        try:
            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                annotated_frame, people = self.process_frame(frame)

                for person in people:
                    unique_ids.add(person["track_id"])

                writer.write(annotated_frame)

                frame_count += 1

                if frame_count % 100 == 0:
                    print(
                        f"Processed {frame_count} frames | "
                        f"Tracked IDs: {len(unique_ids)}"
                    )

        finally:
            cap.release()
            writer.release()

        summary = {
            "video": str(video_path),
            "output": str(output_path),
            "frames_processed": frame_count,
            "unique_person_ids": len(unique_ids),
            "person_ids": sorted(unique_ids)
        }

        print("\nTracking completed!")
        print(f"Frames: {frame_count}")
        print(f"Unique tracked persons: {len(unique_ids)}")
        print(f"Person IDs: {sorted(unique_ids)}")
        print(f"Saved to: {output_path}")

        return summary
