from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np


class LiveCameraSession:
    window_seconds = 5.0
    stride_seconds = 1.0
    pre_roll_seconds = 3.0
    post_roll_seconds = 3.0
    max_event_seconds = 120.0
    max_frame_bytes = 512 * 1024
    minimum_frame_interval = 0.20

    def __init__(self, predictor, session_id, output_root):
        self.predictor = predictor
        self.session_id = session_id
        self.output_root = Path(output_root)
        self.sample_count = predictor.num_frames
        self.started_at = None
        self.latest_timestamp = None
        self.last_frame_timestamp = None
        self.last_inference_timestamp = None
        self.frame_count = 0
        self.next_event_number = 1
        self.history = deque()
        self.active_event = None
        self.finished_events = deque()
        self.error = None

    def add_jpeg(self, data, timestamp):
        if not data or len(data) > self.max_frame_bytes:
            raise ValueError("Camera frame is empty or exceeds 512 KB.")
        if (
            self.last_frame_timestamp is not None
            and timestamp - self.last_frame_timestamp < self.minimum_frame_interval
        ):
            return False

        encoded = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode a camera frame.")

        height, width = frame.shape[:2]
        if width > 480:
            resized_height = max(2, round(height * 480 / width))
            frame = cv2.resize(frame, (480, resized_height))
        height, width = frame.shape[:2]
        frame = frame[:height - height % 2, :width - width % 2]
        if frame.size == 0:
            raise ValueError("Camera frame has invalid dimensions.")

        if self.started_at is None:
            self.started_at = timestamp
        self.latest_timestamp = timestamp
        self.last_frame_timestamp = timestamp
        self.frame_count += 1
        self.history.append((timestamp, frame))

        while self.history and timestamp - self.history[0][0] > (
            self.window_seconds + self.pre_roll_seconds + 2
        ):
            self.history.popleft()

        if self.active_event is not None:
            if timestamp - self.active_event["start_timestamp"] >= self.max_event_seconds:
                self._finish_active_event()
            else:
                self.active_event["frames"].append((timestamp, frame.copy()))

        return True

    def next_window(self):
        if not self.history or self.latest_timestamp is None:
            return None
        if (
            self.last_inference_timestamp is not None
            and self.latest_timestamp - self.last_inference_timestamp < self.stride_seconds
        ):
            return None

        window_start = self.latest_timestamp - self.window_seconds
        candidates = [
            item for item in self.history
            if item[0] >= window_start
        ]
        if (
            len(candidates) < self.sample_count
            or candidates[-1][0] - candidates[0][0] < self.window_seconds * 0.8
        ):
            return None

        sample_indices = np.linspace(
            0, len(candidates) - 1, self.sample_count
        ).round().astype(int)
        if len(set(sample_indices.tolist())) != self.sample_count:
            return None

        self.last_inference_timestamp = self.latest_timestamp
        return [candidates[index] for index in sample_indices]

    def record_prediction(self, prediction, probability, sampled_frames):
        latest_sample_time = sampled_frames[-1][0]
        if prediction == "FIGHT":
            if self.active_event is None:
                start_timestamp = sampled_frames[0][0]
                pre_roll_start = start_timestamp - self.pre_roll_seconds
                initial_frames = [
                    (timestamp, frame.copy())
                    for timestamp, frame in self.history
                    if timestamp >= pre_roll_start
                ]
                self.active_event = {
                    "event_number": self.next_event_number,
                    "start_timestamp": start_timestamp,
                    "end_timestamp": latest_sample_time,
                    "last_positive_timestamp": latest_sample_time,
                    "max_probability": float(probability),
                    "snapshot_frame": sampled_frames[-1][1].copy(),
                    "frames": deque(initial_frames),
                }
                self.next_event_number += 1
                status = "fight_detected"
            else:
                status = "fight_updated"
                if probability >= self.active_event["max_probability"]:
                    self.active_event["snapshot_frame"] = sampled_frames[-1][1].copy()
                self.active_event["max_probability"] = max(
                    self.active_event["max_probability"], float(probability)
                )
                self.active_event["end_timestamp"] = latest_sample_time
                self.active_event["last_positive_timestamp"] = latest_sample_time
        else:
            status = "monitoring"
            if (
                self.active_event is not None
                and latest_sample_time
                >= self.active_event["last_positive_timestamp"] + self.post_roll_seconds
            ):
                self._finish_active_event()
                status = "incident_saved"

        return status

    def _finish_active_event(self):
        if self.active_event is None:
            return
        event = self.active_event
        event["end_timestamp"] = max(
            event["start_timestamp"], event["last_positive_timestamp"]
        )
        event["start_seconds"] = max(
            0.0, event["start_timestamp"] - self.started_at
        )
        event["end_seconds"] = max(
            event["start_seconds"], event["end_timestamp"] - self.started_at
        )
        self.finished_events.append(event)
        self.active_event = None

    def finish(self):
        self._finish_active_event()
        finished = list(self.finished_events)
        self.finished_events.clear()
        return finished


def save_live_incident(session, event):
    event_number = event["event_number"]
    incident_dir = (
        session.output_root
        / "surveillance"
        / "incidents"
        / f"live_{session.session_id}_event_{event_number:03d}"
    )
    incident_dir.mkdir(parents=True, exist_ok=True)
    clip_path = incident_dir / "incident_clip.mp4"
    snapshot_path = incident_dir / "snapshot.jpg"

    frames = list(event["frames"])
    if not frames:
        raise RuntimeError("The live incident has no frames to save.")
    height, width = frames[0][1].shape[:2]
    intervals = [
        frames[index][0] - frames[index - 1][0]
        for index in range(1, len(frames))
        if frames[index][0] > frames[index - 1][0]
    ]
    fps = (
        float(np.clip(1.0 / np.median(intervals), 1.0, 15.0))
        if intervals else 4.0
    )
    writer = cv2.VideoWriter(
        str(clip_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create incident clip: {clip_path}")

    try:
        for _, frame in frames:
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            writer.write(frame)
    finally:
        writer.release()

    if not clip_path.is_file() or clip_path.stat().st_size == 0:
        raise RuntimeError("The live incident clip was not written.")

    snapshot = event["snapshot_frame"].copy()
    probability = float(event["max_probability"])
    cv2.rectangle(snapshot, (0, 0), (snapshot.shape[1], 48), (0, 0, 180), -1)
    cv2.putText(
        snapshot,
        f"FIGHT DETECTED · {probability:.0%}",
        (10, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    if not cv2.imwrite(str(snapshot_path), snapshot):
        raise RuntimeError(f"Could not save incident snapshot: {snapshot_path}")

    video_name = f"live_{session.session_id}_event_{event_number:03d}.mp4"
    duration = max(0.0, event["end_seconds"] - event["start_seconds"])
    metadata = {
        "Event_ID": event_number,
        "Status": "Fight Detected",
        "Video": video_name,
        "Start_Time": round(event["start_seconds"], 3),
        "End_Time": round(event["end_seconds"], 3),
        "Start_Timecode": _format_timestamp(event["start_seconds"]),
        "End_Timecode": _format_timestamp(event["end_seconds"]),
        "Duration": round(duration, 3),
        "Fight_Probability": round(probability, 4),
        "Severity": session.predictor.estimate_severity(probability, duration),
        "Snapshot_Path": str(snapshot_path),
        "Clip_Path": str(clip_path),
        "Involved_Persons": 0,
        "Involved_Person_IDs": [],
        "Created_At": datetime.now(timezone.utc).isoformat(),
    }
    (incident_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return {
        "id": f"live-{session.session_id}-event-{event_number:03d}",
        "video_name": video_name,
        "kind": "live_camera",
        "status": "completed",
        "prediction": "FIGHT",
        "event_count": 1,
        "events": [metadata],
        "fight_probability": probability,
        "total_fight_duration": duration,
        "created_at": metadata["Created_At"],
        "clip_path": clip_path,
        "snapshot_path": snapshot_path,
    }


def _format_timestamp(seconds):
    milliseconds = round(seconds * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return (
        f"{hours:02d}:{minutes:02d}:"
        f"{whole_seconds:02d}.{milliseconds:03d}"
    )
