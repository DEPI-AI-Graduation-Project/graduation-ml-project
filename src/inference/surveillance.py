import cv2
import csv
import torch
import numpy as np
import json
from pathlib import Path
from ultralytics import YOLO

from src.models.X3DModel import build_x3d_model


class IntelligentSurveillance:

    def __init__(
    self,
    yolo_model="yolo11n.pt",
    checkpoint_path="models/checkpoints/best_x3d_s.pth",
    confidence=0.35,
    threshold=0.5,
    image_size=160,
    num_frames=13,
    window_seconds=5.0,
    stride_seconds=1.0,
    load_detector=True
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.yolo_device = (
            0 if self.device.type == "cuda" else "cpu"
        )

        self.confidence = confidence
        self.threshold = threshold
        self.image_size = image_size
        self.num_frames = num_frames

        self.window_seconds = window_seconds
        self.stride_seconds = stride_seconds

        # -------------------------------------
        # Load YOLO
        # -------------------------------------

        if load_detector:
            print("Loading YOLO11n...")
            self.detector = YOLO(yolo_model)
        else:
            self.detector = None

        # -------------------------------------
        # Load X3D-S
        # -------------------------------------

        print("Loading X3D-S...")

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        self.checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.model = build_x3d_model(
            num_classes=2,
            pretrained=False
        ).to(self.device)

        self.model.load_state_dict(
            self.checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.class_to_idx = self.checkpoint.get(
            "class_to_idx",
            {"NonFight": 0, "Fight": 1}
        )

        self.fight_idx = self.class_to_idx.get("Fight")

        if self.fight_idx is None:
            raise ValueError(
                f"Fight class not found: {self.class_to_idx}"
            )

        print("\nSurveillance system loaded!")
        print("Device:", self.device)
        print("Classes:", self.class_to_idx)
        print("Window:", self.window_seconds, "seconds")
        print("Stride:", self.stride_seconds, "seconds")


    def preprocess_clip(self, frames):

        processed = []

        for frame in frames:

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(
                frame,
                (self.image_size, self.image_size)
            )

            processed.append(frame)

        video = np.stack(processed)

        # [T,H,W,C] -> [B,T,H,W,C]

        video = torch.from_numpy(
            video.copy()
        ).float().unsqueeze(0).to(self.device)

        # Normalize to [0,1]

        video = video / 255.0

        # [B,T,H,W,C] -> [B,C,T,H,W]

        video = video.permute(0, 4, 1, 2, 3)

        mean = torch.tensor(
            [0.45, 0.45, 0.45],
            device=self.device
        ).view(1, 3, 1, 1, 1)

        std = torch.tensor(
            [0.225, 0.225, 0.225],
            device=self.device
        ).view(1, 3, 1, 1, 1)

        video = (video - mean) / std

        return video

    @torch.inference_mode()
    def predict_clip(self, frames):

        video = self.preprocess_clip(frames)

        logits = self.model(video)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        fight_probability = float(
            probabilities[0, self.fight_idx].item()
        )

        prediction = (
            "FIGHT"
            if fight_probability >= self.threshold
            else "NON-FIGHT"
        )

        return prediction, fight_probability


    def draw_status(
        self,
        frame,
        prediction,
        probability,
        current_time=None,
        event_id=None
    ):

        _, width = frame.shape[:2]

        is_fight = prediction == "FIGHT"

        # Status background

        cv2.rectangle(
            frame,
            (0, 0),
            (width, 115),
            (0, 0, 180) if is_fight else (0, 100, 0),
            -1
        )

        # Prediction

        cv2.putText(
            frame,
            f"STATUS: {prediction}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        # Fight probability

        cv2.putText(
            frame,
            f"Fight Probability: {probability * 100:.2f}%",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # Timestamp

        if current_time is not None:

            cv2.putText(
                frame,
                f"Time: {current_time:.2f}s",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

        if is_fight:

            cv2.putText(
                frame,
                "VIOLENCE ALERT!",
                (width - 290, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            if event_id is not None:

                cv2.putText(
                    frame,
                    f"EVENT ID: {event_id}",
                    (width - 290, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

        return frame


    def create_windows(self, total_frames, fps):

        window_frames = max(
            1,
            round(fps * self.window_seconds)
        )

        stride_frames = max(
            1,
            round(fps * self.stride_seconds)
        )

        if total_frames <= window_frames:

            window_starts = [0]

        else:

            window_starts = list(
                range(
                    0,
                    total_frames - window_frames + 1,
                    stride_frames
                )
            )

            last_start = total_frames - window_frames

            if window_starts[-1] != last_start:
                window_starts.append(last_start)

        windows = []

        for start in window_starts:

            end = min(
                start + window_frames,
                total_frames
            )

            sample_indices = np.linspace(
                start,
                end - 1,
                self.num_frames
            ).astype(int)

            windows.append({

                "start": start,
                "end": end,

                # Preserve duplicate sample positions
                "frames": [None] * self.num_frames,

                "person_ids": set()

            })

        # Map each frame to its window and sample position

        frame_to_samples = {}

        for window_idx, window in enumerate(windows):

            sample_indices = np.linspace(
                window["start"],
                window["end"] - 1,
                self.num_frames
            ).astype(int)

            for position, frame_idx in enumerate(sample_indices):

                frame_to_samples.setdefault(
                    int(frame_idx), []
                ).append(
                    (window_idx, position)
                )

        return windows, frame_to_samples



    def group_fight_events(self, window_results):

        events = []

        current_event = None
        previous_fight_window = None

        for item in window_results:

            if item["prediction"] == "FIGHT":

                is_continuous = (
                    current_event is not None
                    and previous_fight_window is not None
                    and item["window"] == previous_fight_window + 1
                )

                if not is_continuous:

                    if current_event is not None:
                        events.append(current_event)

                    current_event = {

                        "start": item["start"],
                        "end": item["end"],

                        "max_probability": item["probability"],

                        "person_ids": set(item["person_ids"]),

                        "windows": [item["window"]]

                    }

                else:

                    current_event["end"] = item["end"]

                    current_event["max_probability"] = max(
                        current_event["max_probability"],
                        item["probability"]
                    )

                    current_event["person_ids"].update(
                        item["person_ids"]
                    )

                    current_event["windows"].append(
                        item["window"]
                    )

                previous_fight_window = item["window"]

            else:

                if current_event is not None:

                    events.append(current_event)

                    current_event = None

                previous_fight_window = None

        if current_event is not None:
            events.append(current_event)

        return events

    # =========================================
    # TIMESTAMP FORMATTER
    # =========================================

    @staticmethod
    def format_timestamp(seconds):
        """
        Convert video-relative seconds to HH:MM:SS.mmm.
        Example: 125.347 -> 00:02:05.347
        """
        total_milliseconds = max(0, round(float(seconds) * 1000))

        hours, remainder = divmod(total_milliseconds, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        whole_seconds, milliseconds = divmod(remainder, 1000)

        return (
            f"{hours:02d}:{minutes:02d}:"
            f"{whole_seconds:02d}.{milliseconds:03d}"
        )

    # =========================================
    # INCIDENT PERSON ANALYSIS
    # =========================================

    def identify_involved_persons(
        self,
        event,
        tracks_by_frame,
        fps
    ):
        """
        Estimate candidate fight participants from repeated proximity.

        IMPORTANT:
        This is a spatial heuristic, not proof of physical participation.
        X3D classifies the clip as Fight/Non-Fight; it does not identify
        the exact people involved. Pose/motion interaction analysis can
        improve this in a later version.
        """
        from collections import Counter
        from itertools import combinations

        start_frame = max(0, int(event["start"] * fps))
        end_frame = max(start_frame + 1, int(np.ceil(event["end"] * fps)))

        pair_counts = Counter()

        for frame_idx in range(start_frame, end_frame):
            tracks = tracks_by_frame.get(frame_idx, [])

            if len(tracks) < 2:
                continue

            for track_a, track_b in combinations(tracks, 2):
                id_a = int(track_a["person_id"])
                id_b = int(track_b["person_id"])

                if id_a == id_b:
                    continue

                box_a = np.asarray(track_a["bbox"], dtype=np.float32)
                box_b = np.asarray(track_b["bbox"], dtype=np.float32)

                center_a = np.array([
                    (box_a[0] + box_a[2]) / 2.0,
                    (box_a[1] + box_a[3]) / 2.0
                ])
                center_b = np.array([
                    (box_b[0] + box_b[2]) / 2.0,
                    (box_b[1] + box_b[3]) / 2.0
                ])

                height_a = max(1.0, float(box_a[3] - box_a[1]))
                height_b = max(1.0, float(box_b[3] - box_b[1]))
                average_person_height = (height_a + height_b) / 2.0

                distance = float(np.linalg.norm(center_a - center_b))

                # Repeated close interaction is treated as a candidate signal.
                if distance <= 1.0 * average_person_height:
                    pair_counts[tuple(sorted((id_a, id_b)))] += 1

        event_frame_count = max(1, end_frame - start_frame)
        min_interaction_frames = max(3, int(np.ceil(event_frame_count * 0.08)))

        involved_ids = set()
        for (person_a, person_b), count in pair_counts.items():
            if count >= min_interaction_frames:
                involved_ids.add(person_a)
                involved_ids.add(person_b)

        return sorted(involved_ids)

    @staticmethod
    def estimate_severity(probability, duration):
        """Rule-based initial severity estimate; not a trained severity model."""
        if probability >= 0.85 or duration >= 10.0:
            return "High"
        if probability >= 0.65 or duration >= 4.0:
            return "Medium"
        return "Low"

    def enrich_events_with_person_info(
        self,
        events,
        tracks_by_frame,
        fps,
        total_frames
    ):
        """Attach event-visible, snapshot-visible and candidate participant IDs."""
        for event in events:
            # IDs seen anywhere inside the windows grouped into this event.
            event["all_visible_person_ids"] = sorted(
                int(person_id) for person_id in event.get("person_ids", set())
            )

            midpoint_seconds = (event["start"] + event["end"]) / 2.0
            snapshot_frame = int(midpoint_seconds * fps)
            snapshot_frame = min(max(snapshot_frame, 0), total_frames - 1)

            snapshot_tracks = tracks_by_frame.get(snapshot_frame, [])
            event["snapshot_person_ids"] = sorted({
                int(track["person_id"]) for track in snapshot_tracks
            })

            event["involved_person_ids"] = self.identify_involved_persons(
                event=event,
                tracks_by_frame=tracks_by_frame,
                fps=fps
            )

            event["severity"] = self.estimate_severity(
                event["max_probability"],
                event["end"] - event["start"]
            )

        return events

    # Save incident evidence (annotated video, snapshot, metadata) for detected fight events

    def save_incident_evidence(
        self,
        annotated_video_path,
        events,
        video_name,
        fps,
        evidence_root,
        pre_seconds=3.0,
        post_seconds=3.0
    ):
        """
        Save an annotated video clip, snapshot and JSON metadata
        for every detected fight incident.
        """

        evidence_root = Path(evidence_root)
        evidence_root.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(annotated_video_path))

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open evidence source: {annotated_video_path}"
            )

        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if source_fps > 0:
            fps = source_fps

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or total_frames <= 0:
            cap.release()
            raise RuntimeError("Invalid evidence video properties")

        evidence_records = []

        for event_idx, event in enumerate(events, start=1):

            event_dir = (
                evidence_root /
                f"{Path(video_name).stem}_event_{event_idx:03d}"
            )
            event_dir.mkdir(parents=True, exist_ok=True)

            snapshot_path = event_dir / "snapshot.jpg"
            clip_path = event_dir / "incident_clip.mp4"
            metadata_path = event_dir / "metadata.json"

            # Include context before and after the incident
            start_frame = max(
                0,
                int((event["start"] - pre_seconds) * fps)
            )

            end_frame = min(
                total_frames,
                int(np.ceil(
                    (event["end"] + post_seconds) * fps
                ))
            )

            # Snapshot from the middle of the detected incident
            snapshot_frame = int(
                ((event["start"] + event["end"]) / 2) * fps
            )

            snapshot_frame = min(
                max(snapshot_frame, start_frame),
                end_frame - 1
            )

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            writer = cv2.VideoWriter(
                str(clip_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                )
            )

            if not writer.isOpened():
                writer.release()
                cap.release()
                raise RuntimeError(
                    f"Cannot create incident clip: {clip_path}"
                )

            current_frame = start_frame
            frames_written = 0

            try:
                while current_frame < end_frame:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    if current_frame == snapshot_frame:
                        snapshot_saved = cv2.imwrite(
                            str(snapshot_path),
                            frame
                        )
                        if not snapshot_saved:
                            print(f"Warning: Could not save snapshot: {snapshot_path}")

                    writer.write(frame)

                    frames_written += 1
                    current_frame += 1

            finally:
                writer.release()

            # Fallback snapshot extraction
            if not snapshot_path.exists():

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    snapshot_frame
                )

                ret, frame = cap.read()

                if ret:
                    snapshot_saved = cv2.imwrite(
                        str(snapshot_path),
                        frame
                    )
                    if not snapshot_saved:
                        print(f"Warning: Could not save snapshot: {snapshot_path}")

            if frames_written == 0:
                clip_path.unlink(missing_ok=True)

            metadata = {

                "Event_ID": event_idx,
                "Status": "Fight Detected",
                "Video": video_name,

                "Start_Time": round(event["start"], 3),
                "Start_Timecode": self.format_timestamp(
                    event["start"]
                ),

                "End_Time": round(event["end"], 3),
                "End_Timecode": self.format_timestamp(
                    event["end"]
                ),

                "Duration": round(
                    event["end"] - event["start"], 3
                ),

                "Fight_Probability": round(
                    event["max_probability"], 4
                ),

                # All IDs seen in the temporal windows classified as this event.
                "All_Visible_Person_IDs": event.get(
                    "all_visible_person_ids", sorted(event["person_ids"])
                ),

                # IDs actually detected in the saved snapshot frame.
                "Snapshot_Person_IDs": event.get("snapshot_person_ids", []),

                # Candidate participants estimated using repeated proximity.
                "Involved_Person_IDs": event.get("involved_person_ids", []),
                "Involved_Persons": len(event.get("involved_person_ids", [])),
                "Severity": event.get("severity", "Unknown"),

                # Backward-compatible fields retained for existing notebooks.
                "Person_IDs": sorted(event["person_ids"]),
                "Tracked_Persons": len(event["person_ids"]),

                "Context_Before_Seconds": pre_seconds,
                "Context_After_Seconds": post_seconds,

                "Snapshot_Status": "Saved" if snapshot_path.exists() else "Not Saved",
                "Video_Clip_Status": "Saved" if clip_path.exists() else "Not Saved",

                "Snapshot_Path": str(snapshot_path)
                    if snapshot_path.exists() else None,

                "Clip_Path": str(clip_path)
                    if clip_path.exists() else None
            }

            with open(
                metadata_path,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    metadata,
                    f,
                    indent=4,
                    ensure_ascii=False
                )

            # Attach evidence paths to the event
            event["evidence_dir"] = str(event_dir)
            event["snapshot_path"] = metadata["Snapshot_Path"] or ""
            event["clip_path"] = metadata["Clip_Path"] or ""
            event["metadata_path"] = str(metadata_path)

            evidence_records.append(metadata)

            print(f"\nIncident Evidence Saved: Event {event_idx}")
            print("Snapshot:", snapshot_path)
            print("Clip:", clip_path)
            print("Metadata:", metadata_path)

        cap.release()

        return evidence_records

    
    # =========================================
    # SAVE EVENTS CSV
    # =========================================

    def save_events_csv(self, events, video_path, events_csv):

        fieldnames = [
            "Video",
            "Event_ID",
            "Status",
            "Start_Time",
            "Start_Timecode",
            "End_Time",
            "End_Timecode",
            "Duration",
            "Fight_Probability",
            "Tracked_Persons",
            "Person_IDs",
            "All_Visible_Person_IDs",
            "Snapshot_Person_IDs",
            "Involved_Person_IDs",
            "Involved_Persons",
            "Severity",
            "Snapshot_Status",
            "Video_Clip_Status",
            "Evidence_Dir",
            "Snapshot_Path",
            "Clip_Path",
            "Metadata_Path"
        ]

        event_rows = []

        for event_idx, event in enumerate(events, start=1):

            duration = event["end"] - event["start"]

            event_rows.append({

                "Video": video_path.name,

                "Event_ID": event_idx,
                "Status": "Fight Detected",

                # Numeric video-relative time in seconds
                "Start_Time": round(event["start"], 3),

                # Human-readable video-relative timecode
                "Start_Timecode": self.format_timestamp(event["start"]),

                "End_Time": round(event["end"], 3),

                "End_Timecode": self.format_timestamp(event["end"]),

                "Duration": round(duration, 3),

                "Fight_Probability": round(
                    event["max_probability"], 4
                ),

                "Tracked_Persons": len(event["person_ids"]),

                "Person_IDs": str(
                    sorted(event["person_ids"])
                ),

                "All_Visible_Person_IDs": str(
                    event.get("all_visible_person_ids", sorted(event["person_ids"]))
                ),

                "Snapshot_Person_IDs": str(
                    event.get("snapshot_person_ids", [])
                ),

                "Involved_Person_IDs": str(
                    event.get("involved_person_ids", [])
                ),

                "Involved_Persons": len(
                    event.get("involved_person_ids", [])
                ),

                "Severity": event.get("severity", "Unknown"),

                "Snapshot_Status": "Saved" if event.get("snapshot_path") else "Not Saved",
                "Video_Clip_Status": "Saved" if event.get("clip_path") else "Not Saved",

                "Evidence_Dir": event.get("evidence_dir",""),
                "Snapshot_Path": event.get("snapshot_path",""),
                "Clip_Path": event.get("clip_path",""),
                "Metadata_Path": event.get("metadata_path","")

            })

        with open(
            events_csv,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(event_rows)

        return event_rows


    def process_video(
        self,
        video_path,
        output_path=None
    ):

        if self.detector is None:
            raise RuntimeError("The YOLO person detector is not loaded.")

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(video_path)



        output_dir = Path("outputs/surveillance")

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        if output_path is None:

            output_path = (
                output_dir /
                f"{video_path.stem}_surveillance.mp4"
            )

        else:

            output_path = Path(output_path)

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

        events_csv = (
            output_dir /
            f"{video_path.stem}_events.csv"
        )

        temp_path = output_path.with_name(
            output_path.stem + "_tracking_temp.mp4"
        )


        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():

            raise RuntimeError(
                f"Cannot open video: {video_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0:
            fps = 30

        if total_frames <= 0:

            cap.release()

            raise RuntimeError(
                "Invalid video frame count"
            )


        windows, frame_to_samples = self.create_windows(
            total_frames,
            fps
        )

        window_end_map = {}

        for idx, window in enumerate(windows):

            window_end_map.setdefault(
                window["end"] - 1, []
            ).append(idx)

        window_results = []

        active_windows = []

        next_window = 0


        writer = cv2.VideoWriter(
            str(temp_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():

            cap.release()

            raise RuntimeError(
                "Cannot create temporary video"
            )

        frame_count = 0

        unique_ids = set()

        # Compact per-frame tracking records (IDs + bounding boxes).
        # Used later to identify snapshot-visible and candidate involved IDs.
        tracks_by_frame = {}

        print("\nStarting Person Detection & Tracking...")

        print(
            f"Total Frames: {total_frames} "
            f"| FPS: {fps:.2f}"
        )

        print(
            f"Temporal Windows: {len(windows)}"
        )


        try:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break


                results = self.detector.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    conf=self.confidence,
                    device=self.yolo_device,
                    verbose=False
                )

                result = results[0]

                annotated_frame = result.plot()



                frame_ids = set()
                frame_tracks = []

                if (
                    result.boxes is not None
                    and result.boxes.id is not None
                    and result.boxes.xyxy is not None
                ):
                    ids = (
                        result.boxes.id
                        .int()
                        .cpu()
                        .tolist()
                    )

                    boxes = (
                        result.boxes.xyxy
                        .cpu()
                        .numpy()
                    )

                    for person_id, box in zip(ids, boxes):
                        person_id = int(person_id)
                        frame_ids.add(person_id)
                        frame_tracks.append({
                            "person_id": person_id,
                            "bbox": box.astype(float).tolist()
                        })

                    unique_ids.update(frame_ids)

                # Keep one lightweight tracking record per original frame.
                tracks_by_frame[frame_count] = frame_tracks

                while (
                    next_window < len(windows)
                    and windows[next_window]["start"] <= frame_count
                ):

                    active_windows.append(next_window)

                    next_window += 1

                # Remove finished windows

                active_windows = [
                    idx
                    for idx in active_windows
                    if windows[idx]["end"] > frame_count
                ]

                for idx in active_windows:

                    windows[idx]["person_ids"].update(
                        frame_ids
                    )

                # ---------------------------------
                # Collect X3D Sample Frames
                # ---------------------------------

                if frame_count in frame_to_samples:

                    for window_idx, position in frame_to_samples[frame_count]:

                        windows[window_idx]["frames"][position] = (
                            frame.copy()
                        )

                # ---------------------------------
                # Classify Completed Windows
                # ---------------------------------

                completed_indices = window_end_map.get(
                    frame_count,
                    []
                )

                for window_idx in completed_indices:

                    window = windows[window_idx]

                    sampled_frames = window["frames"]

                    if any(
                        sample is None
                        for sample in sampled_frames
                    ):

                        raise RuntimeError(
                            f"Missing frames in window {window_idx}"
                        )

                    prediction, probability = self.predict_clip(
                        sampled_frames
                    )

                    window_results.append({

                        "window": window_idx,

                        "start": window["start"] / fps,

                        "end": window["end"] / fps,

                        "prediction": prediction,

                        "probability": probability,

                        "person_ids": set(
                            window["person_ids"]
                        )

                    })

                    # Release sampled frames from memory

                    window["frames"] = None

                    print(
                        f"Window {window_idx + 1}/{len(windows)} "
                        f"| {window['start'] / fps:.2f}s - "
                        f"{window['end'] / fps:.2f}s "
                        f"| {prediction} "
                        f"| Probability: {probability:.2%}"
                    )

                # ---------------------------------
                # Save Annotated Frame
                # ---------------------------------

                writer.write(annotated_frame)

                frame_count += 1

                if frame_count % 100 == 0:

                    print(
                        f"Processed {frame_count}/{total_frames} "
                        f"| Unique IDs: {len(unique_ids)}"
                    )

        finally:

            cap.release()

            writer.release()

        # =====================================
        # VALIDATION
        # =====================================

        if frame_count != total_frames:

            temp_path.unlink(missing_ok=True)

            raise RuntimeError(
                f"Expected {total_frames} frames, "
                f"got {frame_count}"
            )

        if len(window_results) != len(windows):

            temp_path.unlink(missing_ok=True)

            raise RuntimeError(
                "Not all temporal windows were classified"
            )

        window_results.sort(
            key=lambda item: item["window"]
        )

        # =====================================
        # GROUP FIGHT EVENTS
        # =====================================

        print("\nGrouping Fight Events...")

        events = self.group_fight_events(
            window_results
        )

        # Add IDs visible in the event/snapshot and estimate participants.
        events = self.enrich_events_with_person_info(
            events=events,
            tracks_by_frame=tracks_by_frame,
            fps=fps,
            total_frames=total_frames
        )

        # =====================================
        # OVERALL PREDICTION
        # =====================================

        prediction = (
            "FIGHT"
            if events
            else "NON-FIGHT"
        )

        probability = max(
            (
                item["probability"]
                for item in window_results
            ),
            default=0.0
        )

        total_fight_duration = sum(
            event["end"] - event["start"]
            for event in events
        )

        # PRINT SURVEILLANCE REPORT
        # =====================================

        print("\n========== SURVEILLANCE RESULT ==========")

        print("Video:", video_path.name)

        print("Prediction:", prediction)

        print(
            f"Maximum Fight Probability: {probability:.2%}"
        )

        print(
            "Unique Tracked Persons:",
            len(unique_ids)
        )

        print(
            "Total Fight Events:",
            len(events)
        )

        print(
            f"Total Fight Duration: "
            f"{total_fight_duration:.2f}s"
        )

        for idx, event in enumerate(events, start=1):

            print(f"\n========== EVENT {idx} ==========")

            print(
                f"Start: {event['start']:.2f}s"
            )

            print(
                f"End: {event['end']:.2f}s"
            )

            print(
                f"Duration: "
                f"{event['end'] - event['start']:.2f}s"
            )

            print(
                f"Tracked Persons in Fight Windows: "
                f"{len(event['all_visible_person_ids'])}"
            )

            print("All Visible Person IDs:", event["all_visible_person_ids"])
            print("Snapshot Person IDs:", event["snapshot_person_ids"])
            print("Candidate Involved Person IDs:", event["involved_person_ids"])
            print("Candidate Involved Persons:", len(event["involved_person_ids"]))
            print("Severity:", event["severity"])

            print(
                f"Fight Probability: "
                f"{event['max_probability']:.2%}"
            )

        # =====================================
        # FINAL VIDEO GENERATION
        # =====================================

        print("\nCreating Final Surveillance Video...")

        temp_cap = cv2.VideoCapture(
            str(temp_path)
        )

        final_writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if (
            not temp_cap.isOpened()
            or not final_writer.isOpened()
        ):

            temp_cap.release()

            final_writer.release()

            temp_path.unlink(missing_ok=True)

            raise RuntimeError(
                "Cannot create final output video"
            )

        output_frame_idx = 0

        try:

            while True:

                ret, frame = temp_cap.read()

                if not ret:
                    break

                current_time = output_frame_idx / fps

                # Find active event

                active_event = next(
                    (
                        (idx, event)
                        for idx, event in enumerate(events, start=1)
                        if (
                            event["start"]
                            <= current_time
                            < event["end"]
                        )
                    ),
                    None
                )

                if active_event is not None:

                    event_id, event = active_event

                    frame_prediction = "FIGHT"

                    frame_probability = (
                        event["max_probability"]
                    )

                else:

                    event_id = None

                    frame_prediction = "NON-FIGHT"

                    frame_probability = 0.0

                # Draw final status

                frame = self.draw_status(
                    frame,
                    frame_prediction,
                    frame_probability,
                    current_time=current_time,
                    event_id=event_id
                )

                final_writer.write(frame)

                output_frame_idx += 1

        finally:

            temp_cap.release()

            final_writer.release()

            temp_path.unlink(missing_ok=True)

        # =====================================
        # SAVE INCIDENT EVIDENCE
        # =====================================

        print("\nSaving Incident Evidence...")

        evidence_records = self.save_incident_evidence(
            annotated_video_path=output_path,
            events=events,
            video_name=video_path.name,
            fps=fps,
            evidence_root=output_dir / "incidents",
            pre_seconds=3.0,
            post_seconds=3.0
        )

        # =====================================
        # SAVE EVENTS CSV (after evidence paths exist)
        # =====================================

        event_rows = self.save_events_csv(
            events,
            video_path,
            events_csv
        )

        # =====================================
        # FINAL SUMMARY
        # =====================================

        summary = {

            "video": str(video_path),

            "output": str(output_path),

            "events_csv": str(events_csv),

            "frames_processed": frame_count,

            "unique_person_ids": len(unique_ids),

            "person_ids": sorted(unique_ids),

            "prediction": prediction,

            "fight_probability": probability,

            "event_count": len(events),

            "total_fight_duration": total_fight_duration,

            "events": event_rows,

            "evidence": evidence_records

        }

        print("\n========== PROCESSING COMPLETED ==========")

        print("Output Video:", output_path)

        print("Events CSV:", events_csv)

        print("Prediction:", prediction)

        print("Fight Events:", len(events))

        print(
            f"Total Fight Duration: "
            f"{total_fight_duration:.2f}s"
        )

        return summary
