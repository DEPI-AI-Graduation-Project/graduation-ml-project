import asyncio
import importlib.util
import hashlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from LLMS.api.main import app


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path(__file__).resolve().parent / "static"
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "RWF-2000"
SAMPLE_VIDEO_ROOT = PROJECT_ROOT / "test_video"
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "best_x3d_s.pth"
YOLO_PATH = PROJECT_ROOT / "yolo11n.pt"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
UPLOAD_ROOT = OUTPUT_ROOT / "surveillance" / "uploads"
VIDEO_INDEX_PATH = OUTPUT_ROOT / "surveillance" / "processed_videos.json"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 200 * 1024 * 1024

app.mount("/assets", StaticFiles(directory=str(STATIC_ROOT)), name="assets")

logger = logging.getLogger(__name__)
_jobs = {}
_jobs_lock = threading.Lock()
_video_cache_lock = threading.Lock()
_live_camera_connection_lock = threading.Lock()
_live_surveillance_lock = threading.Lock()
_live_surveillance = None


@app.get("/", include_in_schema=False)
def web_home():
    return FileResponse(STATIC_ROOT / "index.html")


def _count_videos(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(
        1 for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def _dataset_summary():
    result = {"total": 0, "splits": {}}
    for split in ("train", "val"):
        classes = {}
        for label in ("Fight", "NonFight"):
            count = _count_videos(DATASET_ROOT / split / label)
            classes[label] = count
            result["total"] += count
        result["splits"][split] = classes
    return result


def _artifact_url(path_value):
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    try:
        relative = path.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        return None
    return "/api/artifacts/" + relative.as_posix()


def _load_incidents():
    roots = [
        OUTPUT_ROOT / "surveillance" / "incidents",
        PROJECT_ROOT / "notebooks" / "outputs" / "surveillance" / "incidents",
    ]
    incidents = []
    seen = set()
    for root in roots:
        if not root.is_dir():
            continue
        for metadata_path in root.rglob("metadata.json"):
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            key = (
                str(metadata.get("Video", "")),
                str(metadata.get("Event_ID", "")),
                str(metadata.get("Start_Time", "")),
            )
            if key in seen:
                continue
            seen.add(key)
            metadata["metadata_url"] = _artifact_url(metadata_path)
            metadata["snapshot_url"] = _artifact_url(metadata.get("Snapshot_Path"))
            metadata["clip_url"] = _artifact_url(metadata.get("Clip_Path"))
            metadata["_modified"] = metadata_path.stat().st_mtime
            incidents.append(metadata)
    incidents.sort(key=lambda item: item["_modified"], reverse=True)
    for incident in incidents:
        incident.pop("_modified", None)
    return incidents


def _update_video_record(video_id: str, **updates):
    VIDEO_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _jobs_lock:
        try:
            records = json.loads(VIDEO_INDEX_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            records = []
        record = next((item for item in records if item.get("id") == video_id), None)
        if record is None:
            record = {"id": video_id}
            records.append(record)
        record.update(updates)
        temporary_path = VIDEO_INDEX_PATH.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        temporary_path.replace(VIDEO_INDEX_PATH)


def _load_recent_videos():
    try:
        records = json.loads(VIDEO_INDEX_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        records = []
    known_names = {item.get("video_name") for item in records}
    known_ids = {item.get("id") for item in records}
    incident_records = _load_incidents()

    surveillance_root = OUTPUT_ROOT / "surveillance"
    if surveillance_root.is_dir():
        for output_path in surveillance_root.glob("*_surveillance.mp4"):
            output_id = output_path.name.removesuffix("_surveillance.mp4")
            video_name = output_id + ".mp4"
            if video_name in known_names or output_id in known_ids:
                continue
            sample_path = next(
                (SAMPLE_VIDEO_ROOT / f"{Path(video_name).stem}{suffix}"
                 for suffix in VIDEO_EXTENSIONS
                 if (SAMPLE_VIDEO_ROOT / f"{Path(video_name).stem}{suffix}").is_file()),
                None,
            )
            events = [
                event for event in incident_records
                if event.get("Video") == video_name
            ]
            records.append({
                "id": f"legacy-{output_path.stem}",
                "video_name": video_name,
                "kind": "surveillance",
                "status": "completed",
                "prediction": "FIGHT" if events else "NON-FIGHT",
                "event_count": len(events),
                "events": events,
                "source_url": f"/api/samples/{sample_path.name}" if sample_path else _artifact_url(output_path),
                "output_url": _artifact_url(output_path),
                "created_at": datetime.fromtimestamp(output_path.stat().st_mtime, timezone.utc).isoformat(),
            })
            known_names.add(video_name)
    for record in records:
        if record.get("events"):
            continue
        matching_events = [
            event for event in incident_records
            if event.get("Video") == record.get("video_name")
        ]
        if matching_events:
            record["events"] = matching_events
            record["event_count"] = len(matching_events)
            record["prediction"] = "FIGHT"
            record["fight_probability"] = max(
                (float(event.get("Fight_Probability", 0)) for event in matching_events),
                default=0.0,
            )
    records.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return records


def _runtime_status():
    modules = {
        "PyTorch": "torch",
        "OpenCV": "cv2",
        "YOLO tracking": "ultralytics",
        "LLM client": "openai",
        "Incident vector search": "chromadb",
        "Embeddings": "sentence_transformers",
    }
    llm_key_configured = bool(os.getenv("LLM_API_KEY"))
    try:
        from LLMS.config import settings

        llm_key_configured = bool(settings.LLM_API_KEY)
    except ImportError:
        pass
    return {
        "dependencies": {
            label: importlib.util.find_spec(module) is not None
            for label, module in modules.items()
        },
        "models": {
            "X3D-S checkpoint": CHECKPOINT_PATH.is_file(),
            "YOLO11n weights": YOLO_PATH.is_file(),
        },
        "active_models": 1 if CHECKPOINT_PATH.is_file() else 0,
        "llm_api_key_configured": llm_key_configured,
        "dataset": DATASET_ROOT.is_dir(),
    }


def _notebook_sections():
    return [
        {"title": "RWF-2000 data inventory", "detail": "Train/validation splits, Fight/NonFight counts, video validity, frame rates, resolution and file sizes."},
        {"title": "Video preprocessing", "detail": "Frame extraction, resizing, normalization, sampled clips and augmentation checks."},
        {"title": "X3D-S experiments", "detail": "Short-clip action recognition, transfer learning, evaluation and checkpoint selection."},
        {"title": "Person tracking", "detail": "YOLO person detection with persistent ByteTrack IDs and per-video summaries."},
        {"title": "Incident evidence", "detail": "Time-window fight detection, severity estimates, annotated video, snapshots and incident clips."},
    ]


@app.get("/api/dashboard")
def dashboard():
    incidents = _load_incidents()
    dataset = _dataset_summary()
    videos = _load_recent_videos()
    return {
        "dataset": dataset,
        "incident_count": len(videos),
        "recent_incidents": incidents[:8],
        "recent_videos": videos,
        "evaluation": {"model": "X3D-S", "accuracy": 0.87},
        "runtime": _runtime_status(),
        "notebook_sections": _notebook_sections(),
    }


@app.get("/api/videos")
def sample_videos():
    if not SAMPLE_VIDEO_ROOT.is_dir():
        return {"videos": []}
    videos = [
        {"name": path.name, "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
         "url": f"/api/samples/{path.name}"}
        for path in SAMPLE_VIDEO_ROOT.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    videos.sort(key=lambda item: item["name"].lower())
    return {"videos": videos}


@app.get("/api/samples/{name}")
def get_sample_video(name: str):
    candidate = (SAMPLE_VIDEO_ROOT / Path(name).name).resolve()
    if candidate.parent != SAMPLE_VIDEO_ROOT.resolve() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Sample video not found.")
    if candidate.suffix.lower() not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported video format.")
    return FileResponse(candidate)


@app.get("/api/artifacts/{artifact_path:path}")
def get_artifact(artifact_path: str):
    candidate = (PROJECT_ROOT / artifact_path).resolve()
    allowed_roots = (
        OUTPUT_ROOT.resolve(),
        (PROJECT_ROOT / "notebooks" / "outputs").resolve(),
    )
    if not any(candidate == root or root in candidate.parents for root in allowed_roots):
        raise HTTPException(status_code=404, detail="Artifact not found")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    if candidate.suffix.lower() in VIDEO_EXTENSIONS:
        candidate = _browser_playable_video(candidate)
    return FileResponse(candidate)


def _browser_playable_video(source: Path) -> Path:
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail="Install imageio-ffmpeg to play processed videos in the browser.",
        ) from error

    identity = f"{source.resolve()}:{source.stat().st_size}:{source.stat().st_mtime_ns}"
    cache_name = hashlib.sha256(identity.encode("utf-8")).hexdigest() + ".mp4"
    cache_dir = OUTPUT_ROOT / "surveillance" / ".playback"
    playable = cache_dir / cache_name
    with _video_cache_lock:
        if playable.is_file():
            return playable

        cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = cache_dir / f"{cache_name}.{uuid.uuid4().hex}.tmp.mp4"
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y", "-loglevel", "error", "-i", str(source),
            "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
            str(temporary),
        ]
        try:
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=180,
            )
            temporary.replace(playable)
        except subprocess.CalledProcessError as error:
            temporary.unlink(missing_ok=True)
            details = error.stderr.strip() or "FFmpeg could not transcode this video."
            raise HTTPException(status_code=500, detail=details) from error
        except subprocess.TimeoutExpired as error:
            temporary.unlink(missing_ok=True)
            raise HTTPException(status_code=504, detail="Video conversion timed out.") from error
        return playable


async def _select_video(file: Optional[UploadFile], sample_video: Optional[str]):
    if file is not None and sample_video:
        raise HTTPException(status_code=400, detail="Choose a sample video or upload a file, not both.")
    if sample_video:
        candidate = (SAMPLE_VIDEO_ROOT / Path(sample_video).name).resolve()
        if candidate.parent != SAMPLE_VIDEO_ROOT.resolve() or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Sample video not found.")
        if candidate.suffix.lower() not in VIDEO_EXTENSIONS:
            raise HTTPException(status_code=415, detail="Unsupported video format.")
        UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
        stored_path = UPLOAD_ROOT / f"{uuid.uuid4().hex}_{candidate.name}"
        shutil.copy2(candidate, stored_path)
        return stored_path, candidate.name
    if file is None or not file.filename:
        raise HTTPException(status_code=400, detail="Select a sample video or upload a video file.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Supported formats: MP4, AVI, MOV and MKV.")

    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    original_name = Path(file.filename).name
    destination = UPLOAD_ROOT / f"{uuid.uuid4().hex}_{original_name}"
    total_bytes = 0
    try:
        with destination.open("wb") as target:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video uploads are limited to 200 MB.")
                target.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    if total_bytes == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded video is empty.")
    return destination, original_name


def _run_video_job(job_id: str, kind: str, video_path: Path):
    with _jobs_lock:
        _jobs[job_id]["status"] = "running"
        _jobs[job_id]["started_at"] = datetime.now(timezone.utc).isoformat()
    _update_video_record(job_id, status="running")
    try:
        if kind == "surveillance":
            from src.inference.surveillance import IntelligentSurveillance

            output_path = OUTPUT_ROOT / "surveillance" / f"{job_id}_surveillance.mp4"
            system = IntelligentSurveillance(
                yolo_model=str(YOLO_PATH),
                checkpoint_path=str(CHECKPOINT_PATH),
            )
            result = system.process_video(video_path, output_path=output_path)
            result["output_url"] = _artifact_url(output_path)
            for event in result.get("events", []):
                event["snapshot_url"] = _artifact_url(event.get("Snapshot_Path"))
                event["clip_url"] = _artifact_url(event.get("Clip_Path"))
            result["events_csv_url"] = _artifact_url(result.get("events_csv"))
            result["source_url"] = _artifact_url(video_path)
        else:
            from src.tracking.person_tracker import PersonTracker

            output_path = OUTPUT_ROOT / "tracking" / f"{job_id}_tracked.mp4"
            tracker = PersonTracker(model_name=str(YOLO_PATH), confidence=0.35)
            result = tracker.track_video(video_path, output_path=output_path)
            result["output_url"] = _artifact_url(output_path)
            result["source_url"] = _artifact_url(video_path)

        with _jobs_lock:
            _jobs[job_id].update(
                status="completed",
                result=result,
                completed_at=datetime.now(timezone.utc).isoformat(),
            )
        _update_video_record(
            job_id,
            status="completed",
            prediction=result.get("prediction", "Tracked"),
            event_count=result.get("event_count", 0),
            fight_probability=result.get("fight_probability"),
            total_fight_duration=result.get("total_fight_duration", 0),
            unique_person_ids=result.get("person_ids", []),
            events=result.get("events", []),
            result_url=result.get("output_url"),
            source_url=result.get("source_url"),
        )
    except Exception as error:
        with _jobs_lock:
            _jobs[job_id].update(
                status="failed",
                error=f"{type(error).__name__}: {error}",
                completed_at=datetime.now(timezone.utc).isoformat(),
            )
        _update_video_record(job_id, status="failed", error=f"{type(error).__name__}: {error}")


async def _start_video_job(kind: str, file: Optional[UploadFile], sample_video: Optional[str], background_tasks: BackgroundTasks):
    video_path, original_name = await _select_video(file, sample_video)
    job_id = uuid.uuid4().hex
    source_url = _artifact_url(video_path)
    with _jobs_lock:
        _jobs[job_id] = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "video_name": original_name,
            "source_url": source_url,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    _update_video_record(
        job_id,
        video_name=original_name,
        kind=kind,
        status="queued",
        source_url=source_url,
        created_at=_jobs[job_id]["created_at"],
    )
    background_tasks.add_task(_run_video_job, job_id, kind, video_path)
    return {"job_id": job_id, "status": "queued"}


def _get_live_surveillance():
    global _live_surveillance
    with _live_surveillance_lock:
        if _live_surveillance is None:
            from src.inference.surveillance import IntelligentSurveillance

            _live_surveillance = IntelligentSurveillance(
                yolo_model=str(YOLO_PATH),
                checkpoint_path=str(CHECKPOINT_PATH),
                load_detector=False,
            )
        return _live_surveillance


async def _receive_live_camera_frames(websocket, session, frame_available):
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("text") is not None:
                try:
                    command = json.loads(message["text"])
                except json.JSONDecodeError as error:
                    session.error = "Invalid live camera control message."
                    frame_available.set()
                    raise ValueError(session.error) from error
                if command.get("type") == "stop":
                    break
                session.error = "Unsupported live camera control message."
                frame_available.set()
                break
            data = message.get("bytes")
            if data:
                if session.add_jpeg(data, time.monotonic()):
                    frame_available.set()
    except WebSocketDisconnect:
        pass
    except ValueError as error:
        session.error = str(error)
        frame_available.set()
    finally:
        frame_available.set()


async def _save_live_event(websocket, session, event):
    from backend.live_camera import save_live_incident

    record = await asyncio.to_thread(save_live_incident, session, event)
    clip_url = _artifact_url(record["clip_path"])
    snapshot_url = _artifact_url(record["snapshot_path"])
    incident = dict(record["events"][0])
    incident["clip_url"] = clip_url
    incident["snapshot_url"] = snapshot_url
    _update_video_record(
        record["id"],
        video_name=record["video_name"],
        kind=record["kind"],
        status=record["status"],
        prediction=record["prediction"],
        event_count=record["event_count"],
        events=[incident],
        fight_probability=record["fight_probability"],
        total_fight_duration=record["total_fight_duration"],
        unique_person_ids=[],
        source_url=clip_url,
        result_url=clip_url,
        output_url=clip_url,
        snapshot_url=snapshot_url,
        created_at=record["created_at"],
    )
    await websocket.send_json({
        "type": "incident_saved",
        "incident": {
            "video_name": record["video_name"],
            "clip_url": clip_url,
            "snapshot_url": snapshot_url,
            "fight_probability": record["fight_probability"],
            "event_count": record["event_count"],
        },
    })


@app.websocket("/api/live-camera")
async def live_camera(websocket: WebSocket):
    await websocket.accept()
    if not _live_camera_connection_lock.acquire(blocking=False):
        await websocket.send_json({
            "type": "error",
            "message": "Another live camera detection session is already running.",
        })
        await websocket.close(code=1013)
        return

    session = None
    receiver_task = None
    failure = None
    try:
        await websocket.send_json({"type": "loading", "message": "Loading the local X3D detector…"})
        predictor = await asyncio.to_thread(_get_live_surveillance)
        from backend.live_camera import LiveCameraSession

        session = LiveCameraSession(
            predictor=predictor,
            session_id=uuid.uuid4().hex,
            output_root=OUTPUT_ROOT,
        )
        frame_available = asyncio.Event()
        receiver_task = asyncio.create_task(
            _receive_live_camera_frames(websocket, session, frame_available)
        )
        await websocket.send_json({
            "type": "ready",
            "window_seconds": session.window_seconds,
            "sample_frames": session.sample_count,
        })

        last_buffer_status = 0.0
        while not receiver_task.done():
            try:
                await asyncio.wait_for(frame_available.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            frame_available.clear()

            if session.error:
                raise ValueError(session.error)
            if receiver_task.done():
                break

            while session.finished_events:
                await _save_live_event(websocket, session, session.finished_events.popleft())

            sampled_frames = session.next_window()
            if sampled_frames is None:
                now = time.monotonic()
                if (
                    session.latest_timestamp is not None
                    and now - last_buffer_status >= 1.0
                ):
                    buffered_seconds = max(
                        0.0, session.latest_timestamp - session.started_at
                    )
                    await websocket.send_json({
                        "type": "buffering",
                        "seconds": min(buffered_seconds, session.window_seconds),
                        "window_seconds": session.window_seconds,
                        "frames": session.frame_count,
                    })
                    last_buffer_status = now
                continue

            prediction, probability = await asyncio.to_thread(
                predictor.predict_clip,
                [frame for _, frame in sampled_frames],
            )
            status = session.record_prediction(
                prediction,
                probability,
                sampled_frames,
            )
            await websocket.send_json({
                "type": "prediction",
                "prediction": prediction,
                "probability": probability,
                "status": status,
                "frame_count": session.frame_count,
            })
            while session.finished_events:
                await _save_live_event(websocket, session, session.finished_events.popleft())

        await receiver_task
    except WebSocketDisconnect:
        pass
    except Exception as error:
        failure = error
        logger.exception("Live camera detection failed")
    finally:
        if receiver_task is not None and not receiver_task.done():
            receiver_task.cancel()
            try:
                await receiver_task
            except asyncio.CancelledError:
                pass
        if session is not None:
            try:
                for event in session.finish():
                    await _save_live_event(websocket, session, event)
            except WebSocketDisconnect:
                pass
            except Exception as error:
                failure = failure or error
                logger.exception("Could not save the final live incident")
        if failure is not None:
            try:
                await websocket.send_json({
                    "type": "error",
                    "message": f"{type(failure).__name__}: {failure}",
                })
            except (WebSocketDisconnect, RuntimeError):
                pass
        try:
            await websocket.send_json({"type": "stopped"})
            await websocket.close()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            _live_camera_connection_lock.release()


@app.post("/api/surveillance/analyze", status_code=202)
async def start_surveillance(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(default=None),
    sample_video: Optional[str] = Form(default=None),
):
    return await _start_video_job("surveillance", file, sample_video, background_tasks)


@app.post("/api/tracking/analyze", status_code=202)
async def start_tracking(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(default=None),
    sample_video: Optional[str] = Form(default=None),
):
    return await _start_video_job("tracking", file, sample_video, background_tasks)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(job)


@app.post("/api/rag/ingest", status_code=202)
async def ingest_uploaded_incidents(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".csv", ".json", ".jsonl"}:
        raise HTTPException(status_code=415, detail="Upload an incident CSV or JSON file.")
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_ROOT / f"{uuid.uuid4().hex}{suffix}"
    try:
        total_bytes = 0
        with destination.open("wb") as target:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > 50 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="Incident files are limited to 50 MB.")
                target.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    try:
        from LLMS.RAG.pipline import IncidentRAG

        return IncidentRAG().ingest_file(str(destination))
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail=f"RAG dependencies are not installed: {error}",
        ) from error
    finally:
        destination.unlink(missing_ok=True)


@app.on_event("startup")
def set_project_working_directory():
    os.chdir(PROJECT_ROOT)
