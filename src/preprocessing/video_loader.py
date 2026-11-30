
import cv2
import numpy as np

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 224


def load_video(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Invalid video: {video_path}")

    # Uniform sampling
    indices = np.linspace(
        0,
        total_frames - 1,
        SEQUENCE_LENGTH,
        dtype=int
    )

    frames = []

    for frame_idx in indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))

        ret, frame = cap.read()

        if not ret:
            cap.release()
            raise ValueError(
                f"Failed to read frame {frame_idx}: {video_path}"
            )

        # BGR to RGB
        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )
        # from the function below, preprocess the frame to resize and pad it
        processed_frame = preprocess_frame(frame)

        frames.append(processed_frame)
    cap.release()

    return np.array(frames)


def preprocess_frame(frame):

    h, w = frame.shape[:2]

    scale = min(
        IMAGE_SIZE / w,
        IMAGE_SIZE / h
    )

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        frame,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=np.uint8
    )

    x_offset = (IMAGE_SIZE - new_w) // 2
    y_offset = (IMAGE_SIZE - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    canvas = canvas.astype(np.float32) / 255.0

    return canvas
