
import cv2
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset


VIDEO_EXTENSIONS = {
    ".avi", ".mp4", ".mov", ".mkv"
}


class X3DVideoDataset(Dataset):

    def __init__(
        self,
        root_dir,
        num_frames=13,
        image_size=160,
        training=False
    ):

        self.root_dir = Path(root_dir)
        self.num_frames = num_frames
        self.image_size = image_size
        self.training = training

        self.classes = sorted([
            folder.name
            for folder in self.root_dir.iterdir()
            if folder.is_dir()
        ])

        if len(self.classes) != 2:
            raise ValueError(
                f"Expected 2 class folders, found: {self.classes}"
            )

        self.class_to_idx = {
            name: idx
            for idx, name in enumerate(self.classes)
        }

        self.samples = []

        for class_name in self.classes:

            class_dir = self.root_dir / class_name

            for video_path in class_dir.rglob("*"):

                if video_path.suffix.lower() in VIDEO_EXTENSIONS:

                    self.samples.append((
                        str(video_path),
                        self.class_to_idx[class_name]
                    ))

        if not self.samples:
            raise RuntimeError(
                f"No videos found in {self.root_dir}"
            )

        print(f"Dataset: {self.root_dir}")
        print(f"Classes: {self.class_to_idx}")
        print(f"Videos: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def load_video(self, video_path):

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open video: {video_path}"
            )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            cap.release()
            raise RuntimeError(
                f"Invalid video: {video_path}"
            )

        indices = np.linspace(
            0,
            total_frames - 1,
            self.num_frames
        ).astype(int)

        frames = []

        for index in indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

            success, frame = cap.read()

            if not success:
                cap.release()
                raise RuntimeError(
                    f"Cannot read frame {index}: {video_path}"
                )

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(
                frame,
                (self.image_size, self.image_size)
            )

            frames.append(frame)

        cap.release()

        return np.stack(frames)

    def __getitem__(self, index):

        video_path, label = self.samples[index]

        frames = self.load_video(video_path)

        # Consistent horizontal flip across the entire clip
        if self.training and np.random.random() < 0.5:
            frames = np.flip(frames, axis=2).copy()

        # Consistent brightness augmentation
        if self.training:
            brightness = np.random.uniform(0.9, 1.1)

            frames = np.clip(
                frames.astype(np.float32) * brightness,
                0,
                255
            ).astype(np.uint8)

        # [T, H, W, C] -> [C, T, H, W]
        frames = torch.from_numpy(
            frames.copy()
        ).float()

        frames = frames.permute(3, 0, 1, 2)

        frames = frames / 255.0

        # Kinetics normalization
        mean = torch.tensor(
            [0.45, 0.45, 0.45]
        ).view(3, 1, 1, 1)

        std = torch.tensor(
            [0.225, 0.225, 0.225]
        ).view(3, 1, 1, 1)

        frames = (frames - mean) / std

        return frames, torch.tensor(label, dtype=torch.long)
