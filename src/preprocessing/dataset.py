import os
import tensorflow as tf
import numpy as np

from .video_loader import load_video
from src.config import BATCH_SIZE, INPUT_SHAPE


AUTOTUNE = tf.data.AUTOTUNE

VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv")


def collect_video_paths(data_dir):

    video_paths = []
    labels = []

    class_names = {
        "NonFight": 0,
        "Fight": 1
    }

    for class_name, label in class_names.items():

        class_dir = os.path.join(data_dir, class_name)

        if not os.path.isdir(class_dir):
            raise FileNotFoundError(
                f"Class folder not found: {class_dir}"
            )

        for filename in sorted(os.listdir(class_dir)):

            if filename.lower().endswith(VIDEO_EXTENSIONS):

                video_path = os.path.join(
                    class_dir,
                    filename
                )

                video_paths.append(video_path)
                labels.append(label)

    if len(video_paths) == 0:
        raise RuntimeError(
            f"No videos found under: {data_dir}"
        )

    return video_paths, labels


def load_video_tf(video_path, label):

    def process_video(path):

        path = path.decode("utf-8")

        frames = load_video(path)

        return frames.astype(np.float32)

    frames = tf.numpy_function(
        process_video,
        [video_path],
        tf.float32
    )

    frames.set_shape(INPUT_SHAPE)

    label = tf.cast(label, tf.int32)

    return frames, label


def augment_video(frames, label):

    # Horizontal Flip
    flip = tf.random.uniform(()) > 0.5

    frames = tf.cond(
        flip,
        lambda: tf.reverse(frames, axis=[2]),
        lambda: frames
    )

    # Brightness Adjustment
    brightness_delta = tf.random.uniform(
        shape=[],
        minval=-0.08,
        maxval=0.08
    )

    frames = frames + brightness_delta

    # Keep pixels within [0, 1]
    frames = tf.clip_by_value(
        frames,
        0.0,
        1.0
    )

    frames.set_shape(INPUT_SHAPE)

    return frames, label


def create_dataset(data_dir, training=False):

    video_paths, labels = collect_video_paths(data_dir)

    dataset = tf.data.Dataset.from_tensor_slices(
        (video_paths, labels)
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(video_paths),
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_video_tf,
        num_parallel_calls=AUTOTUNE
    )

    # Apply augmentation only to training data
    if training:

        dataset = dataset.map(
            augment_video,
            num_parallel_calls=AUTOTUNE
        )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(AUTOTUNE)

    return dataset