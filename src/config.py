"""
Central configuration for the Fight Detection project.
All hyperparameters and paths should come from here.
"""

from pathlib import Path

# ==============================
# Project Paths
# ==============================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "RWF-2000"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"          # Will be used as test set later (T1.2)
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# ==============================
# Video / Frame Settings
# ==============================
SEQUENCE_LENGTH = 16          # Number of frames per video
IMAGE_SIZE = 224              # Height & Width
CHANNELS = 3

INPUT_SHAPE = (SEQUENCE_LENGTH, IMAGE_SIZE, IMAGE_SIZE, CHANNELS)

# ==============================
# Training Settings
# ==============================
BATCH_SIZE = 4

# Phase 1: Train the head only (CNN frozen)
PHASE1_EPOCHS = 10
PHASE1_LR = 1e-4              # Will be adjusted properly in T1.2

# Phase 2: Fine-tune last layers of the backbone
PHASE2_EPOCHS = 10
PHASE2_LR = 1e-5

# ==============================
# Model Settings
# ==============================
LSTM_UNITS = 128
DROPOUT_RATE = 0.5
BACKBONE = "mobilenetv2"      # Currently using MobileNetV2

# ==============================
# Create directories if they don't exist
# ==============================
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
