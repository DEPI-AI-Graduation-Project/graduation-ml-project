
import os
import tensorflow as tf
from pathlib import Path

from src.preprocessing.dataset import create_dataset
from src.models.cnn_lstm import build_cnn_lstm, build_cnn_lstm_fine_tune
from src.training.visualize import plot_training_history


# ==============================
# Configuration
# ==============================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "RWF-2000"

BATCH_SIZE = 4

PHASE1_EPOCHS = 10
PHASE2_EPOCHS = 10

INITIAL_LR = 1e-5
FINE_TUNE_LR = 1e-5

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================
# Load Dataset
# ==============================

train_dataset = create_dataset(
    os.path.join(DATA_DIR, "train"),
    training=True
)

val_dataset = create_dataset(
    os.path.join(DATA_DIR, "val"),
    training=False
)

print("Datasets loaded successfully!")


# ==============================
# Model
# ==============================

model = build_cnn_lstm_fine_tune(
    input_shape=(16, 224, 224, 3),
    lstm_units=128,
    dropout_rate=0.5,
    fine_tune=False
)


# ==============================
# Compile Function
# ==============================

def compile_model(model, learning_rate):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )

    return model


# ==============================
# Callbacks
# ==============================

def get_callbacks(checkpoint_path, append=False):

    return [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            os.path.join(OUTPUT_DIR, "training_log.csv"),
            append=append
        )
    ]


# ==============================
# PHASE 1: Feature Extraction
# ==============================

print("\n========== PHASE 1 ==========")

model = compile_model(
    model,
    learning_rate=INITIAL_LR
)

history1 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=PHASE1_EPOCHS,
    callbacks=get_callbacks(
        os.path.join(CHECKPOINT_DIR, "best_phase1.keras")
    )
)


# ==============================
# PHASE 2: Fine-Tuning
# ==============================

print("\n========== PHASE 2 ==========")

# Access MobileNetV2 backbone
base_model = model.get_layer(
    "frame_feature_extractor"
).layer

# Unfreeze backbone
base_model.trainable = True

# Freeze all layers initially
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze last 20 layers
for layer in base_model.layers[-20:]:
    if not isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = True

print(
    "Trainable MobileNetV2 layers:",
    sum(layer.trainable for layer in base_model.layers)
)

# Recompile with lower learning rate
model = compile_model(
    model,
    learning_rate=FINE_TUNE_LR
)

history2 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=PHASE2_EPOCHS,
    callbacks=get_callbacks(
        os.path.join(CHECKPOINT_DIR, "best_phase2.keras"),
        append=True
    )
)


# ==============================
# Save Final Model
# ==============================

model.save(
    os.path.join(OUTPUT_DIR, "fight_detection_final.keras")
)

print("\nTraining completed successfully!")

plot_training_history(
    history1,
    history2
)
