
import os
import argparse
import tensorflow as tf

from src.preprocessing.dataset import create_dataset
from src.models.cnn_lstm import build_cnn_lstm_fine_tune
from src.training.visualize import plot_training_history
from src.training.compile import compile_model

from src.config import (
    TRAIN_DIR,
    VAL_DIR,
    PHASE1_EPOCHS,
    PHASE2_EPOCHS,
    PHASE1_LR,
    PHASE2_LR,
    CHECKPOINT_DIR,
    OUTPUT_DIR,
    INPUT_SHAPE,
    LSTM_UNITS,
    DROPOUT_RATE
)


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


def main():
    parser = argparse.ArgumentParser(
        description="Fight Detection Model Training"
    )
    parser.parse_args()

    # Load Dataset
    train_dataset = create_dataset(
        TRAIN_DIR,
        training=True
    )

    val_dataset = create_dataset(
        VAL_DIR,
        training=False
    )

    print("Datasets loaded successfully!")

    # Build Model
    model = build_cnn_lstm_fine_tune(
        input_shape=INPUT_SHAPE,
        lstm_units=LSTM_UNITS,
        dropout_rate=DROPOUT_RATE,
        fine_tune=False
    )

    # PHASE 1: Feature Extraction
    print("\n========== PHASE 1 ==========")

    model = compile_model(
        model,
        learning_rate=PHASE1_LR
    )

    history1 = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=PHASE1_EPOCHS,
        callbacks=get_callbacks(
            os.path.join(CHECKPOINT_DIR, "best_phase1.keras")
        )
    )

    # PHASE 2: Fine-Tuning
    print("\n========== PHASE 2 ==========")

    base_model = model.get_layer(
        "frame_feature_extractor"
    ).layer

    base_model.trainable = True

    for layer in base_model.layers:
        layer.trainable = False

    for layer in base_model.layers[-20:]:
        if not isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):
            layer.trainable = True

    print(
        "Trainable backbone layers:",
        sum(layer.trainable for layer in base_model.layers)
    )

    model = compile_model(
        model,
        learning_rate=PHASE2_LR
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

    # Save Final Model
    model.save(
        os.path.join(OUTPUT_DIR, "fight_detection_final.keras")
    )

    print("\nTraining completed successfully!")

    plot_training_history(
        history1,
        history2
    )


if __name__ == "__main__":
    main()
