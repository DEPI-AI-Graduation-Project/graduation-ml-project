# Trained Models

The trained model files are available through Google Drive because one of the files exceeds GitHub's upload size limit.

- **best_phase1.keras:** Available in this repository.
- **best_phase2.keras:** [Download from Google Drive](https://drive.google.com/file/d/1uEd1jcW7qwFz37FP_4mGqyHzwtWeykCZ/view?usp=sharing)
- Training Information
Training Information
Phase 1: Trained for 5 epochs.

Phase 2: Fine-tuning for 3 epochs.
Result: val accuracy 70.5%, recall 76.5%, AUC 0.78.

The best checkpoints from both phases were saved.

Important Notes

Download best_phase2.keras from Google Drive before using it.

Keep the original .keras file extension.


Make sure the model file is placed in the correct project directory before running the code.

Model Loading

from tensorflow import keras

model = keras.models.load_model("best_phase2.keras")
