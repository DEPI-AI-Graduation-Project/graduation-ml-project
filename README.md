# Fight (Violence) Detection in Videos

End-to-end pipeline for detecting fights in videos using a CNN-LSTM model trained on the RWF-2000 dataset.

## Model

- **Architecture**: CNN-LSTM
  - Backbone: MobileNetV2 (ImageNet pretrained weights)
  - Temporal model: LSTM with 128 units
- **Input**: 16 frames per video, resized to 224x224
- **Output**: Probability of fight (0 to 1)

## Dataset

**RWF-2000**
- Total videos: 2000
- Classes: Fight / NonFight
- Train: 1600 videos (800 Fight + 800 NonFight)
- Validation: 400 videos (200 Fight + 200 NonFight)

## Training

| Phase | Epochs | Details | Learning Rate |
|-------|--------|---------|---------------|
| 1 | 5 | Backbone frozen | 1e-4 |
| 2 | 3 | Fine-tune last 13 layers of backbone | 1e-5 |

- Batch size: 4
- Best checkpoint of each phase is saved.

## Results (Validation Set)

| Metric | Value |
|--------|-------|
| Accuracy | 70.5% |
| Recall | 76.5% |
| AUC | 0.78 |

## Trained Models

- `best_phase1.keras`: available in this repository
- `best_phase2.keras`: [Download from Google Drive](https://drive.google.com/file/d/1uEd1jcW7qwFz37FP_4mGqyHzwtWeykCZ/view?usp=sharing) (too large for GitHub)

> **Important**: Keep the original `.keras` extension. If the name changes after downloading, rename it back to `best_phase2.keras`.

### Load the model

```python
from tensorflow import keras

model = keras.models.load_model("best_phase2.keras")
```

## Preprocessing

To make inference match training, use:

```python
from src.preprocessing.video_loader import load_video
```

Steps: extract 16 frames per video, resize to 224x224, stack into a sequence.

## Project Structure

```text
src/
├── config.py          # Shared settings and paths
├── models/            # CNN-LSTM model definition
├── preprocessing/     # Video loading and dataset creation
├── training/          # train.py, evaluate.py, visualize.py
└── interfaces/        # Shared interfaces
```

## How to Run

From the repository root, with dataset paths set in src/config.py:

```bash
python -m src.training.train
```
