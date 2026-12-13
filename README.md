# Fight Detection & Intelligent Surveillance

A local-first video analysis system that detects possible fights, tracks people, and organizes the results as reviewable incident evidence. It combines an **X3D-S video classifier**, **YOLO + ByteTrack tracking**, a **FastAPI** backend, and a web dashboard. Optional LLM and retrieval tools help summarize and search incident reports.

> **Important:** This is a decision-support and research project, not an emergency-response system. A model prediction or proximity-based person association is not proof that a person was involved. Review results before taking action.

## What it does

- **Fight detection:** Classifies sampled video clips as `FIGHT` or `NON-FIGHT` using an X3D-S model and overlapping temporal windows.
- **Live camera analysis:** Streams camera frames to the local backend for continuous X3D inference.
- **Person tracking:** Uses YOLO11 and ByteTrack to detect people and maintain track IDs.
- **Incident evidence:** Saves annotated output video and, for detected events, timestamps, snapshots, incident clips, and metadata.
- **Web dashboard:** Explore dataset and model status, analyze videos, review incidents, and open the incident copilot.
- **Optional incident copilot:** Summarize or ask questions about a selected video's analysis report. It works from report metadata, not raw video frames.
- **Optional report retrieval:** Index incident CSV/JSON/JSONL archives and search them using the RAG pipeline.

The video inference and dashboard run locally. **Copilot and LLM-backed retrieval require an API key and send report text to the configured LLM service.** Do not include sensitive information in reports unless you are comfortable sending it to that provider.

## How detection works

1. A video is sampled into short temporal clips.
2. X3D-S estimates the probability of the `Fight` class for each window.
3. Windows above the configured threshold are treated as candidate fight events.
4. YOLO + ByteTrack can provide person detections and track IDs for the video.
5. The backend saves the processed video and event evidence for review.

The current inference defaults use **13 frames per clip**, **160 × 160** input frames, **5-second windows**, a **1-second stride**, and a **0.5 fight threshold**. These are implementation defaults, not universal recommendations.

## Current validation result

The checked-in X3D classification report shows **87% accuracy** on **400 validation clips** (200 `Fight` and 200 `NonFight`):

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Fight | 0.87 | 0.88 | 0.87 |
| NonFight | 0.88 | 0.86 | 0.87 |

These results describe one validation run on this dataset; they do not guarantee performance on different cameras, environments, or populations.

## Project layout

```text
backend/
  main.py                 FastAPI application and analysis endpoints
  static/                 Dashboard HTML, CSS, and JavaScript
src/
  inference/              Video surveillance and fight inference
  models/                 X3D-S model construction
  preprocessing/          Video datasets and preprocessing
  tracking/               Person tracking
  training/               Training, evaluation, and analysis scripts
LLMS/
  api/                    Incident intelligence API and CLI
  RAG/                    Incident ingestion, vector search, and retrieval
  services/               Incident summaries and analysis
models/checkpoints/       Trained model checkpoints
notebooks/                Dataset exploration and experiments
data/                     Local datasets and vector-store data
outputs/                  Generated predictions, videos, and incident evidence
test_video/               Local sample videos, when available
```

## Requirements

- Python and pip
- A PyTorch-compatible CPU or NVIDIA GPU environment. Training and inference are typically faster on a supported GPU.
- The RWF-2000 dataset to train or reproduce the dataset experiments.
- Model files at the paths expected by the backend:
  - `models/checkpoints/best_x3d_s.pth`
  - `yolo11n.pt`

The repository has separate dependency files. The root `requirements.txt` covers the TensorFlow/Keras experiments and common data tooling; `backend/requirements.txt` covers the web/API dependencies. The active X3D-S and YOLO inference stack also requires PyTorch-related packages.

## Installation

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r backend/requirements.txt
```

Install **PyTorch and torchvision** using the command appropriate for your operating system and CUDA setup from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the video-model and tracking packages:

```powershell
python -m pip install pytorchvideo ultralytics
```

For the optional incident retrieval features, install:

```powershell
python -m pip install chromadb sentence-transformers
```

Some training workflows load pretrained X3D-S weights through PyTorch Hub and may need internet access on the first run.

## Run the web application

Start the backend from the project root:

```powershell
python -m uvicorn backend.main:app --reload
```

Then open:

- Dashboard: <http://127.0.0.1:8000>
- Interactive API documentation: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>

The dashboard supports project sample videos when available, uploads up to **200 MB**, live camera analysis, fight detection, and person tracking. Generated files are saved under `outputs/`.

### Optional LLM configuration

Create a `.env` file in the project root or in `LLMS/` and add your provider settings:

```dotenv
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=openrouter/free
```

`LLM_BASE_URL` and `LLM_MODEL` have defaults in the project; `LLM_API_KEY` is required for LLM-backed features. Keep the key private and never commit `.env` files.

## Train the X3D-S detector

Arrange the RWF-2000 dataset in the expected two-class layout:

```text
data/raw/RWF-2000/
  train/
    Fight/
    NonFight/
  val/
    Fight/
    NonFight/
```

Each split must contain exactly two class folders with videos. Then run:

```powershell
python -m src.training.train_x3d --data-dir data/raw/RWF-2000 --batch-size 2
```

The training script supports options including `--warmup-epochs`, `--epochs`, `--patience`, and `--num-workers`. Reduce the batch size if your GPU runs out of memory. Training writes the best checkpoint to `models/checkpoints/best_x3d_s.pth` and history/metrics to `outputs/x3d/`.

## Useful API routes

| Route | Purpose |
|---|---|
| `GET /api/dashboard` | Dashboard data and runtime status |
| `GET /api/videos` | Available project sample videos |
| `POST /api/surveillance/analyze` | Start fight-detection analysis |
| `POST /api/tracking/analyze` | Start person-tracking analysis |
| `GET /api/jobs/{job_id}` | Check an analysis job |
| `WS /api/live-camera` | Stream frames for live camera analysis |
| `POST /api/rag/ingest` | Index an incident CSV/JSON/JSONL archive |
| `GET /docs` | Explore all registered API routes |

## Notes and limitations

- Dataset videos, generated outputs, and local secrets are excluded by `.gitignore`; provide the dataset and any missing assets locally.
- Classification is performed on sampled temporal windows, so brief events may be missed and false alarms can occur.
- Person tracking IDs and any candidate-involved-person labels are heuristic aids, not identity verification or proof of participation.
- The optional LLM copilot interprets the selected video's analysis report; it does not watch or independently verify the video.
- Use this project in accordance with applicable privacy, consent, and surveillance laws.
## NOTES TO LOAD REPO :
- git lfs install
- git clone https://github.com/A7medBadwy/fight_detection_project.git
- cd fight_detection_project
