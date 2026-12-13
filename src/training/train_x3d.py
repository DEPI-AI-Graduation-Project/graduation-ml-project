import csv
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.models.X3DModel import (
    build_x3d_model,
    freeze_backbone,
    unfreeze_last_blocks,
    keep_batchnorm_frozen,
)

from src.preprocessing.X3D_Dataset import X3DVideoDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "RWF-2000"


def get_fight_class_index(class_names):
    """Find Fight class index without depending on capitalization."""
    for index, name in enumerate(class_names):
        if name.strip().lower() == "fight":
            return index

    raise ValueError(
        f"Could not find a 'Fight' class. Available classes: {class_names}"
    )


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler,
    use_amp,
    epoch_number,
    total_epochs,
    phase_name,
):
    model.train()
    keep_batchnorm_frozen(model)

    running_loss = 0.0
    running_correct = 0
    total_samples = 0
    all_preds = []
    all_labels = []

    progress = tqdm(
        loader,
        desc=f"{phase_name} | Epoch {epoch_number}/{total_epochs} | Train",
        leave=True,
        dynamic_ncols=True,
    )

    for videos, labels in progress:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            outputs = model(videos)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        scaler.step(optimizer)
        scaler.update()

        batch_size = videos.size(0)
        running_loss += loss.item() * batch_size

        preds = torch.argmax(outputs.detach(), dim=1)
        running_correct += (preds == labels).sum().item()
        total_samples += batch_size

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        current_loss = running_loss / max(total_samples, 1)
        current_acc = running_correct / max(total_samples, 1)

        progress.set_postfix(
            loss=f"{current_loss:.4f}",
            acc=f"{current_acc * 100:.2f}%",
            gpu_mem=(
                f"{torch.cuda.memory_allocated(device) / 1024**3:.2f}G"
                if device.type == "cuda"
                else "CPU"
            ),
        )

    epoch_loss = running_loss / max(total_samples, 1)
    epoch_acc = accuracy_score(all_labels, all_preds)

    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
    use_amp,
    epoch_number=None,
    total_epochs=None,
    phase_name="Validation",
):
    model.eval()

    running_loss = 0.0
    running_correct = 0
    total_samples = 0
    all_preds = []
    all_labels = []

    if epoch_number is not None:
        description = (
            f"{phase_name} | Epoch {epoch_number}/{total_epochs} | Val"
        )
    else:
        description = "Final Validation"

    progress = tqdm(
        loader,
        desc=description,
        leave=True,
        dynamic_ncols=True,
    )

    for videos, labels in progress:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            outputs = model(videos)
            loss = criterion(outputs, labels)

        batch_size = videos.size(0)
        running_loss += loss.item() * batch_size

        preds = torch.argmax(outputs, dim=1)
        running_correct += (preds == labels).sum().item()
        total_samples += batch_size

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        current_loss = running_loss / max(total_samples, 1)
        current_acc = running_correct / max(total_samples, 1)

        progress.set_postfix(
            loss=f"{current_loss:.4f}",
            acc=f"{current_acc * 100:.2f}%",
        )

    epoch_loss = running_loss / max(total_samples, 1)
    epoch_acc = accuracy_score(all_labels, all_preds)

    return epoch_loss, epoch_acc, all_labels, all_preds


def save_history(history, output_dir):
    history_path = output_dir / "training_history.csv"

    with open(history_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "phase",
                "epoch",
                "train_loss",
                "val_loss",
                "train_acc",
                "val_acc",
            ]
        )

        for row in history:
            writer.writerow(
                [
                    row["phase"],
                    row["epoch"],
                    row["train_loss"],
                    row["val_loss"],
                    row["train_acc"],
                    row["val_acc"],
                ]
            )

    return history_path


def main(args):
    torch.manual_seed(42)
    np.random.seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = True

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    print("=" * 65)
    print("X3D-S VIOLENCE DETECTION TRAINING")
    print("=" * 65)
    print("Device:", device)

    if use_amp:
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            f"GPU Memory: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )
        torch.cuda.reset_peak_memory_stats()

    print("\nLoading datasets...")

    train_dataset = X3DVideoDataset(
        root_dir=data_dir / "train",
        training=True,
    )

    val_dir = data_dir / "val"
    val_dataset = X3DVideoDataset(
        root_dir=val_dir,
        training=False,
    )

    if train_dataset.classes != val_dataset.classes:
        raise ValueError(
            "Train and validation class names/order do not match."
        )

    class_names = train_dataset.classes
    fight_idx = get_fight_class_index(class_names)

    print("\nClass mapping:", train_dataset.class_to_idx)
    print("Training videos:", len(train_dataset))
    print("Validation videos:", len(val_dataset))
    print("Batch size:", args.batch_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        persistent_workers=args.num_workers > 0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        persistent_workers=args.num_workers > 0,
    )

    # Balanced class weights
    counts = np.bincount(
        [label for _, label in train_dataset.samples],
        minlength=len(class_names),
    )

    if np.any(counts == 0):
        raise ValueError("A training class has no videos.")

    class_weights = len(train_dataset) / (
        len(class_names) * counts
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    print("Class counts:", counts)
    print("Class weights:", class_weights)

    print("\nBuilding pretrained X3D model...")
    model = build_x3d_model(
        num_classes=len(class_names),
        pretrained=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    output_dir = PROJECT_ROOT / "outputs" / "x3d"
    checkpoint_dir = PROJECT_ROOT / "models" / "checkpoints"

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_path = checkpoint_dir / "best_x3d_s.pth"

    history = []
    best_f1 = -1.0
    best_val_loss = float("inf")
    patience_counter = 0

    # =====================================
    # PHASE 1: HEAD TRAINING
    # =====================================
    print("\n" + "=" * 65)
    print("PHASE 1: HEAD TRAINING")
    print("=" * 65)

    freeze_backbone(model)

    optimizer = optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=args.warmup_lr,
        weight_decay=args.weight_decay,
    )

    phase1_start = time.time()

    for epoch in range(args.warmup_epochs):
        epoch_start = time.time()
        epoch_number = epoch + 1

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            epoch_number=epoch_number,
            total_epochs=args.warmup_epochs,
            phase_name="WARMUP",
        )

        val_loss, val_acc, _, _ = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            epoch_number=epoch_number,
            total_epochs=args.warmup_epochs,
            phase_name="WARMUP",
        )

        elapsed = time.time() - epoch_start

        history.append(
            {
                "phase": "warmup",
                "epoch": epoch_number,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
            }
        )

        print("\n" + "-" * 65)
        print(f"WARMUP EPOCH {epoch_number}/{args.warmup_epochs} COMPLETED")
        print(f"Train Loss      : {train_loss:.4f}")
        print(f"Train Accuracy  : {train_acc * 100:.2f}%")
        print(f"Val Loss        : {val_loss:.4f}")
        print(f"Val Accuracy    : {val_acc * 100:.2f}%")
        print(f"Epoch Time      : {elapsed / 60:.2f} minutes")
        print("-" * 65)

        save_history(history, output_dir)

    print(
        f"\nPhase 1 completed in "
        f"{(time.time() - phase1_start) / 60:.2f} minutes."
    )

    # =====================================
    # PHASE 2: FINE-TUNING
    # =====================================
    print("\n" + "=" * 65)
    print("PHASE 2: FINE-TUNING")
    print("=" * 65)

    unfreeze_last_blocks(model)
    print("Trainable blocks: 3, 4, 5")

    backbone_params = []
    head_params = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if name.startswith("blocks.5"):
            head_params.append(parameter)
        else:
            backbone_params.append(parameter)

    optimizer = optim.AdamW(
        [
            {
                "params": backbone_params,
                "lr": args.backbone_lr,
            },
            {
                "params": head_params,
                "lr": args.head_lr,
            },
        ],
        weight_decay=args.weight_decay,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.2,
        patience=2,
        min_lr=1e-7,
    )

    phase2_start = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        epoch_number = epoch + 1

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            epoch_number=epoch_number,
            total_epochs=args.epochs,
            phase_name="FINE-TUNE",
        )

        val_loss, val_acc, labels, preds = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            epoch_number=epoch_number,
            total_epochs=args.epochs,
            phase_name="FINE-TUNE",
        )

        scheduler.step(val_loss)

        fight_f1 = f1_score(
            labels,
            preds,
            labels=[fight_idx],
            average="macro",
            zero_division=0,
        )

        history.append(
            {
                "phase": "fine_tuning",
                "epoch": epoch_number,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
            }
        )

        elapsed = time.time() - epoch_start
        current_lr_backbone = optimizer.param_groups[0]["lr"]
        current_lr_head = optimizer.param_groups[1]["lr"]

        print("\n" + "=" * 65)
        print(f"FINE-TUNING EPOCH {epoch_number}/{args.epochs} COMPLETED")
        print(f"Train Loss      : {train_loss:.4f}")
        print(f"Train Accuracy  : {train_acc * 100:.2f}%")
        print(f"Val Loss        : {val_loss:.4f}")
        print(f"Val Accuracy    : {val_acc * 100:.2f}%")
        print(f"Fight F1        : {fight_f1:.4f}")
        print(f"Backbone LR     : {current_lr_backbone:.2e}")
        print(f"Head LR         : {current_lr_head:.2e}")
        print(f"Epoch Time      : {elapsed / 60:.2f} minutes")
        print("=" * 65)

        # Save the best model using Fight F1, then validation loss.
        improved = (
            fight_f1 > best_f1
            or (
                fight_f1 == best_f1
                and val_loss < best_val_loss
            )
        )

        if improved:
            best_f1 = fight_f1
            best_val_loss = val_loss
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": class_names,
                    "class_to_idx": train_dataset.class_to_idx,
                    "best_fight_f1": best_f1,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch_number,
                    "num_frames": 13,
                    "image_size": 160,
                },
                best_path,
            )

            print(f"Best X3D checkpoint saved: {best_path}")
        else:
            patience_counter += 1
            print(
                f"No improvement: {patience_counter}/{args.patience}"
            )

        save_history(history, output_dir)

        if patience_counter >= args.patience:
            print("\nEarly stopping triggered.")
            break

    print(
        f"\nPhase 2 completed in "
        f"{(time.time() - phase2_start) / 60:.2f} minutes."
    )

    # =====================================
    # SAVE HISTORY
    # =====================================
    history_path = save_history(history, output_dir)
    print("Training history saved:", history_path)

    # =====================================
    # LOAD BEST MODEL
    # =====================================
    if not best_path.exists():
        raise FileNotFoundError(
            "Best checkpoint was not created. Check the training output."
        )

    print("\nLoading best checkpoint...")
    checkpoint = torch.load(
        best_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    val_loss, val_acc, labels, preds = evaluate(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        use_amp=use_amp,
    )

    print("\n" + "=" * 65)
    print("FINAL VALIDATION")
    print("=" * 65)
    print(f"Accuracy        : {val_acc * 100:.2f}%")
    print(
        "Fight Precision :",
        f"{precision_score(labels, preds, labels=[fight_idx], average='macro', zero_division=0):.4f}",
    )
    print(
        "Fight Recall    :",
        f"{recall_score(labels, preds, labels=[fight_idx], average='macro', zero_division=0):.4f}",
    )
    print(
        "Fight F1        :",
        f"{f1_score(labels, preds, labels=[fight_idx], average='macro', zero_division=0):.4f}",
    )

    report = classification_report(
        labels,
        preds,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )

    print("\nClassification Report:\n")
    print(report)

    with open(
        output_dir / "classification_report.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report)

    cm = confusion_matrix(
        labels,
        preds,
        labels=list(range(len(class_names))),
    )

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    ).plot(cmap="Blues")

    plt.title("X3D-S Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    # Training curves: includes both warmup and fine-tuning epochs.
    epochs_axis = [
        f"{row['phase'][:1].upper()}{row['epoch']}"
        for row in history
    ]

    _, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        epochs_axis,
        [row["train_loss"] for row in history],
        marker="o",
        label="Train",
    )
    axes[0].plot(
        epochs_axis,
        [row["val_loss"] for row in history],
        marker="o",
        label="Validation",
    )
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid()

    axes[1].plot(
        epochs_axis,
        [row["train_acc"] * 100 for row in history],
        marker="o",
        label="Train",
    )
    axes[1].plot(
        epochs_axis,
        [row["val_acc"] * 100 for row in history],
        marker="o",
        label="Validation",
    )
    axes[1].set_title("Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()
    plt.savefig(output_dir / "training_history.png", dpi=150)
    plt.close()

    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated(device) / 1024**3
        print(f"\nPeak GPU memory allocated: {peak_memory:.2f} GB")

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED!")
    print("Best checkpoint:", best_path)
    print("Outputs:", output_dir)
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DATA_DIR),
    )

    # RTX 3060 Laptop GPU (6 GB): start with batch size 2.
    # If it runs comfortably, try 4 in a later run.
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--warmup-lr",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--head-lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    args = parser.parse_args()
    main(args)
