import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "system"))
from results_store import StoreUnavailableError, get_store

DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "model" / "artifacts"
RUNS_DIR = ROOT / "model" / "runs"
OUT_DIR = ROOT / "model" / "outputs" / "train"
IMG_EXT = {".jpg", ".jpeg", ".png"}

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
VAL_SIZE = 0.15
TEST_SIZE = 0.15
HEAD_LR = 1e-3
FINETUNE_LR = 1e-5
FINETUNE_LAYERS = 40
TARGET_AUTO_LABEL_ACC = 0.95


def make_split() -> tuple[pd.DataFrame, list[str]]:
    labels = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
    rows = [
        {"path": str(f.relative_to(ROOT)).replace("\\", "/"), "label": label}
        for label in labels
        for f in sorted((DATA_DIR / label).iterdir())
        if f.suffix.lower() in IMG_EXT
    ]
    df = pd.DataFrame(rows)
    df["label_idx"] = df["label"].map({name: i for i, name in enumerate(labels)})

    train_df, rest = train_test_split(df, test_size=VAL_SIZE + TEST_SIZE, stratify=df["label"], random_state=SEED)
    val_df, test_df = train_test_split(
        rest, test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE), stratify=rest["label"], random_state=SEED
    )
    split = pd.concat([train_df.assign(split="train"), val_df.assign(split="val"), test_df.assign(split="test")])
    return split.sort_values(["split", "label", "path"]).reset_index(drop=True), labels


def load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return img, label


def make_dataset(df: pd.DataFrame, shuffle: bool) -> tf.data.Dataset:
    paths = [str(ROOT / p) for p in df["path"]]
    ds = tf.data.Dataset.from_tensor_slices((paths, df["label_idx"].values))
    if shuffle:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    return ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_model(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )
    base = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = augment(inputs)
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1, name="mobilenet_preprocess")(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="garbage_classifier"), base


def callbacks(patience: int) -> list:
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
    ]


def pick_threshold(confidence: np.ndarray, correct: np.ndarray) -> tuple[float, float, float]:
    for t in np.round(np.arange(0.0, 1.0, 0.05), 2):
        mask = confidence >= t
        if mask.any() and correct[mask].mean() >= TARGET_AUTO_LABEL_ACC:
            return float(t), float(mask.mean()), float(correct[mask].mean())
    return 0.95, float((confidence >= 0.95).mean()), float(correct[confidence >= 0.95].mean())


def plot_history(history: pd.DataFrame, head_epochs_run: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(history["epoch"], history[metric], label="train")
        ax.plot(history["epoch"], history[f"val_{metric}"], label="val")
        ax.axvline(head_epochs_run + 0.5, ls="--", color="gray", lw=1, label="mulai fine-tune")
        ax.set_title(metric)
        ax.set_xlabel("epoch")
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves.png", dpi=120)
    plt.close(fig)


def training_log_row(config: dict, labels: list[str]) -> dict:
    return {
        "run_id": config["run_id"],
        "trained_at": config["trained_at"],
        "base_model": config["base_model"],
        "img_size": config["img_size"],
        "epochs_head": config["epochs_run"]["head"],
        "epochs_finetune": config["epochs_run"]["finetune"],
        "head_lr": config["head_lr"],
        "finetune_lr": config["finetune_lr"],
        "n_train": config["split"]["train"],
        "n_val": config["split"]["val"],
        "n_test": config["split"]["test"],
        "test_accuracy": config["test_accuracy"],
        "macro_f1": config["macro_f1"],
        **{f"f1_{label}": config["per_class_f1"][label] for label in labels},
        "threshold": config["threshold"],
        "auto_label_coverage": config["auto_label_coverage"],
        "auto_label_accuracy": config["auto_label_accuracy"],
        "tensorflow_version": config["tensorflow_version"],
        "notes": config.get("notes", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--head-epochs", type=int, default=15)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--notes", default="", help="catatan run, masuk ke kolom notes di training_log")
    args = parser.parse_args()

    started = datetime.now()
    run_id = started.strftime("%Y%m%d_%H%M")
    tf.keras.utils.set_random_seed(SEED)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    split, labels = make_split()
    split.to_csv(ARTIFACT_DIR / "split.csv", index=False)
    (ARTIFACT_DIR / "labels.json").write_text(json.dumps(labels, indent=2))
    print("Split:", split["split"].value_counts().to_dict())

    train_df = split[split["split"] == "train"]
    val_df = split[split["split"] == "val"]
    test_df = split[split["split"] == "test"]
    train_ds = make_dataset(train_df, shuffle=True)
    val_ds = make_dataset(val_df, shuffle=False)
    test_ds = make_dataset(test_df, shuffle=False)

    weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=train_df["label_idx"].values)
    class_weight = dict(enumerate(weights))
    print("Class weight:", {labels[i]: round(w, 2) for i, w in class_weight.items()})

    model, base = build_model(len(labels))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(HEAD_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("\n=== Phase 1: train head ===")
    h1 = model.fit(
        train_ds, validation_data=val_ds, epochs=args.head_epochs, class_weight=class_weight, callbacks=callbacks(4)
    )
    head_epochs_run = len(h1.history["loss"])

    base.trainable = True
    for layer in base.layers[:-FINETUNE_LAYERS]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(FINETUNE_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("\n=== Phase 2: fine-tune ===")
    h2 = model.fit(
        train_ds, validation_data=val_ds, epochs=args.finetune_epochs, class_weight=class_weight, callbacks=callbacks(5)
    )

    history = pd.concat([pd.DataFrame(h1.history).assign(phase="head"), pd.DataFrame(h2.history).assign(phase="finetune")])
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    history.to_csv(OUT_DIR / "history.csv", index=False)
    plot_history(history, head_epochs_run)

    model_path = ARTIFACT_DIR / "garbage_classifier.keras"
    model.save(model_path)

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    probs = model.predict(test_ds, verbose=0)
    y_true = test_df["label_idx"].values
    y_pred = probs.argmax(axis=1)
    per_class_f1 = f1_score(y_true, y_pred, labels=range(len(labels)), average=None, zero_division=0)
    macro_f1 = float(per_class_f1.mean())
    threshold, coverage, auto_acc = pick_threshold(probs.max(axis=1), y_pred == y_true)

    config = {
        "run_id": run_id,
        "trained_at": started.strftime("%Y-%m-%d %H:%M:%S"),
        "base_model": "MobileNetV2 (imagenet)",
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "split": split["split"].value_counts().to_dict(),
        "head_lr": HEAD_LR,
        "finetune_lr": FINETUNE_LR,
        "finetune_layers": FINETUNE_LAYERS,
        "epochs_run": {"head": head_epochs_run, "finetune": len(h2.history["loss"])},
        "class_weight": {labels[i]: round(float(w), 4) for i, w in class_weight.items()},
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_acc), 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": {label: round(float(f), 4) for label, f in zip(labels, per_class_f1)},
        "threshold": threshold,
        "auto_label_coverage": round(coverage, 4),
        "auto_label_accuracy": round(auto_acc, 4),
        "tensorflow_version": tf.__version__,
        "notes": args.notes,
    }
    (ARTIFACT_DIR / "train_config.json").write_text(json.dumps(config, indent=2))

    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in ["garbage_classifier.keras", "labels.json", "train_config.json"]:
        shutil.copy2(ARTIFACT_DIR / name, run_dir / name)
    shutil.copy2(OUT_DIR / "history.csv", run_dir / "history.csv")

    try:
        store = get_store()
        store.append_training_run(training_log_row(config, labels))
        log_note = f"{store.name} (sheet: training_log)"
    except StoreUnavailableError as e:
        log_note = f"GAGAL — {e} Model tetap tersimpan; catat manual dari {run_dir.relative_to(ROOT)}/train_config.json"

    print(f"\nRun ID         : {run_id}")
    print(f"Test accuracy  : {test_acc:.4f}  |  test loss: {test_loss:.4f}  |  macro F1: {macro_f1:.4f}")
    print(f"Threshold      : {threshold}  (coverage {coverage:.1%}, akurasi auto-label {auto_acc:.1%})")
    print(f"Model aktif    : {model_path.relative_to(ROOT)}")
    print(f"Salinan run    : {run_dir.relative_to(ROOT)}")
    print(f"Dicatat ke     : {log_note}")
    print("Evaluasi lengkap: buka model/03_evaluate.ipynb")


if __name__ == "__main__":
    main()
