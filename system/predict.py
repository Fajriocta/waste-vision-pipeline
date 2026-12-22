import argparse
import hashlib
import io
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image

from results_store import StoreUnavailableError, get_store

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "model" / "artifacts"
EVAL_SUMMARY = ROOT / "model" / "outputs" / "evaluate" / "eval_summary.json"
INCOMING_DIR = ROOT / "incoming"
IMG_EXT = {".jpg", ".jpeg", ".png"}
DEFAULT_THRESHOLD = 0.85


@dataclass
class Prediction:
    pred_label: str
    confidence: float
    status: str
    top2_label: str
    top2_conf: float
    probs: dict[str, float]


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def default_threshold(train_config: dict) -> float:
    if train_config.get("threshold") is not None:
        return float(train_config["threshold"])
    try:
        value = json.loads(EVAL_SUMMARY.read_text()).get("recommended_threshold")
        return float(value) if value is not None else DEFAULT_THRESHOLD
    except (FileNotFoundError, json.JSONDecodeError):
        return DEFAULT_THRESHOLD


class GarbageClassifier:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR, threshold: float | None = None):
        config = json.loads((artifact_dir / "train_config.json").read_text())
        self.model = tf.keras.models.load_model(artifact_dir / "garbage_classifier.keras")
        self.labels: list[str] = json.loads((artifact_dir / "labels.json").read_text())
        self.img_size = config["img_size"]
        self.run_id = config.get("run_id", "unversioned")
        self.threshold = default_threshold(config) if threshold is None else threshold

    def _to_array(self, image: bytes | str | Path | Image.Image) -> np.ndarray:
        if isinstance(image, Image.Image):
            data = io.BytesIO()
            image.convert("RGB").save(data, format="PNG")
            image = data.getvalue()
        elif isinstance(image, (str, Path)):
            image = Path(image).read_bytes()
        img = tf.io.decode_image(image, channels=3, expand_animations=False)
        return tf.image.resize(img, (self.img_size, self.img_size)).numpy()

    def _to_prediction(self, probs: np.ndarray) -> Prediction:
        order = probs.argsort()[::-1]
        confidence = float(probs[order[0]])
        return Prediction(
            pred_label=self.labels[order[0]],
            confidence=round(confidence, 4),
            status="auto_labeled" if confidence >= self.threshold else "needs_review",
            top2_label=self.labels[order[1]],
            top2_conf=round(float(probs[order[1]]), 4),
            probs={label: round(float(p), 4) for label, p in zip(self.labels, probs)},
        )

    def predict(self, image: bytes | str | Path | Image.Image) -> Prediction:
        return self.predict_batch([image])[0]

    def predict_batch(self, images: list, batch_size: int = 32) -> list[Prediction]:
        if not images:
            return []
        batch = np.stack([self._to_array(img) for img in images])
        probs = self.model.predict(batch, batch_size=batch_size, verbose=0)
        return [self._to_prediction(p) for p in probs]

    def to_record(self, pred: Prediction, file_name: str, data: bytes, source: str, file_link: str = "") -> dict:
        return {
            "pred_id": uuid.uuid4().hex[:12],
            "predicted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "file_name": file_name,
            "file_hash": file_hash(data),
            "pred_label": pred.pred_label,
            "confidence": pred.confidence,
            "status": pred.status,
            "top2_label": pred.top2_label,
            "top2_conf": pred.top2_conf,
            "model_run_id": self.run_id,
            "source": source,
            "file_link": file_link,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Klasifikasi gambar sampah")
    parser.add_argument(
        "path", type=Path, nargs="?", default=INCOMING_DIR, help="file gambar atau folder (default: incoming/)"
    )
    parser.add_argument("--threshold", type=float, default=None, help="default: dari train_config.json / 0.85")
    parser.add_argument("--no-log", action="store_true", help="jangan catat hasil ke spreadsheet")
    args = parser.parse_args()

    files = sorted(f for f in args.path.iterdir() if f.suffix.lower() in IMG_EXT) if args.path.is_dir() else [args.path]
    if not files:
        raise SystemExit(f"Tidak ada gambar di {args.path}")

    clf = GarbageClassifier(threshold=args.threshold)
    contents = [f.read_bytes() for f in files]
    results = clf.predict_batch(contents)

    store = None if args.no_log else get_store()
    known = store.known_hashes() if store else set()

    print(f"model = {clf.run_id}  |  threshold = {clf.threshold}\n")
    print(f"{'file':<30} {'label':<10} {'conf':>6}  {'status':<13} {'top2':<10} {'conf':>6}  log")
    new_records = []
    for f, data, r in zip(files, contents, results):
        record = clf.to_record(r, f.name, data, source="local", file_link=str(f.resolve()))
        is_new = record["file_hash"] not in known
        if is_new:
            new_records.append(record)
            known.add(record["file_hash"])
        log_note = "-" if store is None else ("baru" if is_new else "sudah ada")
        print(
            f"{f.name[:30]:<30} {r.pred_label:<10} {r.confidence:>6.1%}  {r.status:<13} "
            f"{r.top2_label:<10} {r.top2_conf:>6.1%}  {log_note}"
        )

    if store:
        try:
            store.append_predictions(new_records)
        except StoreUnavailableError as e:
            raise SystemExit(f"\nGagal mencatat: {e} Lalu jalankan ulang.")
        print(f"\n{len(new_records)} baris baru dicatat ke {store.name} (sheet: predictions)")


if __name__ == "__main__":
    main()
