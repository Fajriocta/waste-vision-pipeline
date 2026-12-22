import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "model" / "outputs" / "eda"
IMG_EXT = {".jpg", ".jpeg", ".png"}
SAMPLES_PER_CLASS = 5
SEED = 42


def scan_dataset() -> pd.DataFrame:
    rows = []
    for class_dir in sorted(p for p in DATA_DIR.iterdir() if p.is_dir()):
        for f in sorted(class_dir.iterdir()):
            if f.suffix.lower() not in IMG_EXT:
                continue
            row = {"label": class_dir.name, "path": str(f.relative_to(ROOT)), "file_kb": f.stat().st_size / 1024}
            try:
                with Image.open(f) as img:
                    img.verify()
                with Image.open(f) as img:
                    row["width"], row["height"] = img.size
                    row["mode"] = img.mode
                    small = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.float32)
                    row["mean_r"], row["mean_g"], row["mean_b"] = small.reshape(-1, 3).mean(axis=0)
                row["corrupt"] = False
            except Exception:
                row["corrupt"] = True
            rows.append(row)
    return pd.DataFrame(rows)


def plot_class_distribution(df: pd.DataFrame) -> None:
    counts = df["label"].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(counts.index, counts.values, color="#4C72B0")
    ax.bar_label(bars, padding=3)
    ax.axhline(counts.mean(), ls="--", color="gray", lw=1, label=f"rata-rata = {counts.mean():.0f}")
    ax.set_title("Jumlah gambar per kelas")
    ax.set_ylabel("jumlah gambar")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "class_distribution.png", dpi=120)
    plt.close(fig)


def plot_image_sizes(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sizes = df.groupby(["width", "height"]).size().reset_index(name="n")
    axes[0].scatter(sizes["width"], sizes["height"], s=sizes["n"] / sizes["n"].max() * 300 + 10, alpha=0.6)
    axes[0].set_title("Resolusi gambar (ukuran titik = jumlah)")
    axes[0].set_xlabel("width (px)")
    axes[0].set_ylabel("height (px)")

    aspect = df["width"] / df["height"]
    axes[1].hist(aspect, bins=30, color="#55A868")
    axes[1].set_title("Aspect ratio (width / height)")
    axes[1].set_xlabel("ratio")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "image_sizes.png", dpi=120)
    plt.close(fig)


def plot_mean_color(df: pd.DataFrame) -> None:
    means = df.groupby("label")[["mean_r", "mean_g", "mean_b"]].mean()
    x = np.arange(len(means))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (col, color) in enumerate(zip(means.columns, ["#C44E52", "#55A868", "#4C72B0"])):
        ax.bar(x + (i - 1) * w, means[col], w, label=col.replace("mean_", "").upper(), color=color)
    ax.set_xticks(x, means.index)
    ax.set_ylabel("rata-rata intensitas (0-255)")
    ax.set_title("Rata-rata warna per kelas")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mean_color_per_class.png", dpi=120)
    plt.close(fig)


def plot_samples(df: pd.DataFrame) -> None:
    labels = sorted(df["label"].unique())
    fig, axes = plt.subplots(len(labels), SAMPLES_PER_CLASS, figsize=(SAMPLES_PER_CLASS * 2.2, len(labels) * 2.2))
    for r, label in enumerate(labels):
        picks = df[(df["label"] == label) & ~df["corrupt"]].sample(SAMPLES_PER_CLASS, random_state=SEED)
        for c, path in enumerate(picks["path"]):
            ax = axes[r, c]
            ax.imshow(Image.open(ROOT / path))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=12)
    fig.suptitle("Contoh gambar per kelas", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "samples_per_class.png", dpi=100)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = scan_dataset()
    df.to_csv(OUT_DIR / "image_metadata.csv", index=False)

    counts = df["label"].value_counts()
    ok = df[~df["corrupt"]]
    summary = {
        "total_images": int(len(df)),
        "num_classes": int(df["label"].nunique()),
        "corrupt_images": df.loc[df["corrupt"], "path"].tolist(),
        "class_counts": counts.sort_index().to_dict(),
        "imbalance_ratio_max_min": round(counts.max() / counts.min(), 2),
        "unique_resolutions": ok.groupby(["width", "height"]).size().rename("n").reset_index().to_dict("records"),
        "color_modes": ok["mode"].value_counts().to_dict(),
        "file_size_kb": ok["file_kb"].describe().round(1).to_dict(),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=int))

    plot_class_distribution(df)
    plot_image_sizes(ok)
    plot_mean_color(ok)
    plot_samples(df)

    print("=== EDA SUMMARY ===")
    print(f"Total gambar     : {summary['total_images']}")
    print(f"Jumlah kelas     : {summary['num_classes']}")
    print(f"Gambar rusak     : {len(summary['corrupt_images'])}")
    print(f"Imbalance (max/min): {summary['imbalance_ratio_max_min']}x")
    print("\nJumlah per kelas:")
    for label, n in counts.sort_values(ascending=False).items():
        print(f"  {label:<10} {n:>4}  ({n / len(df):.1%})")
    print(f"\nResolusi unik    : {len(summary['unique_resolutions'])} -> {summary['unique_resolutions'][:3]}")
    print(f"Mode warna       : {summary['color_modes']}")
    print(f"\nOutput disimpan di: {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
