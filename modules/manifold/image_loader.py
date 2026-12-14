"""
Image Dataset Loader & EDA for Alzheimer's MRI Dataset
"""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scan_image_dataset(dataset_dir: Path) -> Dict[str, Any]:
    """
    Scans an image classification directory (with optional train/test subdirs)
    and returns class counts, split counts, and sample base64 thumbnails.
    """
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Image dataset directory not found: {dataset_dir}")

    split_counts: Dict[str, Dict[str, int]] = {}
    total_by_class: Dict[str, int] = {}
    previews: Dict[str, List[Dict[str, str]]] = {}
    sample_size: Optional[Tuple[int, int]] = None

    has_splits = (dataset_dir / "train").is_dir() or (dataset_dir / "test").is_dir()
    roots = (
        [(s, dataset_dir / s) for s in ("train", "test") if (dataset_dir / s).is_dir()]
        if has_splits
        else [("all", dataset_dir)]
    )

    for split_name, split_path in roots:
        split_counts[split_name] = {}
        for cls_dir in sorted(split_path.iterdir()):
            if not cls_dir.is_dir():
                continue
            cls_name = cls_dir.name
            imgs = [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            split_counts[split_name][cls_name] = len(imgs)
            total_by_class[cls_name] = total_by_class.get(cls_name, 0) + len(imgs)

            if cls_name not in previews:
                previews[cls_name] = []

            if len(previews[cls_name]) < 4 and imgs:
                needed = 4 - len(previews[cls_name])
                for img_path in imgs[:needed]:
                    try:
                        with Image.open(img_path) as im:
                            if sample_size is None:
                                sample_size = im.size
                            thumb = im.convert("L").resize((96, 96))
                            buf = io.BytesIO()
                            thumb.save(buf, format="PNG")
                            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                            previews[cls_name].append({
                                "filename": img_path.name,
                                "split": split_name,
                                "data_uri": f"data:image/png;base64,{b64}",
                            })
                    except Exception:
                        continue

    total_images = sum(total_by_class.values())
    return {
        "is_image_dataset": True,
        "dataset_path": str(dataset_dir),
        "total_images": total_images,
        "n_classes": len(total_by_class),
        "classes": sorted(total_by_class.keys()),
        "class_counts": total_by_class,
        "split_counts": split_counts,
        "original_image_size": list(sample_size) if sample_size else [176, 208],
        "previews": previews,
    }


def load_image_feature_matrix(
    dataset_dir: Path,
    split: str = "all",
    image_size: int = 32,
    max_samples: int = 800,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, int]]:
    """
    Loads stratified MRI image samples, resizes to (image_size, image_size) grayscale,
    flattens to feature vectors, and applies StandardScaler.
    Returns (X_scaled, y_indices, class_names, sampled_class_counts).
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    has_splits = (dataset_dir / "train").is_dir() or (dataset_dir / "test").is_dir()
    if has_splits:
        if split in ("train", "test") and (dataset_dir / split).is_dir():
            search_roots = [dataset_dir / split]
        else:
            search_roots = [dataset_dir / s for s in ("train", "test") if (dataset_dir / s).is_dir()]
    else:
        search_roots = [dataset_dir]

    files_by_class: Dict[str, List[Path]] = {}
    for root in search_roots:
        for cls_dir in sorted(root.iterdir()):
            if not cls_dir.is_dir():
                continue
            imgs = [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            if imgs:
                files_by_class.setdefault(cls_dir.name, []).extend(imgs)

    if not files_by_class:
        raise ValueError("No images found in the selected dataset directory.")

    class_names = sorted(files_by_class.keys())
    total_available = sum(len(v) for v in files_by_class.values())
    target_n = min(max_samples, total_available)

    rng = np.random.default_rng(random_state)
    selected_items: List[Tuple[Path, int]] = []
    sampled_counts: Dict[str, int] = {}

    # Stratified sampling preserving minority classes
    remaining = target_n
    for idx, cls_name in enumerate(class_names):
        cls_files = files_by_class[cls_name]
        if idx == len(class_names) - 1:
            n_take = min(len(cls_files), max(1, remaining))
        else:
            prop = len(cls_files) / total_available
            n_take = min(len(cls_files), max(1, int(round(target_n * prop))))
        remaining -= n_take
        chosen_indices = rng.choice(len(cls_files), size=n_take, replace=False)
        sampled_counts[cls_name] = int(n_take)
        for ci in chosen_indices:
            selected_items.append((cls_files[ci], idx))

    # Shuffle combined list deterministically
    perm = rng.permutation(len(selected_items))
    selected_items = [selected_items[i] for i in perm]

    vectors: List[np.ndarray] = []
    labels: List[int] = []

    for img_path, cls_idx in selected_items:
        with Image.open(img_path) as im:
            arr = np.asarray(im.convert("L").resize((image_size, image_size)), dtype=np.float32) / 255.0
            vectors.append(arr.ravel())
            labels.append(cls_idx)

    X = np.vstack(vectors)
    y = np.array(labels, dtype=int)
    X_scaled = StandardScaler().fit_transform(X)

    return X_scaled, y, class_names, sampled_counts
