"""Khảo sát bộ dữ liệu ảnh rác (EDA) và xuất số liệu cho trang web/eda.html.

Chạy lại khi bộ dữ liệu thay đổi:
    python eda.py
"""
import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from ban_sao import SAME_OBJECT, TEST_COPIES
from phanloairac import load_stratified_splits


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "new-dataset-trash-type-v2"
OUTPUT_DIR = BASE_DIR / "web" / "eda"
IMAGE_DIR = OUTPUT_DIR / "images"
SAMPLES_PER_CLASS = 12
DEMO_IMAGES_PER_CLASS = 50
THUMBNAIL_SIZE = (260, 260)
SEED = 42

SHOWN_COPIES = 4  # Bốn cặp đầu danh sách được hiển thị trên trang.


def color_shares(hsv):
    """Tỷ lệ điểm ảnh (%) thuộc từng nhóm màu. Điểm nhạt màu hoặc quá tối chỉ xét theo độ sáng."""
    hue = hsv[:, :, 0] * 360 / 255
    colored = (hsv[:, :, 1] >= 50) & (hsv[:, :, 2] >= 40)
    value = hsv[:, :, 2]
    groups = {
        "red": colored & ((hue < 20) | (hue >= 330)),
        "orange": colored & (hue >= 20) & (hue < 70),
        "green": colored & (hue >= 70) & (hue < 170),
        "blue": colored & (hue >= 170) & (hue < 330),
        "white": ~colored & (value >= 200),
        "gray": ~colored & (value >= 85) & (value < 200),
        "dark": ~colored & (value < 85),
    }
    return {name: float(mask.mean() * 100) for name, mask in groups.items()}


def describe_image(path):
    """Đọc một ảnh và trả về kích thước, màu sắc; trả về None nếu ảnh hỏng."""
    try:
        with Image.open(path) as source:
            width, height = source.size
            image_format = source.format
            image = source.convert("RGB")
            small = image.resize((64, 64), Image.Resampling.BILINEAR)
    except (OSError, ValueError):
        return None

    gray = np.asarray(small.convert("L"), dtype=np.float32)
    # Độ nét: phương sai Laplace, đo ở cùng cỡ 128x128 cho mọi ảnh.
    fine = np.asarray(image.convert("L").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32)
    laplacian = (
        4 * fine[1:-1, 1:-1] - fine[:-2, 1:-1] - fine[2:, 1:-1] - fine[1:-1, :-2] - fine[1:-1, 2:]
    )
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    detail = (np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()) / 2
    return {
        "width": width,
        "height": height,
        "format": image_format,
        "md5": hashlib.md5(Path(path).read_bytes()).hexdigest(),
        # Quy về thang 0-100 để dễ đọc trên biểu đồ.
        "brightness": float(gray.mean() / 255 * 100),
        "saturation": float(hsv[:, :, 1].mean() / 255 * 100),
        "detail": float(detail / 255 * 100),
        "sharpness": float(laplacian.var()),
        "colors": color_shares(hsv),
    }


def quartiles(values):
    return [round(float(value), 1) for value in np.percentile(values, [25, 50, 75])]


def shape_shares(ratios):
    """Tỷ lệ ảnh vuông / ngang / dọc (%), coi lệch dưới 5% là vuông."""
    square = np.mean((ratios > 0.95) & (ratios < 1.05)) * 100
    landscape = np.mean(ratios >= 1.05) * 100
    portrait = np.mean(ratios <= 0.95) * 100
    return {
        "square": round(float(square), 1),
        "landscape": round(float(landscape), 1),
        "portrait": round(float(portrait), 1),
    }


def frame_only_accuracy(features, labels):
    """Đoán loại rác chỉ từ kích thước ảnh, không nhìn nội dung (5-fold)."""
    tree = DecisionTreeClassifier(min_samples_leaf=5, random_state=0)
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return round(float(cross_val_score(tree, features, labels, cv=folds).mean() * 100), 1)


def save_thumbnail(path, name):
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
    image.save(IMAGE_DIR / name, quality=85)
    return f"/eda/images/{name}"


def build_report():
    classes, train, val, test = load_stratified_splits(str(DATASET_DIR), seed=SEED)
    items = [
        {"path": path, "label": classes[label], "split": split}
        for split, samples in (("train", train), ("val", val), ("test", test))
        for path, label in samples
    ]
    workers = max(1, (os.cpu_count() or 2) - 2)
    described = Parallel(n_jobs=workers, batch_size=64)(
        delayed(describe_image)(item["path"]) for item in items
    )
    broken = [Path(item["path"]).name for item, info in zip(items, described) if info is None]
    items = [{**item, **info} for item, info in zip(items, described) if info is not None]

    # Chỉ dọn thư mục ảnh thu nhỏ do chính script này tạo ra.
    if IMAGE_DIR.is_dir():
        shutil.rmtree(IMAGE_DIR)
    IMAGE_DIR.mkdir(parents=True)

    rng = random.Random(SEED)
    class_reports = []
    for class_name in classes:
        rows = sorted((item for item in items if item["label"] == class_name), key=lambda x: x["path"])
        splits = Counter(row["split"] for row in rows)
        (top_width, top_height), top_count = Counter(
            (row["width"], row["height"]) for row in rows
        ).most_common(1)[0]
        # Ảnh mẫu lấy ngẫu nhiên, bỏ ảnh "aug_" đã bị xoay nhòe. Ảnh nhỏ (rác điện tử chỉ có
        # 150x150) dễ mờ nên chỉ lấy nửa nét hơn.
        originals = [row for row in rows if not Path(row["path"]).name.startswith("aug_")]
        median_sharpness = np.median([row["sharpness"] for row in originals])
        sharp = [
            row for row in originals
            if min(row["width"], row["height"]) > 150 or row["sharpness"] >= median_sharpness
        ]
        chosen = rng.sample(sharp, min(SAMPLES_PER_CLASS, len(sharp)))
        class_reports.append({
            "key": class_name,
            "count": len(rows),
            "train": splits["train"],
            "val": splits["val"],
            "test": splits["test"],
            "shapes": shape_shares(np.array([row["width"] / row["height"] for row in rows])),
            "top_size": {"width": top_width, "height": top_height, "count": top_count},
            "brightness": quartiles([row["brightness"] for row in rows]),
            "saturation": quartiles([row["saturation"] for row in rows]),
            "detail": quartiles([row["detail"] for row in rows]),
            "colors": {
                name: round(float(np.mean([row["colors"][name] for row in rows])), 1)
                for name in rows[0]["colors"]
            },
            "samples": [
                {
                    "src": save_thumbnail(row["path"], f"{class_name}-{index + 1}.jpg"),
                    "file": Path(row["path"]).name,
                }
                for index, row in enumerate(chosen)
            ],
        })

    by_hash = defaultdict(list)
    for item in items:
        by_hash[item["md5"]].append(item)
    duplicates = [
        [
            {"file": Path(item["path"]).name, "label": item["label"], "split": item["split"]}
            for item in group
        ]
        for group in by_hash.values() if len(group) > 1
    ]

    by_name = {Path(item["path"]).relative_to(DATASET_DIR).as_posix(): item for item in items}
    copies = [
        (by_name[test_name], by_name[train_name])
        for test_name, train_name in TEST_COPIES
        if test_name in by_name and train_name in by_name
        and by_name[test_name]["split"] == "test" and by_name[train_name]["split"] == "train"
    ]
    copy_examples = [
        [
            {
                "src": save_thumbnail(item["path"], f"copy-{index + 1}-{item['split']}.jpg"),
                "file": Path(item["path"]).name,
                "label": item["label"],
                "split": item["split"],
            }
            for item in pair
        ]
        for index, pair in enumerate(copies[:SHOWN_COPIES])
    ]
    # Ảnh thử cho trang nhận dạng: chỉ lấy từ tập kiểm tra, bỏ ảnh có bản sao hoặc cùng món đồ trong tập huấn luyện
    # và bỏ ảnh "aug_" vì ảnh gốc của chúng có thể nằm trong tập huấn luyện. Thứ tự theo md5 là
    # ngẫu nhiên nhưng cố định, nên loại một ảnh không làm đổi các ảnh còn lại.
    excluded = {test["path"] for test, _ in copies}
    excluded.update(by_name[name]["path"] for name in SAME_OBJECT if name in by_name)
    excluded.update(item["path"] for group in by_hash.values() if len(group) > 1 for item in group)
    demo_images = []
    for class_name in classes:
        rows = sorted(
            (item for item in items
             if item["label"] == class_name and item["split"] == "test" and item["path"] not in excluded
             and not Path(item["path"]).name.startswith("aug_")),
            key=lambda x: x["md5"],
        )
        for row in rows[:DEMO_IMAGES_PER_CLASS]:
            source = Path(row["path"])
            name = f"demo-{class_name}-{row['md5'][:8]}{source.suffix.lower()}"
            shutil.copyfile(source, IMAGE_DIR / name)
            demo_images.append({"src": f"/eda/images/{name}", "file": source.name, "label": class_name})
    augmented = Counter(item["label"] for item in items if Path(item["path"]).name.startswith("aug_"))
    batteries = Counter(
        item["label"] for item in items if Path(item["path"]).name.lower().startswith("battery")
    )

    labels = np.array([item["label"] for item in items])
    sizes = np.array([[item["width"], item["height"]] for item in items])
    ratios = np.round(sizes[:, 0] / sizes[:, 1], 2)[:, None]
    return {
        "total": len(items),
        "broken": broken,
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "formats": dict(Counter(item["format"] for item in items)),
        "classes": class_reports,
        # Số ảnh theo độ sáng trung bình, mỗi cột rộng 10 đơn vị trên thang 0-100.
        "brightness_histogram": np.histogram(
            [item["brightness"] for item in items], bins=10, range=(0, 100)
        )[0].tolist(),
        "duplicates": duplicates,
        "augmented": {
            "by_class": dict(augmented.most_common()),
            "verified_copies": len(copies),
            "conflicting_labels": sum(test["label"] != train["label"] for test, train in copies),
            "examples": copy_examples,
        },
        "batteries": dict(batteries.most_common()),
        "demo_images": demo_images,
        "frame_only": {
            "size": frame_only_accuracy(sizes, labels),
            "ratio": frame_only_accuracy(ratios, labels),
            "baseline": round(max(Counter(labels).values()) / len(labels) * 100, 1),
        },
    }


def main():
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Không tìm thấy bộ dữ liệu: {DATASET_DIR}")
    report = build_report()
    output = OUTPUT_DIR / "data.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"Total images: {report['total']} | broken: {len(report['broken'])}")
    print(f"Exact duplicate groups: {len(report['duplicates'])}")
    print(f"Accuracy from image size only: {report['frame_only']}")
    print(f"Saved: {output.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
