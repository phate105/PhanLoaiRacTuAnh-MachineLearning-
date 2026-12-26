"""Trích đặc trưng, huấn luyện và đánh giá MLP phân loại rác.

    python phanloairac.py
"""
import os
import random

import numpy as np
from joblib import Parallel, delayed
from PIL import Image, ImageEnhance, ImageOps
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from ban_sao import TEST_COPIES, VAL_COPIES


PREPROCESSING_VERSION = 5
GREY = (127, 127, 127)
IMG_SIZE = (128, 128)
AUGMENTED_COPIES = 7  # Số bản biến đổi ngẫu nhiên của mỗi ảnh train, thêm vào ảnh gốc.
FEATURE_CLIP = 8.0


def resize_with_padding(image, img_size=(64, 64)):
    height, width = img_size
    image = ImageOps.contain(
        image.convert("RGB"),
        (width, height),
        method=Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (width, height), GREY)
    offset = ((width - image.width) // 2, (height - image.height) // 2)
    canvas.paste(image, offset)
    return canvas


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def hog_features(rgb, cell_size=16, bins=9):
    """Hình dạng: hướng cạnh trong từng ô 16x16, chuẩn hóa theo khối 2x2 ô (1764 giá trị)."""
    gray = np.dot(rgb, np.array([0.299, 0.587, 0.114], dtype=np.float32)) / 255.0
    dx = np.zeros_like(gray)
    dy = np.zeros_like(gray)
    dx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    dy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    magnitude = np.sqrt(dx * dx + dy * dy)
    scaled = (np.degrees(np.arctan2(dy, dx)) + 180.0) % 180.0 * bins / 180.0

    # Mỗi điểm ảnh chia độ lớn cạnh cho hai hướng gần nhất.
    lower = np.floor(scaled).astype(np.int32)
    weight = scaled - lower
    lower %= bins
    upper = (lower + 1) % bins
    cells = gray.shape[0] // cell_size
    index = np.arange(gray.shape[0]) // cell_size
    offset = (index[:, None] * cells + index[None, :]) * bins
    size = cells * cells * bins
    histograms = (
        np.bincount((offset + lower).ravel(), (magnitude * (1.0 - weight)).ravel(), size)
        + np.bincount((offset + upper).ravel(), (magnitude * weight).ravel(), size)
    ).reshape(cells, cells, bins)

    blocks = np.concatenate([
        histograms[:-1, :-1], histograms[:-1, 1:], histograms[1:, :-1], histograms[1:, 1:],
    ], axis=-1)
    blocks /= np.sqrt((blocks * blocks).sum(axis=-1, keepdims=True) + 1e-6)
    return blocks.ravel(), magnitude


def global_color_features(image, hsv):
    """Màu toàn ảnh: histogram hue, saturation và màu trung bình của 16 vùng (96 giá trị)."""
    hue = np.histogram(hsv[:, :, 0], bins=32, range=(0, 255))[0].astype(np.float32)
    saturation = np.histogram(hsv[:, :, 1], bins=16, range=(0, 255))[0].astype(np.float32)
    small = np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    region_means = small.reshape(4, 8, 4, 8, 3).mean(axis=(1, 3))
    return np.concatenate([
        hue / max(hue.sum(), 1.0),
        saturation / max(saturation.sum(), 1.0),
        region_means.ravel(),
    ])


def lbp_features(gray, radius):
    """Kết cấu bề mặt: histogram LBP đồng nhất trên lưới 4x4 (160 giá trị)."""
    r = radius
    center = gray[r:-r, r:-r]
    size = center.shape[0]
    neighbours = [(0, 0), (0, r), (0, 2 * r), (r, 2 * r), (2 * r, 2 * r), (2 * r, r), (2 * r, 0), (r, 0)]
    bits = np.stack([
        gray[row:row + size, col:col + size] >= center for row, col in neighbours
    ]).astype(np.int8)
    transitions = (bits != np.roll(bits, 1, axis=0)).sum(axis=0)
    codes = np.where(transitions <= 2, bits.sum(axis=0), 9)
    region = np.minimum(np.arange(size) * 4 // size, 3)
    index = (region[:, None] * 4 + region[None, :]) * 10 + codes
    histograms = np.bincount(index.ravel(), minlength=160).reshape(16, 10)
    return np.sqrt(histograms / histograms.sum(axis=1, keepdims=True)).ravel()


def regional_color_features(hsv):
    """Màu theo vùng: histogram HSV 12x4x4 của từng góc phần tư ảnh (768 giá trị)."""
    hsv = hsv.astype(np.int32)
    codes = hsv[:, :, 0] // 22 * 16 + hsv[:, :, 1] // 64 * 4 + hsv[:, :, 2] // 64
    half = np.arange(hsv.shape[0]) // (hsv.shape[0] // 2)
    index = codes + (half[:, None] * 2 + half[None, :]) * 192
    histograms = np.bincount(index.ravel(), minlength=768).reshape(4, 192)
    return np.sqrt(histograms / histograms.sum(axis=1, keepdims=True)).ravel()


def region_statistics(rgb, magnitude):
    """Độ lệch chuẩn màu, trung bình và độ lệch chuẩn độ lớn cạnh của 16 vùng (80 giá trị)."""
    size = rgb.shape[0] // 4
    color = (rgb / 255.0).reshape(4, size, 4, size, 3).std(axis=(1, 3))
    edges = magnitude.reshape(4, size, 4, size)
    return np.concatenate([
        color.ravel(), edges.mean(axis=(1, 3)).ravel(), edges.std(axis=(1, 3)).ravel(),
    ])


def extract_handcrafted_features(image):
    """Ghép hình dạng, màu sắc và kết cấu của ảnh 128x128 thành vector 3028 chiều."""
    rgb = np.asarray(image, dtype=np.float32)
    gray = np.asarray(image.convert("L")).astype(np.int16)
    hsv = np.asarray(image.convert("HSV"))
    hog, magnitude = hog_features(rgb)
    return np.concatenate([
        hog,
        global_color_features(image, hsv),
        lbp_features(gray, 1),
        regional_color_features(hsv),
        lbp_features(gray, 2),
        region_statistics(rgb, magnitude),
    ]).astype(np.float32)


def standardize(features, mean, std):
    return torch.clamp((features - mean) / std, -FEATURE_CLIP, FEATURE_CLIP)


def limit_size(image, longest=512):
    image = image.convert("RGB")
    if max(image.size) > longest:
        image.thumbnail((longest, longest), Image.Resampling.LANCZOS)
    return image


def tta_views(image):
    """Bốn cách nhìn khi dự đoán: ảnh gốc, lật ngang, xoay 5 độ về hai phía."""
    return [
        image,
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        image.rotate(5, resample=Image.Resampling.BILINEAR, fillcolor=GREY),
        image.rotate(-5, resample=Image.Resampling.BILINEAR, fillcolor=GREY),
    ]


def random_view(image, rng):
    """Một biến đổi ngẫu nhiên khi huấn luyện: lật, cắt, xoay và đổi ánh sáng, màu."""
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    width, height = image.size
    area, ratio = rng.uniform(0.7, 1.0), rng.uniform(0.85, 1.18)
    crop_width = min(width, width * (area * ratio) ** 0.5)
    crop_height = min(height, height * (area / ratio) ** 0.5)
    left, top = rng.uniform(0, width - crop_width), rng.uniform(0, height - crop_height)
    image = image.crop((int(left), int(top), int(left + crop_width), int(top + crop_height)))
    image = image.rotate(rng.uniform(-15, 15), resample=Image.Resampling.BILINEAR, fillcolor=GREY)
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = enhancer(image).enhance(rng.uniform(0.75, 1.25))
    return image


def extract_views(image, views, img_size=IMG_SIZE):
    return np.stack([
        extract_handcrafted_features(resize_with_padding(view, img_size)) for view in views(image)
    ])


def _features_of_file(path, mode, seed):
    rng = random.Random(seed)
    views = {
        "train": lambda image: [image] + [random_view(image, rng) for _ in range(AUGMENTED_COPIES)],
        "tta": tta_views,
    }[mode]
    with Image.open(path) as source:
        image = limit_size(source)
    # float16 đủ chính xác cho đặc trưng và giảm một nửa bộ nhớ.
    return extract_views(image, views).astype(np.float16)


def load_features(samples, mode, seed=0):
    """Trả về (đặc trưng [ảnh, cách nhìn, chiều], nhãn)."""
    workers = max(1, (os.cpu_count() or 2) * 2 // 3)
    features = Parallel(n_jobs=workers, batch_size=16)(
        delayed(_features_of_file)(path, mode, seed + index)
        for index, (path, _) in enumerate(samples)
    )
    labels = torch.tensor([label for _, label in samples])
    return torch.from_numpy(np.stack(features)), labels


def load_stratified_splits(root_dir, train_ratio=0.7, val_ratio=0.15, seed=42):
    rng = random.Random(seed)
    classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    train_samples, val_samples, test_samples = [], [], []
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    for label_idx, cls_name in enumerate(classes):
        cls_dir = os.path.join(root_dir, cls_name)
        files = [
            os.path.join(cls_dir, f)
            # Cố định thứ tự file để mọi hệ điều hành chia tập giống nhau.
            for f in sorted(os.listdir(cls_dir), key=str.upper)
            if os.path.splitext(f)[1].lower() in valid_exts
        ]
        rng.shuffle(files)
        n = len(files)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        for p in files[:n_train]:
            train_samples.append((p, label_idx))
        for p in files[n_train:n_train + n_val]:
            val_samples.append((p, label_idx))
        for p in files[n_train + n_val:]:
            test_samples.append((p, label_idx))

    return classes, train_samples, val_samples, test_samples


def remove_leaked_samples(train_samples):
    """Bỏ khỏi train ảnh aug_ có sẵn và ảnh có bản sao ở val/test, để điểm đánh giá không bị ảo."""
    copies = {train_name for _, train_name in TEST_COPIES + VAL_COPIES}
    kept = []
    for path, label in train_samples:
        folder, name = os.path.split(path)
        if not name.startswith("aug_") and f"{os.path.basename(folder)}/{name}" not in copies:
            kept.append((path, label))
    return kept


class TrashMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.input_dropout = nn.Dropout(0.2)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(self.input_dropout(x))


def predict_probabilities(model, features, mean, std, temperature=1.0):
    """Xác suất trung bình qua các cách nhìn của từng ảnh; features là [ảnh, cách nhìn, chiều]."""
    model.eval()
    images, views, size = features.shape
    with torch.no_grad():
        logits = model(standardize(features.reshape(-1, size).float(), mean, std))
        return torch.softmax(logits / temperature, dim=1).reshape(images, views, -1).mean(dim=1)


def evaluate(model, features, labels, mean, std):
    """Loss và accuracy trên ảnh gốc (cách nhìn đầu tiên)."""
    probabilities = predict_probabilities(model, features[:, :1], mean, std)
    loss = nn.functional.nll_loss(torch.log(probabilities.clamp_min(1e-12)), labels).item()
    return loss, (probabilities.argmax(dim=1) == labels).float().mean().item()


def fit_temperature(model, features, labels, mean, std):
    """Chọn nhiệt độ softmax trên val để độ tin cậy khớp với tỷ lệ đoán đúng thực tế."""
    def loss(temperature):
        probabilities = predict_probabilities(model, features, mean, std, temperature)
        return nn.functional.nll_loss(torch.log(probabilities.clamp_min(1e-12)), labels).item()

    return min((step / 20 for step in range(8, 41)), key=loss)


def train_mlp(
    data_dir,
    batch_size=256,
    lr=3e-3,
    weight_decay=0.05,
    epochs=50,
    seed=42,
    checkpoint_path=None,
    progress_callback=None,
):
    set_seed(seed)
    classes, train_samples, val_samples, test_samples = load_stratified_splits(data_dir)
    train_samples = remove_leaked_samples(train_samples)
    print(f"Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")

    print("Extracting features...")
    train_x, train_y = load_features(train_samples, "train", seed)
    val_x, val_y = load_features(val_samples, "tta")
    test_x, test_y = load_features(test_samples, "tta")
    originals = train_x[:, 0].float()
    mean = originals.mean(dim=0)
    std = originals.var(dim=0, unbiased=False).clamp_min(1e-8).sqrt()

    count, views, input_dim = train_x.shape
    model = TrashMLP(input_dim=input_dim, num_classes=len(classes))
    class_weights = count / (len(classes) * torch.bincount(train_y, minlength=len(classes)).float())
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = -(-count // batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, lr, total_steps=steps * epochs, pct_start=0.1,
    )

    best_val_loss = float("inf")
    best_weights = None
    history = {
        "train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": [],
        "best_epoch": 0, "stopped_early": False,
    }
    for epoch in range(1, epochs + 1):
        model.train()
        # Mỗi epoch, mỗi ảnh dùng ngẫu nhiên một trong các bản: ảnh gốc hoặc bản biến đổi.
        chosen_view = torch.randint(0, views, (count,))
        for batch in torch.randperm(count).split(batch_size):
            inputs = standardize(train_x[batch, chosen_view[batch]].float(), mean, std)
            optimizer.zero_grad()
            loss = criterion(model(inputs), train_y[batch])
            loss.backward()
            optimizer.step()
            scheduler.step()

        # Train và val đo cùng một cách (ảnh gốc, tắt dropout) để so được mức quá khớp.
        train_loss, train_accuracy = evaluate(model, train_x, train_y, mean, std)
        val_loss, val_accuracy = evaluate(model, val_x, val_y, mean, std)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        print(
            f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f}"
        )
        if progress_callback is not None:
            progress_callback(epoch, epochs, val_accuracy)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            history["best_epoch"] = epoch
            best_weights = {key: value.clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_weights)
    temperature = fit_temperature(model, val_x, val_y, mean, std)
    _, single_accuracy = evaluate(model, test_x, test_y, mean, std)
    predictions = predict_probabilities(model, test_x, mean, std, temperature).argmax(dim=1)
    tta_accuracy = (predictions == test_y).float().mean().item()
    print(f"\nBest epoch: {history['best_epoch']} | Temperature: {temperature:.2f}")
    print(f"Test Accuracy: {single_accuracy:.4f} | Test Accuracy (TTA): {tta_accuracy:.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(test_y, predictions))
    print("\nClassification Report:\n", classification_report(
        test_y, predictions, target_names=classes, digits=4,
    ))

    if checkpoint_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
        torch.save(
            {
                "model_state": model.state_dict(),
                "classes": classes,
                "mean": mean,
                "std": std,
                "temperature": temperature,
                "img_size": IMG_SIZE,
                "preprocessing_version": PREPROCESSING_VERSION,
                "history": history,
            },
            checkpoint_path,
        )
        print(f"Saved model to: {checkpoint_path}")

    return history


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    train_mlp(
        os.path.join(BASE_DIR, "new-dataset-trash-type-v2"),
        checkpoint_path=os.path.join(BASE_DIR, "models", "trash_mlp.pth"),
    )
