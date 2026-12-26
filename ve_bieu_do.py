"""Vẽ đường cong huấn luyện và ma trận nhầm lẫn của mô hình đã lưu vào thư mục docs.

    python ve_bieu_do.py
"""
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import confusion_matrix

from phanloairac import (
    TrashMLP,
    load_features,
    load_stratified_splits,
    predict_probabilities,
)


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "new-dataset-trash-type-v2"
MODEL_PATH = BASE_DIR / "models" / "trash_mlp.pth"
OUTPUT_DIR = BASE_DIR / "docs"
CLASS_LABELS = {
    "cardboard": "Bìa carton",
    "e-waste": "Rác điện tử",
    "glass": "Thủy tinh",
    "metal": "Kim loại",
    "organic": "Rác hữu cơ",
    "paper": "Giấy",
    "plastic": "Nhựa",
    "textile": "Vải / dệt may",
    "trash": "Rác khác",
}

# Cùng bảng màu với giao diện web.
INK = "#1a1a1a"
INK_2 = "#5c5c5c"
VALIDATION = "#8f8f8f"
AXIS = "#8f8f8f"
GRID = "#e8e8e8"
SCALE = 2  # Ảnh lưu ra lớn gấp đôi kích thước thiết kế để in và phóng to vẫn nét.
SMOOTH = 2  # Vẽ lớn hơn nữa rồi thu lại cho nét vẽ mịn.


class Canvas:
    """Vẽ theo tọa độ thiết kế, tự nhân tỷ lệ khi đưa lên ảnh."""

    def __init__(self, width, height):
        self.factor = SCALE * SMOOTH
        self.image = Image.new("RGB", (width * self.factor, height * self.factor), "#ffffff")
        self.draw = ImageDraw.Draw(self.image)
        self.fonts = {}
        self.font_files = find_fonts()

    def points(self, values):
        return [value * self.factor for value in values]

    def line(self, *points, fill=INK, width=1.0):
        flat = [value for point in points for value in point]
        self.draw.line(
            self.points(flat), fill=fill, width=round(width * self.factor), joint="curve",
        )

    def dashed(self, x, top, bottom, fill=AXIS):
        for y in np.arange(top, bottom, 8):
            self.line((x, y), (x, min(y + 4, bottom)), fill=fill)

    def rectangle(self, x0, y0, x1, y1, fill):
        self.draw.rectangle(self.points((x0, y0, x1, y1)), fill=fill)

    def dot(self, x, y, fill, radius=4.5):
        for size, color in ((radius + 1.5, "#ffffff"), (radius, fill)):
            self.draw.ellipse(self.points((x - size, y - size, x + size, y + size)), fill=color)

    def text(self, x, y, text, size=14, fill=INK, anchor="lm", bold=False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = ImageFont.truetype(self.font_files[bold], round(size * self.factor))
        self.draw.text(self.points((x, y)), text, font=self.fonts[key], fill=fill, anchor=anchor)

    def save(self, path):
        size = (self.image.width // SMOOTH, self.image.height // SMOOTH)
        self.image.resize(size, Image.Resampling.LANCZOS).save(path, dpi=(300, 300), optimize=True)


def find_fonts():
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    linux = Path("/usr/share/fonts/truetype/dejavu")
    for regular, bold in (
        (windows / "segoeui.ttf", windows / "segoeuib.ttf"),
        (windows / "arial.ttf", windows / "arialbd.ttf"),
        (linux / "DejaVuSans.ttf", linux / "DejaVuSans-Bold.ttf"),
    ):
        if regular.is_file() and bold.is_file():
            return str(regular), str(bold)
    raise FileNotFoundError("Không tìm thấy phông chữ hỗ trợ tiếng Việt (Segoe UI, Arial hoặc DejaVu Sans).")


def decimal(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def draw_curve_panel(canvas, left, title, curves, best_epoch, y_max, y_step, label):
    top, bottom, right = 62, 372, left + 500
    epochs = len(curves[0][1])

    def x_of(epoch):
        return left + (epoch - 1) * (right - left) / max(epochs - 1, 1)

    def y_of(value):
        return bottom - value / y_max * (bottom - top)

    canvas.text(left, 24, title, size=18, bold=True)
    for value in np.arange(0, y_max + y_step / 2, y_step):
        canvas.line((left, y_of(value)), (right, y_of(value)), fill=AXIS if value == 0 else GRID)
        canvas.text(left - 10, y_of(value), label(value, True), fill=INK_2, anchor="rm")
    for epoch in sorted({1, *range(10, epochs + 1, 10)}):
        canvas.text(x_of(epoch), bottom + 18, str(epoch), fill=INK_2, anchor="mm")
    canvas.text((left + right) / 2, bottom + 44, "Epoch", fill=INK_2, anchor="mm")

    canvas.dashed(x_of(best_epoch), top, bottom)
    canvas.text(x_of(best_epoch), top - 14, f"Epoch {best_epoch}", fill=INK_2, anchor="mm")
    for name, values, color in curves:
        canvas.line(*((x_of(i + 1), y_of(value)) for i, value in enumerate(values)), fill=color, width=2.2)
        chosen = values[best_epoch - 1]
        canvas.dot(x_of(best_epoch), y_of(chosen), color)
        canvas.text(right + 12, y_of(values[-1]) - 9, name)
        canvas.text(right + 12, y_of(values[-1]) + 10, label(chosen, False), bold=True)


def save_training_plot(history, output_path):
    canvas = Canvas(1330, 440)
    highest_loss = max(history["train_loss"] + history["val_loss"])
    names = (("Huấn luyện", "train", INK), ("Kiểm định", "val", VALIDATION))
    draw_curve_panel(
        canvas, 56, "Loss",
        [(name, history[f"{key}_loss"], color) for name, key, color in names],
        history["best_epoch"], np.ceil(highest_loss / 0.5) * 0.5, 0.5,
        lambda value, on_axis: decimal(value, 1 if on_axis else 2),
    )
    draw_curve_panel(
        canvas, 728, "Độ chính xác",
        [(name, history[f"{key}_accuracy"], color) for name, key, color in names],
        history["best_epoch"], 1.0, 0.2,
        lambda value, on_axis: f"{value * 100:.0f}%" if on_axis else f"{decimal(value * 100)}%",
    )
    canvas.save(output_path)


def save_confusion_matrix(matrix, classes, output_path):
    cell_width, cell_height = 92, 46
    left, top = 122, 70
    count = len(classes)
    right, bottom = left + cell_width * count, top + cell_height * count
    canvas = Canvas(right + 92, bottom + 14)
    shares = matrix / matrix.sum(axis=1, keepdims=True)

    canvas.text((left + right) / 2, 18, "Mô hình dự đoán", fill=INK_2, anchor="mm")
    canvas.text(left - 12, top - 20, "Nhãn thật", fill=INK_2, anchor="rm")
    canvas.text(right + 46, top - 20, "Đúng", fill=INK_2, anchor="mm")
    for row, class_name in enumerate(classes):
        label = CLASS_LABELS.get(class_name, class_name)
        y = top + row * cell_height
        canvas.text(left + (row + 0.5) * cell_width, top - 20, label, anchor="mm")
        canvas.text(left - 12, y + cell_height / 2, label, anchor="rm")
        canvas.text(
            right + 46, y + cell_height / 2, f"{decimal(shares[row, row] * 100)}%", anchor="mm", bold=True,
        )
        for column in range(count):
            # Ô càng đậm thì tỷ lệ trong hàng càng cao.
            x = left + column * cell_width
            shade = round(255 - 229 * shares[row, column])
            canvas.rectangle(x, y, x + cell_width, y + cell_height, (shade, shade, shade))
            canvas.text(
                x + cell_width / 2, y + cell_height / 2, str(matrix[row, column]), size=15,
                fill="#ffffff" if shade < 120 else INK, anchor="mm", bold=row == column,
            )
    for index in range(count + 1):
        x, y = left + index * cell_width, top + index * cell_height
        canvas.line((x, top), (x, bottom), fill="#d2d2d2")
        canvas.line((left, y), (right, y), fill="#d2d2d2")
    canvas.save(output_path)


def evaluate_with_tta(checkpoint, test_samples, classes):
    if checkpoint["classes"] != classes:
        raise ValueError("Thứ tự lớp trong checkpoint không khớp với bộ dữ liệu.")

    model = TrashMLP(input_dim=len(checkpoint["mean"]), num_classes=len(classes))
    model.load_state_dict(checkpoint["model_state"])
    features, labels = load_features(test_samples, "tta")
    probabilities = predict_probabilities(
        model, features, checkpoint["mean"], checkpoint["std"], checkpoint["temperature"],
    )
    return labels.tolist(), probabilities.argmax(dim=1).tolist()


def main():
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Không tìm thấy bộ dữ liệu: {DATASET_DIR}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Chưa có models/trash_mlp.pth, hãy chạy phanloairac.py trước.")

    classes, _, _, test_samples = load_stratified_splits(str(DATASET_DIR), seed=42)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    training_plot = OUTPUT_DIR / "duong_cong_huan_luyen.png"
    confusion_plot = OUTPUT_DIR / "ma_tran_nham_lan.png"

    save_training_plot(checkpoint["history"], training_plot)
    true_labels, predicted_labels = evaluate_with_tta(checkpoint, test_samples, classes)
    matrix = confusion_matrix(true_labels, predicted_labels, labels=range(len(classes)))
    save_confusion_matrix(matrix, classes, confusion_plot)

    print(f"Test images: {len(test_samples)}")
    print(f"TTA test accuracy: {np.trace(matrix) / matrix.sum():.4%}")
    print("TTA confusion matrix (rows=true, columns=predicted):")
    print(matrix)
    print(f"\nSaved: {training_plot.relative_to(BASE_DIR)}, {confusion_plot.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
