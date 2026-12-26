import argparse
import io
import json
import logging
import threading
from email import policy
from email.parser import BytesParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from phanloairac import (
    PREPROCESSING_VERSION,
    TrashMLP,
    extract_views,
    limit_size,
    predict_probabilities,
    train_mlp,
    tta_views,
)


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
DATASET_DIR = BASE_DIR / "new-dataset-trash-type-v2"
MODEL_PATH = BASE_DIR / "models" / "trash_mlp.pth"
MAX_UPLOAD_SIZE = 10 * 1024 * 1024
logger = logging.getLogger("trash-web")


class ModelService:
    def __init__(self):
        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._status = {
            "state": "starting",
            "message": "Đang khởi tạo mô hình.",
        }
        self.model = None
        self.classes = None
        self.mean = None
        self.std = None
        self.temperature = 1.0
        self.img_size = None
        self._worker = None

    def start(self):
        if self._worker is not None:
            return
        self._worker = threading.Thread(target=self._initialize, daemon=True)
        self._worker.start()

    def _set_status(self, **status):
        with self._lock:
            self._status = status

    def status(self):
        with self._lock:
            return dict(self._status)

    def _initialize(self):
        try:
            if MODEL_PATH.is_file():
                checkpoint = torch.load(
                    MODEL_PATH,
                    map_location="cpu",
                    weights_only=True,
                )
                if checkpoint.get("preprocessing_version") == PREPROCESSING_VERSION:
                    self._load_checkpoint(checkpoint)
                    return
                logger.info("Existing model is outdated; retraining from the dataset.")

            if not DATASET_DIR.is_dir():
                raise FileNotFoundError(
                    "Không tìm thấy mô hình hoặc thư mục dữ liệu để huấn luyện."
                )

            self._set_status(
                state="training",
                message="Đang huấn luyện mô hình mới từ bộ dữ liệu.",
                epoch=0,
                epochs=0,
                val_accuracy=0,
            )
            train_mlp(
                str(DATASET_DIR),
                checkpoint_path=str(MODEL_PATH),
                progress_callback=self._training_progress,
            )
            self._load_checkpoint()
        except Exception as error:
            logger.exception("Model initialization failed")
            self._set_status(
                state="error",
                message=f"Không thể khởi tạo mô hình: {error}",
            )

    def _training_progress(self, epoch, epochs, val_accuracy):
        self._set_status(
            state="training",
            message=f"Đang huấn luyện mô hình (epoch {epoch}/{epochs}).",
            epoch=epoch,
            epochs=epochs,
            val_accuracy=round(val_accuracy * 100, 2),
        )

    def _load_checkpoint(self, checkpoint=None):
        if checkpoint is None:
            checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        classes = checkpoint["classes"]
        img_size = tuple(checkpoint["img_size"])
        mean = torch.as_tensor(checkpoint["mean"], dtype=torch.float32)
        model = TrashMLP(
            input_dim=len(mean),
            num_classes=len(classes),
        )
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        with self._model_lock:
            self.model = model
            self.classes = classes
            self.mean = torch.as_tensor(checkpoint["mean"], dtype=torch.float32)
            self.std = torch.as_tensor(checkpoint["std"], dtype=torch.float32)
            self.temperature = checkpoint["temperature"]
            self.img_size = img_size

        self._set_status(state="ready", message="Mô hình đã sẵn sàng.")
        logger.info("Loaded model from %s", MODEL_PATH)

    def predict(self, image):
        with self._model_lock:
            if self.model is None:
                raise RuntimeError("Mô hình chưa sẵn sàng.")

            features = torch.from_numpy(
                extract_views(limit_size(image), tta_views, self.img_size)
            )
            probabilities = predict_probabilities(
                self.model, features.unsqueeze(0), self.mean, self.std, self.temperature,
            )[0]
            scores, indices = torch.sort(probabilities, descending=True)

        return [
            {
                "class": self.classes[index],
                "confidence": round(float(score) * 100, 2),
            }
            for score, index in zip(scores.tolist(), indices.tolist())
        ]


service = ModelService()


class TrashRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def do_GET(self):
        if self.path == "/api/status":
            self._send_json(200, service.status())
            return
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/predict":
            self._send_json(404, {"error": "Không tìm thấy API."})
            return

        try:
            image = self._read_uploaded_image()
            predictions = service.predict(image)
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return
        except RuntimeError as error:
            self._send_json(503, {"error": str(error)})
            return
        except Exception:
            logger.exception("Image prediction failed")
            self._send_json(500, {"error": "Không thể phân loại ảnh này."})
            return

        self._send_json(200, {"predictions": predictions})

    def _read_uploaded_image(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("Yêu cầu tải ảnh không hợp lệ.") from error

        if content_length <= 0:
            raise ValueError("Vui lòng chọn một ảnh.")
        if content_length > MAX_UPLOAD_SIZE + 65536:
            raise ValueError("Ảnh vượt quá giới hạn 10 MB.")

        body = self.rfile.read(content_length)
        if len(body) != content_length:
            raise ValueError("Dữ liệu ảnh gửi lên chưa đầy đủ.")

        content_type = self.headers.get("Content-Type", "")
        try:
            mime_headers = (
                f"Content-Type: {content_type}\r\n"
                "MIME-Version: 1.0\r\n\r\n"
            ).encode("ascii")
            message = BytesParser(policy=policy.default).parsebytes(mime_headers + body)
        except (UnicodeEncodeError, ValueError) as error:
            raise ValueError("Định dạng tải ảnh không hợp lệ.") from error

        if not message.is_multipart():
            raise ValueError("Yêu cầu phải chứa ảnh dạng multipart.")

        image_parts = [
            part
            for part in message.iter_parts()
            if part.get_param("name", header="content-disposition") == "image"
        ]
        if len(image_parts) != 1:
            raise ValueError("Không tìm thấy ảnh trong yêu cầu.")

        image_data = image_parts[0].get_payload(decode=True)
        if not image_data or len(image_data) > MAX_UPLOAD_SIZE:
            raise ValueError("Ảnh trống hoặc vượt quá giới hạn 10 MB.")

        try:
            with Image.open(io.BytesIO(image_data)) as uploaded:
                uploaded.load()
                # Ảnh điện thoại lưu hướng chụp trong thẻ EXIF.
                return ImageOps.exif_transpose(uploaded).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as error:
            raise ValueError("Tệp đã chọn không phải là ảnh hợp lệ.") from error

    def _send_json(self, status_code, payload):
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)


def main():
    parser = argparse.ArgumentParser(description="Web phân loại rác từ hình ảnh")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ máy chủ")
    parser.add_argument("--port", type=int, default=8000, help="Cổng máy chủ")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    service.start()
    server = ThreadingHTTPServer((args.host, args.port), TrashRequestHandler)
    print(f"Web server running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng máy chủ.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
