import base64
import os
import uuid
from pathlib import Path

from flask import Flask, render_template, request, jsonify, send_from_directory, abort
from PIL import Image
import numpy as np

from utils import apply_convolution

# --- Config ---
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB uploads
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET", uuid.uuid4().hex)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return jsonify({"error": "No file part named 'image'"}), 400
    f = request.files["image"]
    if f.filename == "":
        return jsonify({"error": "No selected file"}), 400
    if not allowed_file(f.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    image_id = uuid.uuid4().hex
    # Normalize all original images to PNG for consistency
    out_path = UPLOAD_DIR / f"{image_id}.png"
    img = Image.open(f.stream).convert("RGBA")
    img.save(out_path)

    return jsonify({
        "image_id": image_id,
        "original_url": f"/image/{image_id}",
    })


@app.route("/image/<image_id>")
def get_image(image_id):
    path = UPLOAD_DIR / f"{image_id}.png"
    if not path.exists():
        abort(404)
    return send_from_directory(app.config["UPLOAD_FOLDER"], f"{image_id}.png")


@app.route("/api/convolve", methods=["POST"])
def api_convolve():
    data = request.get_json(silent=True) or {}
    image_id = data.get("image_id")
    kernel = data.get("kernel")  # expected list[list[float]]
    normalize = bool(data.get("normalize", True))
    grayscale = bool(data.get("grayscale", False))

    if not image_id or not kernel:
        return jsonify({"error": "Missing image_id or kernel"}), 400

    img_path = UPLOAD_DIR / f"{image_id}.png"
    if not img_path.exists():
        return jsonify({"error": "Image not found"}), 404

    try:
        img = Image.open(img_path).convert("RGBA")
        arr = np.array(img)

        k = np.array(kernel, dtype=np.float64)
        if k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] not in (3, 5):
            return jsonify({"error": "Kernel must be square 3x3 or 5x5"}), 400

        out_arr = apply_convolution(arr, k, normalize=normalize, grayscale=grayscale)
        out_img = Image.fromarray(out_arr, mode="RGBA")

        # Return as base64 data URL for easy preview
        from io import BytesIO
        buf = BytesIO()
        out_img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return jsonify({"result_data_url": f"data:image/png;base64,{b64}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # For local dev only; in production use gunicorn (see README)
    app.run(host="0.0.0.0", port=5000, debug=True)