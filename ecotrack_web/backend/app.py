"""EcoTrack Flask backend using ONNX Runtime for CLIP and YOLOv8.

Engines:
  clip   - CLIP zero-shot classification through ONNX Runtime.
  det    - YOLOv8 object detection through ONNX Runtime.
  hybrid - YOLO detection first, CLIP fallback if no object is detected.

No PyTorch or Ultralytics import is required at runtime. Existing Flask routes,
MySQL tables, points, bin updates, history, and leaderboard are preserved.
"""
import io
import os
import time
import uuid
from pathlib import Path

import numpy as np
import mysql.connector
import onnxruntime as ort
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageDraw, ImageFont, ImageOps
from werkzeug.security import generate_password_hash, check_password_hash
from flask import session
import secrets

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_DIR = BASE_DIR / "model_onnx"
UPLOAD_DIR = BASE_DIR / "backend" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ENGINE = "dual"  # YOLO is primary; CLIP runs independently for comparison.
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_BYTES = 8 * 1024 * 1024
CONF_THRESHOLD = float(os.getenv("YOLO_CONF_THRESHOLD", "0.25"))
UNCERTAIN_THRESHOLD = float(os.getenv("UNCERTAIN_THRESHOLD", "0.35"))

CLIP_ONNX_PATH = Path(os.getenv(
    "CLIP_ONNX_PATH", str(MODEL_DIR / "ecotrack_image_encoder.onnx")
))
CLIP_TEXT_PATH = Path(os.getenv(
    "CLIP_TEXT_PATH", str(MODEL_DIR / "ecotrack_text_embeddings.npy")
))
YOLO_ONNX_PATH = Path(os.getenv(
    "YOLO_ONNX_PATH", str(MODEL_DIR / "ecotrack_yolo.onnx")
))
# Accept the original exported filename too, so renaming is optional.
if not YOLO_ONNX_PATH.exists() and (MODEL_DIR / "best.onnx").exists():
    YOLO_ONNX_PATH = MODEL_DIR / "best.onnx"

CLASS_NAMES = ["Plastic", "Paper", "Metal", "Organic", "E-waste", "Glass", "Trash"]
CLASS_INDEX = {n.lower().replace("-", "").replace("_", ""): i for i, n in enumerate(CLASS_NAMES)}

CATEGORY_TO_BIN = {
    "Plastic": "Blue Recyclable Bin", "Paper": "Blue Recyclable Bin",
    "Metal": "Yellow Metal/Glass Bin", "Glass": "Yellow Metal/Glass Bin",
    "Organic": "Green Organic/Compost Bin", "E-waste": "Red Hazardous/E-Waste Bin",
    "Trash": "Black General Waste Bin",
}
CATEGORY_POINTS = {"Plastic": 15, "Paper": 10, "Metal": 20, "Glass": 20, "Organic": 10, "E-waste": 25, "Trash": 5}

BASELINE_BINS = [
    {"bin_id": 1, "bin_name": "Blue Recyclable Bin", "waste_categories_accepted": "Plastic, Paper", "fill_percentage": 30, "status": "Normal"},
    {"bin_id": 2, "bin_name": "Yellow Metal/Glass Bin", "waste_categories_accepted": "Metal, Glass", "fill_percentage": 20, "status": "Normal"},
    {"bin_id": 3, "bin_name": "Green Organic/Compost Bin", "waste_categories_accepted": "Organic", "fill_percentage": 45, "status": "Normal"},
    {"bin_id": 4, "bin_name": "Red Hazardous/E-Waste Bin", "waste_categories_accepted": "E-waste", "fill_percentage": 10, "status": "Normal"},
    {"bin_id": 5, "bin_name": "Black General Waste Bin", "waste_categories_accepted": "Trash", "fill_percentage": 25, "status": "Normal"},
]

# MySQL database configuration (existing database; no schema changes).
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASSWORD", ""),
    "database": os.getenv("DB_NAME", "ecotrack_db"),
    "port": int(os.getenv("DB_PORT", "3306"))
}


def get_db_connection():
    """Create a fresh MySQL connection."""
    return mysql.connector.connect(**DB_CONFIG)


app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
app.secret_key = os.getenv("SECRET_KEY", secrets.token_hex(32))
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False  # Localhost development
)
# ------------------------------------------------------------------ ONNX inference engines

clip_session = None
clip_text_embeddings = None
clip_input_name = None
yolo_session = None
yolo_input_name = None
yolo_input_size = 640

ORT_OPTIONS = ort.SessionOptions()
ORT_OPTIONS.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL


def _create_ort_session(model_path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Required ONNX model was not found: {model_path}\\n"
            "Place the exported model in ecotrack_web/model_onnx."
        )
    return ort.InferenceSession(
        str(model_path),
        sess_options=ORT_OPTIONS,
        providers=["CPUExecutionProvider"]
    )


# Load both ONNX models at startup. Every uploaded image is evaluated by both.
clip_session = _create_ort_session(CLIP_ONNX_PATH)
clip_input_name = clip_session.get_inputs()[0].name
clip_text_embeddings = np.load(CLIP_TEXT_PATH).astype(np.float32)
if clip_text_embeddings.shape != (8, 512):
    raise ValueError(
        "CLIP text embeddings must have shape (8, 512), "
        f"but found {clip_text_embeddings.shape}."
    )
clip_text_embeddings /= np.maximum(
    np.linalg.norm(clip_text_embeddings, axis=1, keepdims=True), 1e-12
)
print(f"[EcoTrack] CLIP ONNX loaded: {CLIP_ONNX_PATH}")

yolo_session = _create_ort_session(YOLO_ONNX_PATH)
yolo_input = yolo_session.get_inputs()[0]
yolo_input_name = yolo_input.name
shape = yolo_input.shape
if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
    yolo_input_size = int(shape[2])
print(f"[EcoTrack] YOLO ONNX loaded: {YOLO_ONNX_PATH}")
print(f"[EcoTrack] YOLO input: {yolo_input.shape}")
print("[EcoTrack] Mode: dual inference (YOLO primary + CLIP comparison)")


def _softmax(values):
    values = np.asarray(values, dtype=np.float32)
    values = values - np.max(values)
    exp_values = np.exp(values)
    return exp_values / np.maximum(exp_values.sum(), 1e-12)


def _clip_preprocess(img):
    """OpenCLIP ViT-B/32 inference preprocessing (224px, bicubic, CLIP normalization)."""
    input_shape = clip_session.get_inputs()[0].shape
    size = 224
    if len(input_shape) == 4 and isinstance(input_shape[2], int):
        size = int(input_shape[2])

    image = img.convert("RGB")
    width, height = image.size
    if width <= height:
        new_width = size
        new_height = int(round(height * size / width))
    else:
        new_height = size
        new_width = int(round(width * size / height))

    image = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
    left = max(0, (new_width - size) // 2)
    top = max(0, (new_height - size) // 2)
    image = image.crop((left, top, left + size, top + size))

    array = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    array = (array - mean) / std
    return np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32)


def clip_probs(img):
    """Return 8 CLIP probabilities: seven waste classes plus Background."""
    tensor = _clip_preprocess(img)
    features = clip_session.run(None, {clip_input_name: tensor})[0]
    features = np.asarray(features, dtype=np.float32).reshape(1, -1)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    logits = 100.0 * np.matmul(features, clip_text_embeddings.T)[0]
    return _softmax(logits)


def clip_predict(img):
    """Independent CLIP prediction; its score is not averaged with YOLO confidence."""
    probabilities = clip_probs(img)
    if int(probabilities.argmax()) == 7 and float(probabilities[7]) >= 0.80:
        return None, float(probabilities[7])
    waste_probabilities = probabilities[:7]
    total = float(waste_probabilities.sum())
    if total <= 1e-12:
        return None, float(probabilities.max())
    waste_probabilities = waste_probabilities / total
    class_id = int(waste_probabilities.argmax())
    return CLASS_NAMES[class_id], float(waste_probabilities[class_id])


def _letterbox_for_yolo(img):
    """PIL equivalent of centered 640x640 YOLO letterboxing."""
    image = img.convert("RGB")
    original_width, original_height = image.size
    size = yolo_input_size
    scale = min(size / original_width, size / original_height)
    resized_width = int(round(original_width * scale))
    resized_height = int(round(original_height * scale))
    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)

    pad_x = (size - resized_width) / 2
    pad_y = (size - resized_height) / 2
    left = int(round(pad_x - 0.1))
    top = int(round(pad_y - 0.1))

    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(resized, (left, top))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32)
    return tensor, scale, left, top, original_width, original_height


def _annotate_detection(img, label, confidence, pixel_box):
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    x1, y1, x2, y2 = pixel_box
    width, height = out.size
    thickness = max(3, width // 200)
    draw.rectangle((x1, y1, x2, y2), outline=(47, 125, 79), width=thickness)
    text = f"{label} {confidence * 100:.1f}%"
    try:
        font = ImageFont.load_default(size=max(16, width // 25))
    except TypeError:
        font = ImageFont.load_default()
    bounds = draw.textbbox((0, 0), text, font=font)
    label_bottom = min(height, y1 + bounds[3] + 12)
    draw.rectangle((x1, y1, min(width, x1 + bounds[2] + 12), label_bottom), fill=(47, 125, 79))
    draw.text((x1 + 6, y1 + 4), text, fill="white", font=font)
    return out



def yolo_detect(img):
    """Run YOLO ONNX and print diagnostic information about its outputs."""

    tensor, scale, pad_left, pad_top, original_width, original_height = (
        _letterbox_for_yolo(img)
    )

    outputs = yolo_session.run(None, {yolo_input_name: tensor})

    print("\n========== YOLO ONNX DEBUG ==========")
    print("Model path:", YOLO_ONNX_PATH)
    print("Number of outputs:", len(outputs))

    for i, output in enumerate(outputs):
        arr = np.asarray(output)
        print(f"Output {i} shape:", arr.shape)
        print("Output sample:", arr.reshape(-1, arr.shape[-1])[:3])

    print("=====================================\n")

    detections = np.asarray(outputs[0], dtype=np.float32)

    if detections.ndim == 3:
        detections = detections[0]

    detections = detections.reshape(-1, detections.shape[-1])

    if detections.shape[-1] < 6:
        raise RuntimeError(
            "Unexpected YOLO ONNX output format. "
            f"Received shape: {detections.shape}"
        )

    valid = []

    for row in detections:
        x1, y1, x2, y2, confidence, class_id_value = row[:6]

        class_id = int(round(float(class_id_value)))

        if not np.isfinite(confidence) or confidence < CONF_THRESHOLD:
            continue

        if class_id < 0 or class_id >= len(CLASS_NAMES):
            continue

        x1 = (float(x1) - pad_left) / scale
        y1 = (float(y1) - pad_top) / scale
        x2 = (float(x2) - pad_left) / scale
        y2 = (float(y2) - pad_top) / scale

        x1 = max(0.0, min(float(original_width), x1))
        y1 = max(0.0, min(float(original_height), y1))
        x2 = max(0.0, min(float(original_width), x2))
        y2 = max(0.0, min(float(original_height), y2))

        if x2 <= x1 or y2 <= y1:
            continue

        valid.append(
            (float(confidence), class_id, (x1, y1, x2, y2))
        )

    if not valid:
        return None

    confidence, class_id, pixel_box = max(
        valid, key=lambda item: item[0]
    )

    label = CLASS_NAMES[class_id]

    normalized_box = [
        round(pixel_box[0] / original_width, 4),
        round(pixel_box[1] / original_height, 4),
        round(pixel_box[2] / original_width, 4),
        round(pixel_box[3] / original_height, 4),
    ]

    annotated = _annotate_detection(
        img, label, confidence, pixel_box
    )

    return label, confidence, normalized_box, annotated



def annotate(img, label, conf):
    """Draw a full-image label for CLIP classification."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    width, height = out.size
    thickness = max(3, width // 150)
    draw.rectangle([thickness, thickness, width - thickness, height - thickness],
                   outline=(47, 125, 79), width=thickness)
    try:
        font = ImageFont.load_default(size=max(16, width // 25))
    except TypeError:
        font = ImageFont.load_default()
    text = f"{label} {conf * 100:.1f}%"
    bounds = draw.textbbox((0, 0), text, font=font)
    draw.rectangle([thickness, thickness, thickness + bounds[2] + 14,
                    thickness + bounds[3] + 14], fill=(47, 125, 79))
    draw.text((thickness + 7, thickness + 5), text, fill="white", font=font)
    return out


def classify(img):
    """Return (label|None, confidence, normalized box, annotated PIL image)."""
    if ENGINE in {"det", "hybrid"}:
        detection = yolo_detect(img)
        if detection is not None:
            return detection
        if ENGINE == "det":
            return None, 0.0, None, img
        # Hybrid mode uses CLIP only when YOLO does not produce a detection.

    probabilities = clip_probs(img)
    if int(probabilities.argmax()) == 7 and float(probabilities[7]) >= 0.80:
        return None, float(probabilities[7]), None, img

    waste_probabilities = probabilities[:7]
    total = float(waste_probabilities.sum())
    if total <= 1e-12:
        return None, float(probabilities.max()), None, img
    waste_probabilities = waste_probabilities / total

    class_id = int(waste_probabilities.argmax())
    label = CLASS_NAMES[class_id]
    confidence = float(waste_probabilities[class_id])
    return label, confidence, [0.0, 0.0, 1.0, 1.0], annotate(img, label, confidence)


# ------------------------------------------------------------------ helpers & routes
def _bin_status(fill):
    return "Full" if fill >= 85 else "High" if fill >= 65 else "Normal"


def _allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _get_user(user_id):
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        cursor.execute(
            "SELECT user_id, username, total_eco_points FROM users WHERE user_id = %s",
            (user_id,)
        )
        return cursor.fetchone()
    finally:
        cursor.close()
        conn.close()


@app.get("/")
def index():
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.get("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(str(UPLOAD_DIR), filename)


@app.get("/api/users")
def list_users():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        cursor.execute(
            "SELECT user_id, username, total_eco_points FROM users ORDER BY user_id"
        )
        return jsonify(cursor.fetchall())
    finally:
        cursor.close()
        conn.close()


@app.post("/api/users/signup")
def signup_user():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if len(username) < 3 or len(username) > 100:
        return jsonify({"error": "Username must contain 3–100 characters."}), 400

    if len(password) < 8:
        return jsonify({"error": "Password must contain at least 8 characters."}), 400

    password_hash = generate_password_hash(password)

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        cursor.execute(
            "SELECT user_id FROM users WHERE LOWER(username) = LOWER(%s)",
            (username,)
        )
        if cursor.fetchone():
            return jsonify({"error": "Username already exists. Please log in."}), 409

        cursor.execute(
            """INSERT INTO users (username, password_hash, total_eco_points)
               VALUES (%s, %s, 0)""",
            (username, password_hash)
        )
        conn.commit()

        user_id = cursor.lastrowid
        session.clear()
        session["user_id"] = user_id

        return jsonify({
            "message": "Account created successfully.",
            "user": {
                "user_id": user_id,
                "username": username,
                "total_eco_points": 0
            }
        }), 201

    except mysql.connector.Error:
        conn.rollback()
        app.logger.exception("Signup database error")
        return jsonify({"error": "Could not create account."}), 500

    finally:
        cursor.close()
        conn.close()


@app.post("/api/users/login")
def login_user():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if not username or not password:
        return jsonify({"error": "Enter both username and password."}), 400

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        cursor.execute(
            """SELECT user_id, username, total_eco_points, password_hash
               FROM users WHERE LOWER(username) = LOWER(%s)
               LIMIT 1""",
            (username,)
        )
        user = cursor.fetchone()

        if not user or not user["password_hash"]:
            return jsonify({
                "error": "Account not found or password not set. Please sign up."
            }), 401

        if not check_password_hash(user["password_hash"], password):
            return jsonify({"error": "Incorrect username or password."}), 401

        session.clear()
        session["user_id"] = user["user_id"]

        return jsonify({
            "message": "Login successful.",
            "user": {
                "user_id": user["user_id"],
                "username": user["username"],
                "total_eco_points": user["total_eco_points"]
            }
        })

    finally:
        cursor.close()
        conn.close()


@app.post("/api/users/logout")
def logout_user():
    session.clear()
    return jsonify({"message": "Logged out successfully."})


@app.get("/api/users/me")
def current_user():
    user_id = session.get("user_id")

    if not user_id:
        return jsonify({"error": "Please log in."}), 401

    user = _get_user(user_id)

    if not user:
        session.clear()
        return jsonify({"error": "Account not found. Please log in again."}), 401

    return jsonify({"user": user})


@app.get("/api/dashboard")
def dashboard():
    # Get the logged-in user's ID from the session
    user_id = session.get("user_id")

    if not user_id:
        return jsonify({"error": "Please log in."}), 401

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        cursor.execute(
            "SELECT user_id, username, total_eco_points "
            "FROM users WHERE user_id = %s",
            (user_id,)
        )

        selected = cursor.fetchone()

        if not selected:
            session.clear()
            return jsonify({"error": "Please log in again."}), 401

        cursor.execute(
            "SELECT bin_id, bin_name, waste_categories_accepted, "
            "fill_percentage, status FROM simulated_bins ORDER BY bin_id"
        )
        bins = cursor.fetchall()

        counts = {cat: 0 for cat in CLASS_NAMES}

        cursor.execute(
            "SELECT predicted_category, COUNT(*) AS item_count "
            "FROM waste_records GROUP BY predicted_category"
        )

        for row in cursor.fetchall():
            if row["predicted_category"] in counts:
                counts[row["predicted_category"]] = row["item_count"]

        cursor.execute(
            "SELECT COUNT(*) AS total_items, "
            "COALESCE(SUM(points_awarded), 0) AS total_points "
            "FROM waste_records"
        )
        totals = cursor.fetchone()

        return jsonify({
            "user": selected,
            "user_points": selected["total_eco_points"] if selected else 0,
            "bins": bins,
            "category_counts": counts,
            "total_items": totals["total_items"],
            "total_points_awarded": totals["total_points"]
        })

    finally:
        cursor.close()
        conn.close()


@app.get("/api/history")
def history():

    # Get logged-in user's ID from Flask session
    user_id = session.get("user_id")

    if not user_id:
        return jsonify({"error": "Please log in."}), 401

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        cursor.execute(
            """
            SELECT r.record_id, r.user_id, u.username,
                   r.image_filename, r.predicted_category,
                   r.confidence_score, r.recommended_bin,
                   r.points_awarded, r.created_at
            FROM waste_records r
            JOIN users u ON r.user_id = u.user_id
            WHERE r.user_id = %s
            ORDER BY r.record_id DESC
            """,
            (user_id,)
        )

        records = cursor.fetchall()

        for record in records:
            if record["created_at"]:
                record["created_at"] = record["created_at"].strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

            record["image_url"] = f"/uploads/{record['image_filename']}"

        return jsonify(records)

    finally:
        cursor.close()
        conn.close()

@app.get("/api/leaderboard")
def leaderboard():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        cursor.execute(
            """
            SELECT
                ROW_NUMBER() OVER (
                    ORDER BY total_eco_points DESC, user_id ASC
                ) AS `rank`,
                user_id,
                username,
                total_eco_points
            FROM users
            ORDER BY total_eco_points DESC, user_id ASC
            """
        )
        return jsonify(cursor.fetchall())

    finally:
        cursor.close()
        conn.close()


@app.post("/api/bins/reset")
def reset_bins():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        for b in BASELINE_BINS:
            cursor.execute(
                """
                UPDATE simulated_bins
                SET fill_percentage = %s, status = %s
                WHERE bin_id = %s
                """,
                (b["fill_percentage"], b["status"], b["bin_id"])
            )

        conn.commit()

        cursor.execute(
            """
            SELECT bin_id, bin_name, waste_categories_accepted,
                   fill_percentage, status
            FROM simulated_bins ORDER BY bin_id
            """
        )

        return jsonify({
            "bins": cursor.fetchall(),
            "message": "Bins reset to baseline."
        })

    except mysql.connector.Error:
        conn.rollback()
        app.logger.exception("Bin reset database error")
        return jsonify({"error": "Could not reset bins."}), 500

    finally:
        cursor.close()
        conn.close()


def _save_confirmed_record(user_id, label, confidence, pil_img, box=None, manual=False):
    """Save an accepted prediction and update points/bin in one DB transaction."""
    ann_name = f"ann_{int(time.time())}_{uuid.uuid4().hex[:8]}.jpg"
    image_path = UPLOAD_DIR / ann_name
    if manual:
        annotated = pil_img.copy().convert("RGB")
        draw = ImageDraw.Draw(annotated)
        width, height = annotated.size
        thickness = max(3, width // 150)
        draw.rectangle([thickness, thickness, width - thickness, height - thickness],
                       outline=(47, 125, 79), width=thickness)
        try:
            font = ImageFont.load_default(size=max(16, width // 25))
        except TypeError:
            font = ImageFont.load_default()
        text = f"Manually verified: {label}"
        bounds = draw.textbbox((0, 0), text, font=font)
        draw.rectangle([thickness, thickness, thickness + bounds[2] + 14,
                        thickness + bounds[3] + 14], fill=(47, 125, 79))
        draw.text((thickness + 7, thickness + 5), text, fill="white", font=font)
    else:
        annotated = annotate(pil_img, label, confidence)
    annotated.save(image_path, format="JPEG", quality=90)

    recommended_bin = CATEGORY_TO_BIN[label]
    points = CATEGORY_POINTS[label]
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT fill_percentage FROM simulated_bins WHERE bin_name = %s FOR UPDATE",
            (recommended_bin,)
        )
        bin_row = cursor.fetchone()
        if not bin_row:
            raise RuntimeError(f"Bin not found in database: {recommended_bin}")

        new_fill = min(100, int(bin_row["fill_percentage"]) + 5)
        new_status = _bin_status(new_fill)
        cursor.execute(
            """INSERT INTO waste_records
               (user_id, image_filename, predicted_category, confidence_score,
                recommended_bin, points_awarded)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            (user_id, ann_name, label, round(float(confidence), 4), recommended_bin, points)
        )
        cursor.execute(
            "UPDATE users SET total_eco_points = total_eco_points + %s WHERE user_id = %s",
            (points, user_id)
        )
        cursor.execute(
            "UPDATE simulated_bins SET fill_percentage = %s, status = %s WHERE bin_name = %s",
            (new_fill, new_status, recommended_bin)
        )
        cursor.execute("SELECT total_eco_points FROM users WHERE user_id = %s", (user_id,))
        updated_user = cursor.fetchone()
        conn.commit()
        return {
            "uncertain": False,
            "category": label,
            "confidence": round(float(confidence), 4),
            "confidence_percent": round(float(confidence) * 100, 1),
            "confidence_label": "Model score" if not manual else "Manual confirmation",
            "manual_confirmation": bool(manual),
            "recommended_bin": recommended_bin,
            "points_awarded": points,
            "annotated_image_url": f"/uploads/{ann_name}",
            "total_user_points": updated_user["total_eco_points"],
            "box": box,
            "engine": ENGINE
        }
    except Exception:
        if conn:
            conn.rollback()
        if image_path.exists():
            image_path.unlink()
        raise
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()



@app.post("/api/predict")
def predict():
    # Get the logged-in user's ID from the Flask session
    user_id = session.get("user_id")

    if not user_id:
        return jsonify({
            "error": "Please log in before classifying waste."
        }), 401

    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]

    if not file.filename or not _allowed_file(file.filename):
        return jsonify({
            "error": "Unsupported file type. Use JPG, PNG, or WEBP."
        }), 400

    raw_bytes = file.read()

    if not raw_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    if len(raw_bytes) > MAX_BYTES:
        return jsonify({"error": "File exceeds the 8 MB limit."}), 400

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            pil_img = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return jsonify({"error": "Could not decode image file."}), 400

    # YOLO prediction
    try:
        yolo_result = yolo_detect(pil_img)
    except Exception:
        app.logger.exception("YOLO ONNX inference failed")
        return jsonify({
            "error": "YOLO detection failed. Check the ONNX model and try again."
        }), 500

    # CLIP prediction
    try:
        clip_label, clip_conf = clip_predict(pil_img)

        clip_result = {
            "prediction": clip_label,
            "confidence": round(float(clip_conf), 4),
            "confidence_percent": round(float(clip_conf) * 100, 1)
        }

    except Exception:
        app.logger.exception("CLIP ONNX inference failed")

        clip_result = {
            "prediction": None,
            "confidence": None,
            "confidence_percent": None,
            "error": "CLIP comparison unavailable."
        }

    # Extract predictions
    yolo_label = yolo_result[0] if yolo_result else None
    yolo_conf = float(yolo_result[1]) if yolo_result else None
    box = yolo_result[2] if yolo_result else None

    clip_prediction = clip_result.get("prediction")

    models_agree = bool(
        yolo_label
        and clip_prediction
        and yolo_label == clip_prediction
    )

    # Automatically accept only when both models agree
    # and YOLO confidence is sufficiently high.
    if (
        yolo_label
        and yolo_conf is not None
        and yolo_conf >= UNCERTAIN_THRESHOLD
        and models_agree
    ):
        result = _save_confirmed_record(
            user_id,
            yolo_label,
            yolo_conf,
            pil_img,
            box,
            manual=False
        )

        result.update({
            "yolo_prediction": yolo_label,
            "yolo_confidence": round(yolo_conf, 4),
            "yolo_confidence_percent": round(yolo_conf * 100, 1),
            "clip_prediction": clip_prediction,
            "clip_confidence": clip_result.get("confidence"),
            "clip_confidence_percent": clip_result.get("confidence_percent"),
            "models_agree": models_agree,
            "final_source": "YOLOv8 + CLIP",
            "model_warning": None
        })

        return jsonify(result)

    # Manual verification when models disagree,
    # either model cannot identify the item, or YOLO confidence is low.
    pending_id = uuid.uuid4().hex
    pending_path = UPLOAD_DIR / f"pending_{pending_id}.jpg"

    pil_img.save(pending_path, format="JPEG", quality=92)

    if yolo_label and clip_prediction and not models_agree:
        warning = (
            f"The models disagree: YOLOv8 predicts {yolo_label}, "
            f"while CLIP predicts {clip_prediction}. "
            "Please select the correct category."
        )
    else:
        warning = (
            "The prediction is uncertain. Please select the correct category."
        )

    return jsonify({
        "uncertain": True,
        "needs_confirmation": True,
        "pending_id": pending_id,
        "warning": warning,
        "yolo_prediction": yolo_label,
        "yolo_confidence": (
            round(yolo_conf, 4) if yolo_conf is not None else None
        ),
        "yolo_confidence_percent": (
            round(yolo_conf * 100, 1) if yolo_conf is not None else None
        ),
        "clip_prediction": clip_prediction,
        "clip_confidence": clip_result.get("confidence"),
        "clip_confidence_percent": clip_result.get("confidence_percent"),
        "models_agree": models_agree,
        "final_source": "Manual verification required",
        "categories": CLASS_NAMES
    })



@app.post("/api/confirm")
def confirm_prediction():
    user_id = session.get("user_id")

    if not user_id:
        return jsonify({
        "error": "Please log in before confirming a category."
    }), 401

    data = request.get_json(silent=True) or {}

    pending_id = str(data.get("pending_id") or "")
    if len(pending_id) != 32 or any(c not in "0123456789abcdef" for c in pending_id):
        return jsonify({"error": "Invalid or expired verification request. Upload the image again."}), 400
    category = str(data.get("category") or "").strip()
    if category not in CLASS_NAMES:
        return jsonify({"error": "Please select a valid waste category."}), 400

    pending_path = UPLOAD_DIR / f"pending_{pending_id}.jpg"
    if not pending_path.is_file():
        return jsonify({"error": "This verification request has expired. Please upload the image again."}), 404
    try:
        with Image.open(pending_path) as im:
            pil_img = im.convert("RGB")
        # A manual label is not represented as an AI confidence score.
        result = _save_confirmed_record(user_id, category, 0.0, pil_img, box=None, manual=True)
        pending_path.unlink(missing_ok=True)
        result["message"] = "Category confirmed. Eco-Points and bin status have been updated."
        return jsonify(result)
    except Exception:
        app.logger.exception("Manual confirmation save failed")
        return jsonify({"error": "Could not save the confirmed item. Please try again."}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
