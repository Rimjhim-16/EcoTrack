"""EcoTrack backend: Flask + YOLOv8 + MySQL.
Run from anywhere:  python backend/app.py
Env vars: DB_HOST, DB_USER, DB_PASSWORD, DB_NAME, MODEL_PATH"""
import os
import random
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import mysql.connector
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image
from werkzeug.exceptions import HTTPException

BASE_DIR = Path(__file__).resolve().parent
WEB_ROOT = BASE_DIR.parent
FRONTEND_DIR = WEB_ROOT / "frontend"
UPLOAD_DIR = FRONTEND_DIR / "uploads"
ANNOTATED_DIR = FRONTEND_DIR / "annotated"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = os.getenv("MODEL_PATH", str(WEB_ROOT / "model" / "best.pt"))
DB_CONFIG = dict(
    host=os.getenv("DB_HOST", "localhost"),
    user=os.getenv("DB_USER", "root"),
    password=os.getenv("DB_PASSWORD", ""),
    database=os.getenv("DB_NAME", "ecotrack_db"),
)
CONF = 0.25
ALLOWED_EXT = {"jpg", "jpeg", "png", "webp"}
MAX_BYTES = 8 * 1024 * 1024
UNCERTAIN_MSG = "Uncertain prediction — please upload a clearer photo or verify manually."

CLASSES = {0: "Plastic", 1: "Paper", 2: "Metal", 3: "Organic", 4: "E-waste", 5: "Glass", 6: "Trash"}
BLUE, YELLOW = "Blue Recyclable Bin", "Yellow Metal/Glass Bin"
GREEN, RED, BLACK = "Green Organic/Compost Bin", "Red Hazardous/E-Waste Bin", "Black General Waste Bin"
RULES = {  # category -> (recommended bin, eco-points)
    "Plastic": (BLUE, 10), "Paper": (BLUE, 10),
    "Metal": (YELLOW, 15), "Glass": (YELLOW, 15),
    "Organic": (GREEN, 10), "E-waste": (RED, 25), "Trash": (BLACK, 5),
}
BASELINE = {BLUE: 30, YELLOW: 20, GREEN: 45, RED: 10, BLACK: 25}

# Flask is instantiated exactly once.
app = Flask(__name__, template_folder=str(FRONTEND_DIR), static_folder=str(FRONTEND_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
CORS(app)

model = None
if not Path(MODEL_PATH).is_file():
    print(f"[EcoTrack] WARNING: model weights not found at {MODEL_PATH}. "
          "The UI will run, but /api/predict will return 503 until best.pt is placed there.")
else:
    try:
        from ultralytics import YOLO
        model = YOLO(MODEL_PATH)
        print(f"[EcoTrack] Model loaded: {MODEL_PATH}")
    except Exception as exc:
        print(f"[EcoTrack] WARNING: failed to load model ({exc}). /api/predict will return 503.")


@contextmanager
def db():
    conn = mysql.connector.connect(**DB_CONFIG)
    try:
        cur = conn.cursor(dictionary=True)
        yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def clean(rows):
    for r in rows:
        for k, v in r.items():
            if isinstance(v, datetime):
                r[k] = v.strftime("%Y-%m-%d %H:%M:%S")
    return rows


def err(message, code=400):
    return jsonify(error=message), code


def bin_status(fill):
    return "Full" if fill >= 100 else "Nearly Full" if fill >= 80 else "Normal"


@app.errorhandler(Exception)
def handle_error(e):
    if isinstance(e, HTTPException):
        if e.code == 413:
            return err("File too large. Maximum size is 8 MB.", 413)
        return err(e.description or e.name, e.code or 500)
    if isinstance(e, mysql.connector.Error):
        print(f"[EcoTrack] Database error: {e}")
        return err("Database unavailable. Check that MySQL is running and DB_* settings are correct.", 500)
    print(f"[EcoTrack] Unexpected error: {e!r}")
    return err("Unexpected server error. See the server console for details.", 500)


@app.get("/")
def index():
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.get("/api/users")
def users():
    with db() as cur:
        cur.execute("SELECT user_id, username, total_eco_points FROM users ORDER BY user_id")
        return jsonify(clean(cur.fetchall()))


@app.post("/api/predict")
def predict():
    f = request.files.get("image")
    if f is None or not f.filename:
        return err("No image file provided.")
    ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
    if ext not in ALLOWED_EXT:
        return err("Invalid file type. Allowed formats: .jpg, .jpeg, .png, .webp")
    try:
        user_id = int(request.form.get("user_id", ""))
    except ValueError:
        return err("A valid user_id is required.")
    try:
        img = Image.open(f.stream)
        img.load()
        img = img.convert("RGB")
    except Exception:
        return err("The file is not a valid image or is corrupted.")
    if model is None:
        return err("Model not loaded. Place best.pt in the model/ folder and restart the server.", 503)

    with db() as cur:
        cur.execute("SELECT user_id FROM users WHERE user_id=%s", (user_id,))
        if cur.fetchone() is None:
            return err("User not found.", 404)

    res = model.predict(img, conf=CONF, verbose=False)[0]
    if len(res.boxes) == 0:
        return jsonify(uncertain=True, warning=UNCERTAIN_MSG)
    i = int(res.boxes.conf.argmax())
    category = CLASSES.get(int(res.boxes.cls[i]))
    if category is None:
        return jsonify(uncertain=True, warning=UNCERTAIN_MSG)
    confidence = round(float(res.boxes.conf[i]), 4)
    bin_name, points = RULES[category]

    filename = f"{uuid.uuid4().hex}.jpg"
    up_path, an_path = UPLOAD_DIR / filename, ANNOTATED_DIR / filename
    img.save(up_path, quality=90)
    Image.fromarray(np.ascontiguousarray(res.plot()[..., ::-1])).save(an_path, quality=90)

    try:
        with db() as cur:
            cur.execute(
                "INSERT INTO waste_records (user_id, image_filename, predicted_category, confidence_score,"
                " recommended_bin, points_awarded) VALUES (%s,%s,%s,%s,%s,%s)",
                (user_id, filename, category, confidence, bin_name, points))
            cur.execute("UPDATE users SET total_eco_points = total_eco_points + %s WHERE user_id=%s", (points, user_id))
            cur.execute("SELECT fill_percentage FROM simulated_bins WHERE bin_name=%s FOR UPDATE", (bin_name,))
            row = cur.fetchone()
            if row:
                fill = min(100, row["fill_percentage"] + random.randint(2, 5))
                cur.execute("UPDATE simulated_bins SET fill_percentage=%s, status=%s WHERE bin_name=%s",
                            (fill, bin_status(fill), bin_name))
            cur.execute("SELECT total_eco_points FROM users WHERE user_id=%s", (user_id,))
            total = cur.fetchone()["total_eco_points"]
    except Exception:
        up_path.unlink(missing_ok=True)
        an_path.unlink(missing_ok=True)
        raise

    return jsonify(uncertain=False, category=category, confidence=confidence, recommended_bin=bin_name,
                   points_awarded=points, total_user_points=total, annotated_image_url=f"/annotated/{filename}")


@app.get("/api/dashboard")
def dashboard():
    uid = request.args.get("user_id", type=int)
    with db() as cur:
        counts = {c: 0 for c in CLASSES.values()}
        cur.execute("SELECT predicted_category AS c, COUNT(*) AS n FROM waste_records GROUP BY predicted_category")
        for r in cur.fetchall():
            if r["c"] in counts:
                counts[r["c"]] = r["n"]
        cur.execute("SELECT COUNT(*) AS n, COALESCE(SUM(points_awarded),0) AS p FROM waste_records")
        tot = cur.fetchone()
        user_points = None
        if uid is not None:
            cur.execute("SELECT total_eco_points FROM users WHERE user_id=%s", (uid,))
            row = cur.fetchone()
            user_points = row["total_eco_points"] if row else None
        cur.execute("SELECT bin_id, bin_name, waste_categories_accepted, fill_percentage, status, last_updated"
                    " FROM simulated_bins ORDER BY bin_id")
        bins = clean(cur.fetchall())
    return jsonify(total_items=int(tot["n"]), total_points_awarded=int(tot["p"]), category_counts=counts,
                   user_points=user_points, bins=bins)


@app.get("/api/history")
def history():
    with db() as cur:
        cur.execute(
            "SELECT r.record_id, u.username, r.image_filename, r.predicted_category, r.confidence_score,"
            " r.recommended_bin, r.points_awarded, r.created_at FROM waste_records r"
            " JOIN users u ON u.user_id = r.user_id ORDER BY r.created_at DESC, r.record_id DESC LIMIT 500")
        rows = clean(cur.fetchall())
    for r in rows:
        r["image_url"] = f"/uploads/{r['image_filename']}"
    return jsonify(rows)


@app.get("/api/leaderboard")
def leaderboard():
    with db() as cur:
        cur.execute("SELECT user_id, username, total_eco_points FROM users ORDER BY total_eco_points DESC, username")
        rows = cur.fetchall()
    for n, r in enumerate(rows, 1):
        r["rank"] = n
    return jsonify(rows)


@app.post("/api/bins/reset")
def reset_bins():
    with db() as cur:
        for name, level in BASELINE.items():
            cur.execute("UPDATE simulated_bins SET fill_percentage=%s, status='Normal' WHERE bin_name=%s", (level, name))
    return jsonify(message="Simulated bins reset to baseline levels.")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
