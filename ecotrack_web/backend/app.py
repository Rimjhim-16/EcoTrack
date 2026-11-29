"""EcoTrack backend (demo memory mode) with switchable inference engines.

ECOTRACK_ENGINE (env var):
  clip    zero-shot CLIP, no training, works today          (default)
  cls     YOLOv8 classification model (model/best.pt must be a *-cls model)
  hybrid  average of CLIP and cls probabilities (most robust once cls is trained)
  det     your old YOLO detection model (legacy)
Extra optional env vars: UNCERTAIN_THRESHOLD (0.35), CLIP_ARCH (ViT-B-32), CLIP_WEIGHTS (laion2b_s34b_b79k), PORT.
The JSON response schema is unchanged (plus optional "box" and "engine" keys)."""
import io
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "model" / "best.pt")))
UPLOAD_DIR = BASE_DIR / "backend" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ENGINE = os.getenv("ECOTRACK_ENGINE", "clip").lower()
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_BYTES = 8 * 1024 * 1024
CONF_THRESHOLD = 0.25                                   # legacy detector only
UNCERTAIN_THRESHOLD = float(os.getenv("UNCERTAIN_THRESHOLD", "0.35"))

CLASS_NAMES = ["Plastic", "Paper", "Metal", "Organic", "E-waste", "Glass", "Trash"]  # index = class id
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
DEMO_USERS = [
    {"user_id": 1, "username": "demo_user", "total_eco_points": 40},
    {"user_id": 2, "username": "aarav", "total_eco_points": 185},
    {"user_id": 3, "username": "meera", "total_eco_points": 120},
    {"user_id": 4, "username": "kabir", "total_eco_points": 65},
]
state = {"users": [dict(u) for u in DEMO_USERS], "bins": [dict(b) for b in BASELINE_BINS], "records": []}

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")

# ------------------------------------------------------------------ engines
PROMPTS = {
    "Plastic": [
        "a photo of a plastic bottle",
        "a photo of a plastic container",
        "a photo of a plastic bag",
        "a photo of a plastic cup",
        "a photo of plastic packaging",
    ],
    "Paper": [
        "a photo of a sheet of paper",
        "a photo of folded paper or a receipt or bill",
        "a photo of a notebook page or document",
        "a photo of cardboard",
        "a photo of a paper bag or paper cup",
        "a photo of a newspaper",
        "a photo of a paper box",
    ],
    "Metal": [
        "a photo of a metal can",
        "a photo of an aluminium tin can",
        "a photo of a metal object",
        "a photo of crumpled aluminium foil",
        "a photo of a metal spoon or tool",
    ],
    "Organic": [
        "a photo of food waste",
        "a photo of a fruit or vegetable peel",
        "a photo of a banana peel",
        "a photo of leaves and plant waste",
        "a photo of a piece of fruit",
    ],
    "E-waste": [
        "a photo of an electronic device",
        "a photo of a USB cable or charger",
        "a photo of a battery",
        "a photo of a circuit board",
        "a photo of a mobile phone",
    ],
    "Glass": [
        "a photo of a glass bottle",
        "a photo of a glass jar",
        "a photo of a drinking glass",
        "a photo of transparent glassware",
        "a photo of broken glass",
    ],
    "Trash": [
        "a photo of general rubbish",
        "a photo of a dirty used tissue or wrapper",
        "a photo of a chip packet or snack wrapper",
        "a photo of styrofoam",
        "a photo of mixed garbage",
    ],
    "Background": [
        "a photo of an empty white table",
        "a photo of a blank background",
        "a photo of a hand with nothing",
    ],
}

clip_model = clip_pre = TEXT = torch = None
yolo = None

if ENGINE in {"clip", "hybrid"}:
    import torch
    import open_clip
    arch, weights = os.getenv("CLIP_ARCH", "ViT-B-32"), os.getenv("CLIP_WEIGHTS", "laion2b_s34b_b79k")
    clip_model, _, clip_pre = open_clip.create_model_and_transforms(arch, pretrained=weights)
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer(arch)
    with torch.no_grad():
        rows = []
        for name in CLASS_NAMES + ["Background"]:
            t = clip_model.encode_text(tokenizer(PROMPTS[name]))
            t = t / t.norm(dim=-1, keepdim=True)
            m = t.mean(0)
            rows.append(m / m.norm())
        TEXT = torch.stack(rows)
    print(f"[EcoTrack] CLIP loaded ({arch}/{weights})")

if ENGINE in {"cls", "hybrid", "det"}:
    from ultralytics import YOLO
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model weights not found at {MODEL_PATH}")
    yolo = YOLO(str(MODEL_PATH))
    task = getattr(yolo, "task", "?")
    if ENGINE in {"cls", "hybrid"} and task != "classify":
        raise RuntimeError(f"ECOTRACK_ENGINE={ENGINE} needs a classification model but {MODEL_PATH} is '{task}'. "
                           "Train yolov8s-cls (train_cls.py) or use ECOTRACK_ENGINE=clip.")
    print(f"[EcoTrack] YOLO loaded ({task}): {MODEL_PATH}")

if ENGINE not in {"clip", "cls", "hybrid", "det"}:
    raise ValueError("ECOTRACK_ENGINE must be one of: clip, cls, hybrid, det")
print(f"[EcoTrack] Engine: {ENGINE}")


def clip_probs(img):
    """8 probabilities: 7 classes + Background."""
    with torch.no_grad():
        f = clip_model.encode_image(clip_pre(img).unsqueeze(0))
        f = f / f.norm(dim=-1, keepdim=True)
        return (100.0 * f @ TEXT.T).softmax(dim=-1)[0].numpy()


def cls_probs(img):
    """7 probabilities in OUR class order (YOLO-cls orders classes alphabetically, so map by name)."""
    res = yolo.predict(source=img, verbose=False)[0]
    data = res.probs.data.cpu().numpy()
    vec = np.zeros(len(CLASS_NAMES))
    for i, n in res.names.items():
        key = str(n).lower().replace("-", "").replace("_", "")
        if key in CLASS_INDEX:
            vec[CLASS_INDEX[key]] = data[int(i)]
    return vec


def annotate(img, label, conf):
    out = img.copy()
    d = ImageDraw.Draw(out)
    w, h = out.size
    t = max(3, w // 150)
    d.rectangle([t, t, w - t, h - t], outline=(47, 125, 79), width=t)
    try:
        font = ImageFont.load_default(size=max(16, w // 25))
    except TypeError:
        font = ImageFont.load_default()
    text = f"{label} {conf * 100:.1f}%"
    bb = d.textbbox((0, 0), text, font=font)
    d.rectangle([t, t, t + bb[2] + 14, t + bb[3] + 14], fill=(47, 125, 79))
    d.text((t + 7, t + 5), text, fill="white", font=font)
    return out


def classify(img):
    """Return (label|None, confidence, normalised box [x1,y1,x2,y2], annotated PIL image)."""
    if ENGINE == "det":
        res = yolo.predict(source=img, conf=CONF_THRESHOLD, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None, 0.0, None, img
        i = int(res.boxes.conf.argmax())
        label = CLASS_NAMES[int(res.boxes.cls[i])] if int(res.boxes.cls[i]) < len(CLASS_NAMES) else None
        box = [round(float(v), 4) for v in res.boxes.xyxyn[i].tolist()]
        return label, float(res.boxes.conf[i]), box, Image.fromarray(np.ascontiguousarray(res.plot()[..., ::-1]))

    if ENGINE == "clip":
        p = clip_probs(img)
        if int(p.argmax()) == len(CLASS_NAMES):          # "empty background" wins -> not waste
            return None, float(p.max()), None, img
        p = p[:len(CLASS_NAMES)] / p[:len(CLASS_NAMES)].sum()
    elif ENGINE == "cls":
        p = cls_probs(img)
    else:                                               # hybrid
        pc = clip_probs(img)
        if int(pc.argmax()) == len(CLASS_NAMES):
            return None, float(pc.max()), None, img
        pc = pc[:len(CLASS_NAMES)] / pc[:len(CLASS_NAMES)].sum()
        p = (pc + cls_probs(img)) / 2

    i = int(p.argmax())
    label, conf = CLASS_NAMES[i], float(p[i])
    return label, conf, [0.0, 0.0, 1.0, 1.0], annotate(img, label, conf)


# ------------------------------------------------------------------ helpers & routes
def _bin_status(fill):
    return "Full" if fill >= 85 else "High" if fill >= 65 else "Normal"


def _allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _get_user(user_id):
    return next((u for u in state["users"] if u["user_id"] == user_id), None)


@app.get("/")
def index():
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.get("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(str(UPLOAD_DIR), filename)


@app.get("/api/users")
def list_users():
    return jsonify(state["users"])


@app.post("/api/users/login")
def login_user():
    username = ((request.get_json(silent=True) or {}).get("username") or "").strip()
    if not username:
        return jsonify({"error": "Please enter a username to log in."}), 400
    for u in state["users"]:
        if u["username"].lower() == username.lower():
            return jsonify({"user": u})
    new_user = {"user_id": max((u["user_id"] for u in state["users"]), default=0) + 1,
                "username": username, "total_eco_points": 0}
    state["users"].append(new_user)
    return jsonify({"user": new_user}), 201


@app.get("/api/dashboard")
def dashboard():
    raw = request.args.get("user_id")
    selected = None
    if raw and raw != "null":
        try:
            selected = _get_user(int(raw))
        except ValueError:
            selected = None
    if selected is None and state["users"]:
        selected = state["users"][0]
    counts = {cat: 0 for cat in CLASS_NAMES}
    total_points = 0
    for rec in state["records"]:
        if rec["predicted_category"] in counts:
            counts[rec["predicted_category"]] += 1
        total_points += int(rec.get("points_awarded", 0))
    return jsonify({"user": selected, "user_points": selected["total_eco_points"] if selected else 0,
                    "bins": state["bins"], "category_counts": counts,
                    "total_items": len(state["records"]), "total_points_awarded": total_points})


@app.get("/api/history")
def history():
    return jsonify([{**r, "image_url": f"/uploads/{r['image_filename']}"} for r in reversed(state["records"])])


@app.get("/api/leaderboard")
def leaderboard():
    ranked = sorted(state["users"], key=lambda u: (-u["total_eco_points"], u["user_id"]))
    return jsonify([{"rank": i, "user_id": u["user_id"], "username": u["username"],
                     "total_eco_points": u["total_eco_points"]} for i, u in enumerate(ranked, 1)])


@app.post("/api/bins/reset")
def reset_bins():
    state["bins"] = [dict(b) for b in BASELINE_BINS]
    return jsonify({"bins": state["bins"], "message": "Bins reset to baseline."})


@app.post("/api/predict")
def predict():
    raw = request.form.get("user_id")
    if not raw or raw == "null":
        return jsonify({"error": "Please log in or select an active user first."}), 400
    try:
        user_id = int(raw)
    except ValueError:
        return jsonify({"error": "A valid user_id is required."}), 400
    user = _get_user(user_id)
    if not user:
        return jsonify({"error": "Selected user was not found."}), 404
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400
    file = request.files["image"]
    if not file.filename or not _allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use JPG, PNG, or WEBP."}), 400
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

    label, conf, box, annotated = classify(pil_img)
    if label is None or conf < UNCERTAIN_THRESHOLD:
        return jsonify({"uncertain": True,
                        "warning": "Detection confidence is low. Try a clearer, well-lit photo of a single waste item."})

    stem = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
    ann_name = f"ann_{stem}.jpg"
    annotated.save(UPLOAD_DIR / ann_name, format="JPEG", quality=90)

    recommended_bin = CATEGORY_TO_BIN[label]
    points = CATEGORY_POINTS[label]
    user["total_eco_points"] += points
    for b in state["bins"]:
        if b["bin_name"] == recommended_bin:
            b["fill_percentage"] = min(100, b["fill_percentage"] + 5)
            b["status"] = _bin_status(b["fill_percentage"])
            break
    state["records"].append({
        "record_id": len(state["records"]) + 1, "user_id": user["user_id"], "username": user["username"],
        "image_filename": ann_name, "predicted_category": label, "confidence_score": round(conf, 4),
        "recommended_bin": recommended_bin, "points_awarded": points,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")})
    return jsonify({"uncertain": False, "category": label, "confidence": round(conf, 4),
                    "recommended_bin": recommended_bin, "points_awarded": points,
                    "annotated_image_url": f"/uploads/{ann_name}", "total_user_points": user["total_eco_points"],
                    "box": box, "engine": ENGINE})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
