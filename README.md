# EcoTrack Web App

AI-based smart waste segregation and eco-tracking: Flask + YOLOv8 + MySQL + vanilla JS.

```
ecotrack_web/
├── backend/   app.py, requirements.txt
├── database/  schema.sql
├── frontend/  index.html, css/styles.css, js/app.js   (uploads/ and annotated/ are created automatically)
├── model/     best.pt   <- you place this
└── README.md
```

## Setup

1. **Weights.** Copy `best.pt` into `model/`. Class IDs must be 0 Plastic, 1 Paper, 2 Metal, 3 Organic,
   4 E-waste, 5 Glass, 6 Trash. Without it the UI still runs and `/api/predict` returns HTTP 503.
2. **Install** (Python 3.10+):
   ```bash
   cd ecotrack_web
   python -m venv venv
   source venv/bin/activate            # Windows: venv\Scripts\activate
   pip install -r backend/requirements.txt
   ```
3. **Database:** `mysql -u root -p < database/schema.sql` (re-running resets all data to the seed state).
4. **Environment variables** (defaults in brackets):

   | Variable | Default | Meaning |
   |---|---|---|
   | `DB_HOST` | `localhost` | MySQL host |
   | `DB_USER` | `root` | MySQL user |
   | `DB_PASSWORD` | empty | MySQL password |
   | `DB_NAME` | `ecotrack_db` | Database name |
   | `MODEL_PATH` | `model/best.pt` | Weights file |

   ```bash
   export DB_PASSWORD=yourpassword      # Windows PowerShell: $env:DB_PASSWORD="yourpassword"
   ```
5. **Run:** `python backend/app.py`, then open http://localhost:5000
   (the webcam needs `localhost` or HTTPS).

## Test checklist

| Test | Steps | Expected |
|---|---|---|
| Normal detection | Upload a clear Organic, E-waste, Paper, Metal or Plastic photo | Annotated image, category badge, confidence %, coloured bin card, "+X Eco-Points earned"; header counter rises |
| Points rules | One item per class | Plastic/Paper/Organic +10, Metal/Glass +15, E-waste +25, Trash +5 |
| Blurry / uncertain | Upload a blurred or non-waste photo | Amber "Uncertain prediction — please upload a clearer photo or verify manually." No record, no points |
| Invalid file | Upload a `.pdf`/`.txt` (or `curl -F image=@x.txt -F user_id=1 localhost:5000/api/predict`) | Clear error, HTTP 400 |
| Oversized file | Upload an image over 8 MB | Client message; the API returns HTTP 413 |
| Drag and drop | Drop an image on the zone, then outside it | Zone accepts it; dropping elsewhere does not open a new tab |
| Webcam | Use camera, capture, classify | Photo previews and classifies |
| Bin fill | Classify several items of one class, open Smart bins | That bin rises 2–5% per item, "Nearly Full" at 80%+, "Full" at 100%, never above 100% |
| Bin reset | Reset simulation | Bins return to 30 / 20 / 45 / 10 / 25, status Normal |
| History | Search and filter by category | Table filters live with thumbnails |
| Statistics, Leaderboard | Open each tab, switch user | Counts match History; ranks sorted by points, your row highlighted |

## Live demo guidance

- **Demo these classes:** Organic, E-waste, Paper, Metal, Plastic (test top-1 of 100%, 100%, 97.8%, 97.6%, 93.3%).
  Use clear, single-item photos from the test split or your own.
- **Avoid Glass and Trash live.** Both scored 0% top-1 in Phase 2 (Glass confused with Plastic/Metal, Trash with
  Paper). The bin mapping and points work for them, but predictions will usually be wrong until Phase 3 retraining.
- Smart bins are **simulated virtual bins**, not physical sensors. Say so on stage.
- Rehearse once with the real `best.pt` and MySQL running before presenting.

## Troubleshooting

- **"Database unavailable":** start MySQL, run `schema.sql`, check `DB_*` variables.
- **Predict returns 503:** `model/best.pt` is missing or failed to load; read the server console.
- **Images not showing:** use `http://localhost:5000`, not the HTML file opened directly.
