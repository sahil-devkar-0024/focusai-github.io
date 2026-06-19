# FocusAI — AI Attention Tracker
### Full-stack Python + Flask web application with real AI face/gaze detection

---

## 📁 Project Structure

```
focusai/
├── app.py               ← Flask server + Socket.IO routes
├── detector.py          ← AI detection engine (MediaPipe + OpenCV)
├── session_manager.py   ← Session lifecycle + analytics
├── requirements.txt     ← Python dependencies
├── sessions_data.json   ← Auto-created when sessions are saved
├── templates/
│   └── index.html       ← Main HTML UI
└── static/
    ├── css/style.css    ← Full stylesheet
    ├── js/app.js        ← Frontend logic + WebSocket client
    └── uploads/         ← Uploaded study materials (auto-created)
```

---

## ⚙️ Setup in VS Code

### Step 1 — Prerequisites
- Python 3.11 or 3.12 recommended (MediaPipe may have issues on 3.13; use 3.11 if possible)
- A working webcam
- Google Chrome or Microsoft Edge (for best camera API support)

### Step 2 — Open project in VS Code
```
File → Open Folder → select the focusai/ folder
```

### Step 3 — Create a virtual environment
Open the **Terminal** in VS Code (`Ctrl + `` ` ``):
```bash
python -m venv venv
```

Activate it:
- **Windows:**    `venv\Scripts\activate`
- **Mac/Linux:**  `source venv/bin/activate`

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** MediaPipe installation can take 2–5 minutes.
> If `mediapipe` fails on Python 3.13, use Python 3.11:
> `py -3.11 -m venv venv`

### Step 5 — Run the server
```bash
python app.py
```

You should see:
```
============================================================
  FocusAI — Attention Tracker
  Running at: http://127.0.0.1:5000
============================================================
```

### Step 6 — Open in browser
Navigate to: **http://127.0.0.1:5000**

---

## 🚀 How to Use

### Dashboard
1. Click **Start Tracking** — your browser will ask for camera permission
2. Allow the camera — the AI begins detecting your face, eyes, and gaze
3. The **Attention Score** (0–100) updates in real time based on:
   - Eye openness (EAR — Eye Aspect Ratio)
   - Gaze direction (iris tracking)
   - Head pose (yaw, pitch, roll via solvePnP)
4. If you look away or close your eyes, a **red alert banner** appears
5. The activity log tracks every distraction and recovery event

### Study Material
1. Go to the **Study Material** tab
2. **Upload files** (PDF, MP4, DOCX, PPTX, images) — stored on server
3. **Paste a URL** (Coursera, Khan Academy, any learning site)
4. **Embed YouTube** — just paste the YouTube link
5. Click **▶ Study** on any item — it opens in the built-in viewer
6. A **PIP camera overlay** appears while you study, showing your live attention

### Analytics
- View per-session history, average focus rate, total study time
- Weekly bar chart shows your focus trend across the week
- Sessions are persisted to `sessions_data.json`

---

## 🧠 AI Detection Details

| Feature | Method |
|---|---|
| Face detection | MediaPipe Face Mesh (468 landmarks) |
| Eye openness | EAR (Eye Aspect Ratio) from 6 key landmarks |
| Gaze direction | Iris center offset relative to eye corners |
| Head pose | cv2.solvePnP with 3D facial model |
| Blink detection | EAR threshold crossing (< 0.21) |
| Blink rate | Time between consecutive blinks → blinks/min |

### Attention Score Formula
```
score = (eye_score × 0.30) + (gaze_score × 0.35) + (pose_score × 0.35)
```
- **Eye score**: 0 if eyes closed, scales with EAR value
- **Gaze score**: penalises iris offset from eye centre
- **Pose score**: penalises yaw/pitch beyond ±10 degrees

---

## 🛠 VS Code Recommended Extensions
- **Python** (Microsoft)
- **Pylance**
- **Thunder Client** (to test REST APIs)
- **Live Preview** (optional, but use browser at port 5000)

---

## 🐛 Troubleshooting

| Problem | Solution |
|---|---|
| `mediapipe` install fails | Use Python 3.11: `py -3.11 -m venv venv` |
| Camera not found | Check Windows Device Manager / Privacy settings |
| Port 5000 in use | Change port in `app.py` → `port=5001` |
| Black camera feed | Try a different browser (Chrome works best) |
| Socket connection error | Make sure `python app.py` is running |
| ModuleNotFoundError | Make sure venv is activated before running |

---

## 📌 Notes
- All video processing happens **locally on your machine** — no data is sent to any server
- Uploaded study materials are stored in `static/uploads/`
- Session data is saved to `sessions_data.json` automatically
- To reset all data, delete `sessions_data.json` and the contents of `static/uploads/`
