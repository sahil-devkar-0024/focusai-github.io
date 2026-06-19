"""
FocusAI - Session Manager
Handles study sessions, attention logs, analytics persistence.
"""

import uuid
import json
import os
import time
from datetime import datetime
from collections import defaultdict

DATA_FILE = "sessions_data.json"


class SessionManager:

    def __init__(self):
        self.sessions = {}          # active + completed
        self.active_id = None
        self._load_from_disk()

    # ── Session lifecycle ─────────────────────────────────────────────────────

    def start_session(self, material: str = "General Study") -> str:
        sid = str(uuid.uuid4())[:8]
        self.sessions[sid] = {
            "id": sid,
            "material": material,
            "started_at": datetime.now().isoformat(),
            "ended_at": None,
            "status": "active",
            "ticks": [],                # list of {ts, score, focused}
            "distraction_events": [],   # list of timestamps
            "recovery_events": [],
            "blink_count": 0,
            "total_frames": 0,
            "focused_frames": 0,
            "focus_rate": 0.0,
            "avg_score": 0.0,
            "duration_secs": 0,
            "distractions": 0,
        }
        self.active_id = sid
        return sid

    def stop_session(self, session_id: str) -> dict:
        if session_id not in self.sessions:
            return {"error": "session not found"}

        s = self.sessions[session_id]
        s["status"] = "completed"
        s["ended_at"] = datetime.now().isoformat()

        # Compute summary
        ticks = s["ticks"]
        if ticks:
            scores = [t["score"] for t in ticks]
            s["avg_score"]    = round(sum(scores) / len(scores), 1)
            s["focus_rate"]   = round((s["focused_frames"] / max(1, s["total_frames"])) * 100, 1)
            started = datetime.fromisoformat(s["started_at"])
            ended   = datetime.fromisoformat(s["ended_at"])
            s["duration_secs"] = int((ended - started).total_seconds())

        if self.active_id == session_id:
            self.active_id = None

        self._save_to_disk()
        return {
            "session_id": session_id,
            "avg_score":  s["avg_score"],
            "focus_rate": s["focus_rate"],
            "distractions": s["distractions"],
            "duration_secs": s["duration_secs"],
        }

    def record_tick(self, session_id: str, detection: dict):
        """Called on every frame result to update session stats."""
        if session_id not in self.sessions:
            return
        s = self.sessions[session_id]
        if s["status"] != "active":
            return

        ts = time.time()
        score   = detection.get("attention_score", 0)
        focused = detection.get("is_focused", False)

        s["ticks"].append({"ts": ts, "score": score, "focused": focused})
        # Keep last 500 ticks in memory to avoid bloat
        if len(s["ticks"]) > 500:
            s["ticks"] = s["ticks"][-500:]

        s["total_frames"]  = detection.get("total_frames", s["total_frames"] + 1)
        if focused:
            s["focused_frames"] += 1
        s["blink_count"]   = detection.get("blink_count", s["blink_count"])

        # Detect state change for event logging
        was_focused = s.get("_last_focused", True)
        if not focused and was_focused:
            s["distractions"] += 1
            s["distraction_events"].append(ts)
        elif focused and not was_focused:
            s["recovery_events"].append(ts)
        s["_last_focused"] = focused

        # Running averages
        recent = s["ticks"][-30:]
        s["avg_score"]  = round(sum(t["score"] for t in recent) / len(recent), 1)
        s["focus_rate"] = round((s["focused_frames"] / max(1, s["total_frames"])) * 100, 1)

    # ── Query ─────────────────────────────────────────────────────────────────

    def get_session(self, session_id: str) -> dict:
        return self.sessions.get(session_id, {})

    def get_all_sessions(self) -> list:
        result = []
        for s in self.sessions.values():
            result.append({
                "id":           s["id"],
                "material":     s["material"],
                "started_at":   s["started_at"],
                "ended_at":     s["ended_at"],
                "status":       s["status"],
                "avg_score":    s["avg_score"],
                "focus_rate":   s["focus_rate"],
                "distractions": s["distractions"],
                "duration_secs":s["duration_secs"],
            })
        result.sort(key=lambda x: x["started_at"], reverse=True)
        return result

    def get_analytics(self) -> dict:
        completed = [s for s in self.sessions.values() if s["status"] == "completed"]
        if not completed:
            return {
                "total_sessions": 0,
                "total_study_mins": 0,
                "avg_focus_rate": 0,
                "avg_attention": 0,
                "total_distractions": 0,
                "best_session_score": 0,
                "weekly": [],
            }

        total_mins = sum(s["duration_secs"] for s in completed) // 60
        avg_focus  = round(sum(s["focus_rate"] for s in completed) / len(completed), 1)
        avg_att    = round(sum(s["avg_score"]  for s in completed) / len(completed), 1)
        total_dist = sum(s["distractions"] for s in completed)
        best       = max(s["avg_score"] for s in completed)

        # Weekly breakdown (last 7 days)
        from datetime import datetime, timedelta
        today = datetime.now().date()
        weekly = []
        for i in range(6, -1, -1):
            day = today - timedelta(days=i)
            day_sessions = [
                s for s in completed
                if datetime.fromisoformat(s["started_at"]).date() == day
            ]
            avg = round(sum(s["avg_score"] for s in day_sessions) / max(1, len(day_sessions)), 1) if day_sessions else 0
            weekly.append({
                "date": day.strftime("%a"),
                "score": avg,
                "sessions": len(day_sessions)
            })

        return {
            "total_sessions":     len(completed),
            "total_study_mins":   total_mins,
            "avg_focus_rate":     avg_focus,
            "avg_attention":      avg_att,
            "total_distractions": total_dist,
            "best_session_score": best,
            "weekly":             weekly,
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save_to_disk(self):
        try:
            saveable = {}
            for sid, s in self.sessions.items():
                sc = dict(s)
                sc.pop("_last_focused", None)
                # Don't save raw ticks — too large
                sc["ticks"] = sc["ticks"][-50:]
                saveable[sid] = sc
            with open(DATA_FILE, "w") as f:
                json.dump(saveable, f, indent=2)
        except Exception as e:
            print(f"[Session] Save error: {e}")

    def _load_from_disk(self):
        if not os.path.exists(DATA_FILE):
            return
        try:
            with open(DATA_FILE) as f:
                self.sessions = json.load(f)
            # Mark any still-active sessions as abandoned
            for s in self.sessions.values():
                if s.get("status") == "active":
                    s["status"] = "abandoned"
            print(f"[Session] Loaded {len(self.sessions)} sessions from disk.")
        except Exception as e:
            print(f"[Session] Load error: {e}")
