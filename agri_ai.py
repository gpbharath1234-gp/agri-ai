"""Agri AI Flask backend (HTML/CSS/JS frontend, Supabase/SQLite DB, Storage, Open-Meteo Rain/Solar/Wind, Custom CNN)."""

from __future__ import annotations

import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date

import numpy as np
from flask import Flask, Response, jsonify, redirect, request, session
try:
    from flask_cors import CORS
except ImportError:  # pragma: no cover
    CORS = None

import core

BASE = core.BASE
PRODUCTION = os.environ.get("PRODUCTION") == "1" or os.environ.get("VERCEL") == "1"
EMAIL_RE = core.EMAIL_RE
WINDOW_SECONDS, MAX_FAILS = 900, 8
CROP_NAMES = core.CROP_NAMES

SECRET = os.environ.get("SECRET_KEY")
if PRODUCTION and not SECRET:
    raise RuntimeError("Set the SECRET_KEY environment variable in production.")

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config.update(
    SECRET_KEY=SECRET or secrets.token_hex(32),
    SESSION_COOKIE_NAME="agri_ai_session",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=PRODUCTION,
    PERMANENT_SESSION_LIFETIME=60 * 60 * 8,
    MAX_CONTENT_LENGTH=5 * 1024 * 1024,
)

if CORS is not None:
    CORS(app, supports_credentials=True)
core.init_db()

FAILS: dict[str, list[float]] = defaultdict(list)


def client_ip() -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    return forwarded.split(",")[0].strip() or (request.remote_addr or "local")


def locked(ip: str) -> bool:
    now = time.time()
    FAILS[ip] = [t for t in FAILS[ip] if now - t < WINDOW_SECONDS]
    return len(FAILS[ip]) >= MAX_FAILS


def current_user():
    uid = session.get("uid")
    return core.get_user_by_id(uid) if uid else None


def can_update_market(user) -> bool:
    admin_email = os.environ.get("ADMIN_EMAIL", "").strip().lower()
    return bool(user and admin_email and user["email"].lower() == admin_email)


def start_session(uid: int) -> None:
    session.clear()
    session.permanent = True
    session["uid"] = uid


def read_html(name: str) -> str:
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return f.read()


@app.after_request
def security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "same-origin"
    resp.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=(self)"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' blob: data: https:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    )
    return resp


@app.route("/api/health")
def health():
    model_ready = os.path.isfile(os.path.join(BASE, "cropguard_full.keras"))
    return jsonify(
        ok=True,
        database="supabase_postgres" if core.is_postgres() else "sqlite_fallback",
        model_ready=model_ready,
        storage_configured=bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY")),
    )


@app.route("/")
def home():
    if not current_user():
        return redirect("/login")
    return Response(read_html("index.html"), mimetype="text/html")


@app.route("/login")
def login_page():
    if current_user():
        return redirect("/")
    return Response(read_html("login.html"), mimetype="text/html")


@app.route("/api/register", methods=["POST"])
def register():
    if not request.is_json:
        return jsonify(error="Bad request."), 415
    body = request.get_json(silent=True) or {}
    name = (body.get("name") or "").strip()[:80]
    email = (body.get("email") or "").strip().lower()[:120]
    pw = body.get("password") or ""
    if len(name) < 2:
        return jsonify(error="Please enter your name."), 400
    if not EMAIL_RE.match(email):
        return jsonify(error="Please enter a valid email address."), 400
    if len(pw) < 8 or len(pw) > 128:
        return jsonify(error="Password must be 8 to 128 characters."), 400
    if not (any(c.isalpha() for c in pw) and any(c.isdigit() for c in pw)):
        return jsonify(error="Use at least one letter and one number in your password."), 400

    try:
        user = core.create_user(email, name, pw)
    except core.DuplicateEmailError:
        return jsonify(error="An account with this email already exists. Try signing in."), 409

    start_session(user["id"])
    return jsonify(ok=True, name=name)


@app.route("/api/login", methods=["POST"])
def login():
    if not request.is_json:
        return jsonify(error="Bad request."), 415
    ip = client_ip()
    if locked(ip):
        return jsonify(error="Too many attempts. Please wait 15 minutes and try again."), 429

    body = request.get_json(silent=True) or {}
    email = (body.get("email") or "").strip().lower()[:120]
    pw = body.get("password") or ""

    user = core.authenticate_user(email, pw)
    if not user:
        FAILS[ip].append(time.time())
        return jsonify(error="Email or password is incorrect."), 401

    FAILS.pop(ip, None)
    start_session(user["id"])
    return jsonify(ok=True, name=user["name"])


@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify(ok=True)


@app.route("/api/me")
def me():
    user = current_user()
    return jsonify(user=None if not user else {"name": user["name"], "email": user["email"]})


@app.route("/api/profile", methods=["POST"])
def update_profile():
    user = current_user()
    if not user:
        return jsonify(error="Please sign in."), 401
    if not request.is_json:
        return jsonify(error="Bad request."), 415
    name = ((request.get_json(silent=True) or {}).get("name") or "").strip()[:80]
    if len(name) < 2:
        return jsonify(error="Enter a name with at least 2 characters."), 400
    core.update_user_name(user["id"], name)
    return jsonify(ok=True, name=name)


@app.route("/api/password", methods=["POST"])
def update_password():
    user = current_user()
    if not user:
        return jsonify(error="Please sign in."), 401
    if not request.is_json:
        return jsonify(error="Bad request."), 415
    body = request.get_json(silent=True) or {}
    cur_pw = body.get("current_password") or ""
    new_pw = body.get("new_password") or ""
    if len(new_pw) < 8 or len(new_pw) > 128 or not (any(c.isalpha() for c in new_pw) and any(c.isdigit() for c in new_pw)):
        return jsonify(error="Use at least 8 characters, including a letter and a number."), 400
    if not core.update_user_password(user["id"], cur_pw, new_pw):
        return jsonify(error="Current password is incorrect."), 400
    return jsonify(ok=True)


@app.route("/api/knowledge")
def knowledge_list():
    if not current_user():
        return jsonify(error="Please sign in."), 401
    crop = (request.args.get("crop") or "").strip().lower() or None
    if crop and crop not in CROP_NAMES:
        return jsonify(error="Unknown crop filter."), 400
    return jsonify(items=core.list_disease_knowledge(crop))


@app.route("/api/knowledge/<label>")
def knowledge_item(label: str):
    if not current_user():
        return jsonify(error="Please sign in."), 401
    item = core.get_disease_knowledge(label)
    if not item:
        return jsonify(error="Disease knowledge entry not found."), 404
    return jsonify(item=item)


@app.route("/api/scans")
def scans_list():
    user = current_user()
    if not user:
        return jsonify(error="Please sign in."), 401
    return jsonify(scans=core.list_user_scans(user["id"], limit=15))


WEATHER_SOURCES = ["Rain", "Solar", "Wind"]


def build_rain_solar_wind_summary(
    rain_mm: float,
    solar_wm2: float,
    sun_hours: float,
    wind_kmh: float,
) -> list[dict]:
    """Build actionable farmer advisories strictly from Rain, Solar, and Wind metrics."""
    if rain_mm >= 10.0:
        rain_status = "High rain"
        rain_en = f"{rain_mm:.1f} mm rain — skip irrigation, open drainage bunds, and pause foliar sprays."
        rain_kn = f"{rain_mm:.1f} ಮಿಮೀ ಮಳೆ — ನೀರಾವರಿ ನಿಲ್ಲಿಸಿ, ಬಸಿಗಾಲುವೆ ತೆರೆಯಿರಿ ಮತ್ತು ಸಿಂಪಡಣೆ ಬೇಡ."
    elif rain_mm >= 1.0:
        rain_status = "Light rain"
        rain_en = f"{rain_mm:.1f} mm rain — delay spraying until leaves dry to prevent wash-off."
        rain_kn = f"{rain_mm:.1f} ಮಿಮೀ ಸಣ್ಣ ಮಳೆ — ಎಲೆ ಒಣಗಿದ ಮೇಲಷ್ಟೇ ಸಿಂಪಡಣೆ ಮಾಡಿ."
    else:
        rain_status = "Dry"
        rain_en = f"{rain_mm:.1f} mm rain — low wash-off risk; irrigate at root zone if soil is dry."
        rain_kn = f"{rain_mm:.1f} ಮಿಮೀ (ಶುಷ್ಕ) — ಔಷಧ ತೊಳೆದು ಹೋಗುವ ಅಪಾಯ ಕಡಿಮೆ; ಬುಡಕ್ಕೆ ನೀರು ಕೊಡಿ."

    if solar_wm2 >= 750 or sun_hours >= 8.5:
        solar_status = "High solar"
        solar_en = f"{round(solar_wm2)} W/m² ({sun_hours:.1f} sun hrs) — peak solar pump output & rapid grain drying."
        solar_kn = f"{round(solar_wm2)} W/m² ({sun_hours:.1f} ಗಂಟೆ ಬಿಸಿಲು) — ಸೋಲಾರ್ ಪಂಪ್ ಮತ್ತು ಧಾನ್ಯ ಒಣಗಿಸಲು ಉತ್ತಮ."
    elif solar_wm2 < 300 or sun_hours < 3.5:
        solar_status = "Low solar"
        solar_en = f"{round(solar_wm2)} W/m² ({sun_hours:.1f} sun hrs) — slow leaf drying; fungal spores stay active longer."
        solar_kn = f"{round(solar_wm2)} W/m² ({sun_hours:.1f} ಗಂಟೆ ಬಿಸಿಲು) — ಎಲೆ ತಡವಾಗಿ ಒಣಗುತ್ತದೆ; ಶಿಲೀಂಧ್ರ ಎಚ್ಚರಿಕೆ ವಹಿಸಿ."
    else:
        solar_status = "Moderate solar"
        solar_en = f"{round(solar_wm2)} W/m² ({sun_hours:.1f} sun hrs) — steady solar energy for pumps and scouting."
        solar_kn = f"{round(solar_wm2)} W/m² ({sun_hours:.1f} ಗಂಟೆ ಬಿಸಿಲು) — ಸೋಲಾರ್ ಪಂಪ್ ಮತ್ತು ಪರಿಶೀಲನೆಗೆ ಸಮತೋಲಿತ."

    if wind_kmh >= 22.0:
        wind_status = "Strong wind"
        wind_en = f"{wind_kmh:.1f} km/h gusts — DO NOT spray (heavy drift); stake tall stalks."
        wind_kn = f"{wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ ಗಾಳಿ — ಸಿಂಪಡಣೆ ಬೇಡ (ಔಷಧ ಹಾರುತ್ತದೆ); ಬೆಳೆಗೆ ಆಧಾರ ಕೊಡಿ."
    elif wind_kmh > 15.0:
        wind_status = "Breezy"
        wind_en = f"{wind_kmh:.1f} km/h breeze — moderate drift risk; spray only early morning near calm canopy."
        wind_kn = f"{wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ ಗಾಳಿ — ಮುಂಜಾನೆ ಕಡಿಮೆ ಗಾಳಿಯಲ್ಲಿ ಮಾತ್ರ ಸಿಂಪಡಣೆ ಮಾಡಿ."
    else:
        wind_status = "Calm wind"
        wind_en = f"{wind_kmh:.1f} km/h wind — calm air suitable for targeted spraying when dry."
        wind_kn = f"{wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ ಗಾಳಿ — ಶುಷ್ಕವಾಗಿದ್ದರೆ ಸುರಕ್ಷಿತ ಸಿಂಪಡಣೆಗೆ ಸೂಕ್ತ ಗಾಳಿ."

    return [
        {
            "source": "Rain",
            "metric": f"{rain_mm:.1f} mm",
            "status": rain_status,
            "safe": rain_mm < 1.0,
            "detail_en": rain_en,
            "detail_kn": rain_kn,
        },
        {
            "source": "Solar",
            "metric": f"{round(solar_wm2)} W/m² · {sun_hours:.1f} sun hrs",
            "status": solar_status,
            "safe": solar_wm2 >= 300,
            "detail_en": solar_en,
            "detail_kn": solar_kn,
        },
        {
            "source": "Wind",
            "metric": f"{wind_kmh:.1f} km/h",
            "status": wind_status,
            "safe": wind_kmh <= 15.0,
            "detail_en": wind_en,
            "detail_kn": wind_kn,
        },
    ]


def compute_weather_risks(
    rain_mm: float,
    solar_wm2: float,
    wind_kmh: float,
    crop: str = "all",
    sun_hours: float = 6.0,
) -> list[dict[str, str]]:
    """Deterministic agronomic rule engine evaluating crop risks from Rain, Solar, and Wind (no AI)."""
    risks: list[dict[str, str]] = []
    is_rainy = rain_mm >= 1.5
    low_solar = solar_wm2 < 340 or sun_hours < 4.0
    high_solar = rain_mm < 0.5 and (solar_wm2 >= 750 or sun_hours >= 8.5)
    high_wind = wind_kmh >= 22.0

    def add(c_key: str, level: str, dis_en: str, dis_kn: str, reason_en: str, reason_kn: str, act_en: str, act_kn: str):
        if crop != "all" and crop != c_key:
            return
        risks.append({
            "crop": c_key,
            "level": level,
            "disease_en": dis_en,
            "disease_kn": dis_kn,
            "reason_en": reason_en,
            "reason_kn": reason_kn,
            "action_en": act_en,
            "action_kn": act_kn,
        })

    # Tomato rules (Rain + Solar + Wind)
    if rain_mm >= 3.0 and low_solar:
        add("tomato", "high", "Tomato Late Blight / Bacterial Spot", "ಟೊಮೇಟೊ ತಡ ಅಂಗಮಾರಿ / ಬ್ಯಾಕ್ಟೀರಿಯಾ ಚುಕ್ಕೆ",
            f"Rain splash ({rain_mm:.1f} mm) + low solar drying ({round(solar_wm2)} W/m², {sun_hours:.1f} hrs) drive rapid blight.",
            f"ಮಳೆ ({rain_mm:.1f} ಮಿಮೀ) ಮತ್ತು ಕಡಿಮೆ ಬಿಸಿಲು ({round(solar_wm2)} W/m²) ಎಲೆ ಒಣಗುವುದನ್ನು ತಡೆಯುತ್ತದೆ.",
            "Stake plants upright, mulch soil against splash, and avoid spraying during rain or gusts.",
            "ಗಿಡಗಳಿಗೆ ಆಧಾರ ನೀಡಿ, ಮಣ್ಣಿಗೆ ಹೊದಿಕೆ ಹಾಕಿ, ಮಳೆ-ಗಾಳಿಯಲ್ಲಿ ಸಿಂಪಡಣೆ ಬೇಡ.")
    elif high_solar:
        add("tomato", "high", "Tomato Spider Mites & Sunscald Stress", "ಟೊಮೇಟೊ ಜೇಡ ನುಸಿ ಮತ್ತು ಬಿಸಿಲಿನ ಒತ್ತಡ",
            f"High solar radiation ({round(solar_wm2)} W/m², {sun_hours:.1f} sun hrs) with zero rain multiplies leaf mites.",
            f"ತೀವ್ರ ಬಿಸಿಲು ({round(solar_wm2)} W/m², {sun_hours:.1f} ಗಂಟೆ) ಮತ್ತು ಮಳೆಯಿಲ್ಲದಿರುವುದು ನುಸಿ ಹೆಚ್ಚಿಸುತ್ತದೆ.",
            "Run solar drip irrigation at root zone in early morning/evening and inspect leaf undersides.",
            "ಮುಂಜಾನೆ ಅಥವಾ ಸಂಜೆ ಬುಡಕ್ಕೆ ಹನಿ ನೀರಾವರಿ ನೀಡಿ ಮತ್ತು ಎಲೆ ಕೆಳಭಾಗ ಪರಿಶೀಲಿಸಿ.")
    elif high_wind:
        add("tomato", "moderate", "Tomato Stake Stress & Wind-Blown Leaf Spot", "ಟೊಮೇಟೊ ಗಾಳಿ ಒತ್ತಡ ಮತ್ತು ಚುಕ್ಕೆ",
            f"Strong wind ({wind_kmh:.1f} km/h) rubs foliage and carries fungal spores; spray drift risk is high.",
            f"ಬಲವಾದ ಗಾಳಿ ({wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ) ಎಲೆಗಳಿಗೆ ಹಾನಿ ಮತ್ತು ರೋಗಾಣು ಹರಡುವಿಕೆ ತರುತ್ತದೆ.",
            "Tighten trellis ties, wait for <15 km/h wind before foliar spray, and prune damaged lower leaves.",
            "ಬೆಂಬಲ ದಾರ ಗಟ್ಟಿಗೊಳಿಸಿ, 15 ಕಿಮೀ/ಗಂಟೆ ಗಾಳಿ ಕಡಿಮೆಯಾದ ಮೇಲೆ ಸಿಂಪಡಿಸಿ.")
    else:
        add("tomato", "low", "Tomato Rain/Solar/Wind Risk Low", "ಟೊಮೇಟೊ ಹವಾಮಾನ ಅಪಾಯ ಕಡಿಮೆ",
            f"Balanced rain ({rain_mm:.1f} mm), solar ({round(solar_wm2)} W/m²), and wind ({wind_kmh:.1f} km/h).",
            f"ಸಮತೋಲಿತ ಮಳೆ ({rain_mm:.1f} ಮಿಮೀ), ಬಿಸಿಲು ({round(solar_wm2)} W/m²) ಮತ್ತು ಗಾಳಿ ({wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ).",
            "Good window for morning scouting and scheduled drip watering.",
            "ಮುಂಜಾನೆ ಎಲೆ ಪರಿಶೀಲನೆ ಮತ್ತು ನಿಯಮಿತ ನೀರಾವರಿ ಮುಂದುವರಿಸಿ.")

    # Arecanut rules
    if rain_mm >= 5.0 and low_solar:
        add("arecanut", "high", "Arecanut Koleroga (Mahali Nut Rot)", "ಅಡಿಕೆ ಕೊಳೆರೋಗ (ಮಹಾಲಿ)",
            f"Heavy rain ({rain_mm:.1f} mm) with weak sun ({round(solar_wm2)} W/m²) keeps palm crowns wet.",
            f"ಹೆಚ್ಚು ಮಳೆ ({rain_mm:.1f} ಮಿಮೀ) ಮತ್ತು ಕಡಿಮೆ ಬಿಸಿಲು ಅಡಿಕೆ ಗೊನೆಯನ್ನು ತೇವವಾಗಿರಿಸುತ್ತದೆ.",
            "Open drainage channels, remove fallen nuts, and wait for dry calm gaps (<15 km/h wind) to spray.",
            "ಬಸಿಗಾಲುವೆ ಸ್ವಚ್ಛಗೊಳಿಸಿ, ಬಿದ್ದ ಕಾಯಿ ತೆಗೆದುಹಾಕಿ ಮತ್ತು ಮಳೆ-ಗಾಳಿ ಬಿಟ್ಟಾಗ ಗೊನೆ ರಕ್ಷಿಸಿ.")
    elif high_wind:
        add("arecanut", "moderate", "Arecanut Crown Wind-Drop & Spore Drift", "ಅಡಿಕೆ ಗಾಳಿಯಿಂದ ಕಾಯಿ ಉದುರುವಿಕೆ",
            f"Strong wind ({wind_kmh:.1f} km/h) causes mechanical nut drop and carries crown spores.",
            f"ಬಲವಾದ ಗಾಳಿ ({wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ) ಎಳೆಯ ಕಾಯಿ ಉದುರಿಸಿ ರೋಗ ಹರಡಬಹುದು.",
            "Do not spray palms during strong wind; clear fallen fronds after gusts ease.",
            "ಹೆಚ್ಚಿನ ಗಾಳಿಯಲ್ಲಿ ಮರಗಳಿಗೆ ಸಿಂಪಡಣೆ ಮಾಡಬೇಡಿ; ಗಾಳಿ ನಿಂತ ಬಳಿಕ ಬಿದ್ದ ಗರಿ ಸ್ವಚ್ಛಗೊಳಿಸಿ.")
    else:
        add("arecanut", "low", "Arecanut Koleroga Risk Low", "ಅಡಿಕೆ ಕೊಳೆರೋಗ ಅಪಾಯ ಕಡಿಮೆ",
            f"Low rain ({rain_mm:.1f} mm) and adequate sun ({sun_hours:.1f} hrs) limit palm bunch wetness.",
            f"ಕಡಿಮೆ ಮಳೆ ({rain_mm:.1f} ಮಿಮೀ) ಮತ್ತು ಬಿಸಿಲು ({sun_hours:.1f} ಗಂಟೆ) ಗೊನೆ ಒಣಗಿರಲು ನೆರವಾಗುತ್ತದೆ.",
            "Continue basin mulching and solar-timed drip irrigation.",
            "ಬುಡದ ಹೊದಿಕೆ ಮತ್ತು ನಿಯಮಿತ ನೀರಾವರಿ ಮುಂದುವರಿಸಿ.")

    # Rice rules
    if (rain_mm >= 5.0 and wind_kmh >= 12.0) or (rain_mm >= 4.0 and low_solar):
        add("rice", "high", "Rice Leaf Blast & Wind-Spread Spores", "ಭತ್ತದ ಬೆಂಕಿ ರೋಗ (ಬ್ಲಾಸ್ಟ್)",
            f"Wet leaves from {rain_mm:.1f} mm rain + {wind_kmh:.1f} km/h wind carry blast spores rapidly.",
            f"ಮಳೆ ({rain_mm:.1f} ಮಿಮೀ) ಮತ್ತು {wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ ಗಾಳಿ ಬೆಂಕಿ ರೋಗಾಣು ಹರಡುತ್ತವೆ.",
            "Hold excess Urea top-dressing until solar hours rise; drain stagnant bund water.",
            "ಬಿಸಿಲು ಹೆಚ್ಚಾಗುವವರೆಗೆ ಹೆಚ್ಚುವರಿ ಯೂರಿಯಾ ಬೇಡ; ನಿಂತ ನೀರನ್ನು ಬಸಿದುಹಾಕಿ.")
    elif is_rainy or high_wind:
        add("rice", "moderate", "Rice Bacterial Blight & Lodging Watch", "ಭತ್ತದ ಬ್ಯಾಕ್ಟೀರಿಯಾ ಅಂಗಮಾರಿ ಮತ್ತು ಬಾಗುವಿಕೆ",
            f"Wind ({wind_kmh:.1f} km/h) or rain ({rain_mm:.1f} mm) bruises blades and favors bacterial streaks.",
            f"ಗಾಳಿ ({wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ) ಅಥವಾ ಮಳೆ ಎಲೆ ತುದಿಯಲ್ಲಿ ರೋಗ ಹರಡಬಹುದು.",
            "Avoid spraying in wind >15 km/h; keep water shallow and potash balanced.",
            "15 ಕಿಮೀ/ಗಂಟೆಗಿಂತ ಹೆಚ್ಚು ಗಾಳಿಯಲ್ಲಿ ಸಿಂಪಡಣೆ ಬೇಡ; ಪೊಟ್ಯಾಷ್ ಸಮತೋಲನ ಕಾಪಾಡಿ.")
    else:
        add("rice", "low", "Rice Rain/Solar/Wind Risk Low", "ಭತ್ತದ ಹವಾಮಾನ ಅಪಾಯ ಕಡಿಮೆ",
            f"Steady solar ({round(solar_wm2)} W/m²) and wind ({wind_kmh:.1f} km/h) suit healthy tillering.",
            f"ಸಮತೋಲಿತ ಬಿಸಿಲು ({round(solar_wm2)} W/m²) ಮತ್ತು ಗಾಳಿ ({wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ) ಉತ್ತಮವಾಗಿದೆ.",
            "Maintain shallow irrigation and regular bund inspection.",
            "ಆಳವಿಲ್ಲದ ನೀರಿನ ನಿರ್ವಹಣೆ ಮತ್ತು ಬದು ಪರಿಶೀಲನೆ ಮುಂದುವರಿಸಿ.")

    # Maize rules
    if high_wind:
        add("maize", "high", "Maize Leaf Blight & Wind Lodging Risk", "ಮೆಕ್ಕೆಜೋಳ ಎಲೆ ಕೊಳೆ ಮತ್ತು ಗಾಳಿಗೆ ಬೀಳುವಿಕೆ",
            f"Strong wind ({wind_kmh:.1f} km/h) spreads foliar spores and stresses tall stalks.",
            f"ಬಲವಾದ ಗಾಳಿ ({wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ) ದಂಟು ಬಾಗಿಸುತ್ತದೆ ಮತ್ತು ರೋಗಾಣು ಹರಡುತ್ತದೆ.",
            "Earth up stem bases, pause spraying until calm air, and inspect whorls.",
            "ಬುಡಕ್ಕೆ ಮಣ್ಣು ಏರಿಸಿ, ಗಾಳಿ ತಗ್ಗುವವರೆಗೆ ಸಿಂಪಡಣೆ ನಿಲ್ಲಿಸಿ.")
    elif high_solar:
        add("maize", "moderate", "Maize Solar Heat & Fall Armyworm Watch", "ಮೆಕ್ಕೆಜೋಳ ಸೈನಿಕ ಹುಳು ಮತ್ತು ನೀರಿನ ಒತ್ತಡ",
            f"Strong solar radiation ({round(solar_wm2)} W/m², {sun_hours:.1f} hrs) with zero rain dries soil fast.",
            f"ತೀವ್ರ ಬಿಸಿಲು ({round(solar_wm2)} W/m²) ಮತ್ತು ಶುಷ್ಕತೆ ಹುಳು-ನೀರಿನ ಒತ್ತಡ ಹೆಚ್ಚಿಸುತ್ತದೆ.",
            "Schedule solar pump irrigation before tasseling and check leaf whorls early morning.",
            "ಗೊನೆ ಬಿಡುವ ಮುನ್ನ ಸೋಲಾರ್ ಪಂಪ್ ನೀರಾವರಿ ನೀಡಿ ಮತ್ತು ಸುಳಿ ಪರಿಶೀಲಿಸಿ.")
    elif rain_mm >= 4.0 and low_solar:
        add("maize", "moderate", "Maize Wet-Canopy Northern Leaf Blight", "ಮೆಕ್ಕೆಜೋಳ ತೇವಾಂಶ ಎಲೆ ಅಂಗಮಾರಿ",
            f"Rain ({rain_mm:.1f} mm) and cloud cover ({round(solar_wm2)} W/m²) slow leaf drying.",
            f"ಮಳೆ ({rain_mm:.1f} ಮಿಮೀ) ಮತ್ತು ಕಡಿಮೆ ಬಿಸಿಲು ಎಲೆ ಅಂಗಮಾರಿ ಹೆಚ್ಚಿಸಬಹುದು.",
            "Ensure ridge drainage so water does not stagnate around roots.",
            "ಸಾಲುಗಳಲ್ಲಿ ನೀರು ನಿಲ್ಲದಂತೆ ಬಸಿಗಾಲುವೆ ಸರಿಪಡಿಸಿ.")
    else:
        add("maize", "low", "Maize Weather Suitable", "ಮೆಕ್ಕೆಜೋಳಕ್ಕೆ ಸೂಕ್ತ ಹವಾಮಾನ",
            f"Rain {rain_mm:.1f} mm, solar {round(solar_wm2)} W/m², wind {wind_kmh:.1f} km/h suit cob fill.",
            f"ಮಳೆ {rain_mm:.1f} ಮಿಮೀ, ಬಿಸಿಲು {round(solar_wm2)} W/m², ಗಾಳಿ {wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ ಉತ್ತಮವಾಗಿದೆ.",
            "Keep rows weed-free and follow scheduled nutrient splits.",
            "ಕಳೆ ತೆಗೆಯಿರಿ ಮತ್ತು ನಿಗದಿತ ಗೊಬ್ಬರ ನೀಡಿ.")

    # Ragi rules
    if high_wind or (rain_mm >= 6.0 and low_solar):
        add("ragi", "moderate", "Ragi Blast & Earhead Lodging Watch", "ರಾಗಿ ಬೆಂಕಿ ರೋಗ ಮತ್ತು ತೆನೆ ಬಾಗುವಿಕೆ",
            f"Wind ({wind_kmh:.1f} km/h) or heavy rain ({rain_mm:.1f} mm) can lodge mature earheads.",
            f"ಗಾಳಿ ({wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ) ಅಥವಾ ಮಳೆ ({rain_mm:.1f} ಮಿಮೀ) ತೆನೆ ಬಾಗುವಿಕೆ ತರುತ್ತದೆ.",
            "Drain red/black soil furrows and harvest mature brown heads once sunny drying returns.",
            "ಹೆಚ್ಚುವರಿ ನೀರು ಬಸಿದುಹಾಕಿ ಮತ್ತು ಬಿಸಿಲು ಬಂದ ತಕ್ಷಣ ಪಕ್ವ ತೆನೆ ಕಟಾವು ಮಾಡಿ.")
    else:
        add("ragi", "low", "Ragi Rain/Solar/Wind Suitable", "ರಾಗಿ ಬೆಳೆಗೆ ಸೂಕ್ತ ಹವಾಮಾನ",
            f"Solar ({round(solar_wm2)} W/m²) and wind ({wind_kmh:.1f} km/h) favor strong stems and grain dry-down.",
            f"ಬಿಸಿಲು ({round(solar_wm2)} W/m²) ಮತ್ತು ಗಾಳಿ ({wind_kmh:.1f} ಕಿಮೀ/ಗಂಟೆ) ರಾಗಿ ಬೆಳೆಗೆ ಉತ್ತಮವಾಗಿದೆ.",
            "Great solar window for grain threshing and sun-drying harvested earheads.",
            "ತೆನೆ ಒಣಗಿಸಲು ಮತ್ತು ಒಕ್ಕಣೆಗೆ ಉತ್ತಮ ಸೂರ್ಯಶಕ್ತಿ ಸಮಯ.")

    order = {"high": 0, "moderate": 1, "low": 2}
    risks.sort(key=lambda r: order.get(r["level"], 3))
    return risks


def _fetch_open_meteo_rain_solar_wind(city: str) -> tuple[str, float, float, float, float]:
    """Fetch live Rain, Solar irradiance/sunshine, and Wind speed from Open-Meteo (no API key needed)."""
    geo_url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + urllib.parse.urlencode({"name": city, "count": 1, "language": "en", "format": "json"})
    )
    with urllib.request.urlopen(geo_url, timeout=4) as resp:
        geo = json.loads(resp.read().decode("utf-8"))
    results = geo.get("results") or []
    if not results:
        raise ValueError("Location not found")
    loc = results[0]
    lat = float(loc["latitude"])
    lon = float(loc["longitude"])
    resolved_city = str(loc.get("name") or city)

    fc_url = (
        "https://api.open-meteo.com/v1/forecast?"
        + urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "current": "rain,wind_speed_10m,shortwave_radiation",
                "daily": "sunshine_duration,precipitation_sum",
                "timezone": "auto",
                "forecast_days": 1,
            }
        )
    )
    with urllib.request.urlopen(fc_url, timeout=4) as resp:
        fc = json.loads(resp.read().decode("utf-8"))
    cur = fc.get("current") or {}
    daily = fc.get("daily") or {}
    raw_rain = cur.get("rain")
    if raw_rain is None:
        raw_rain = (daily.get("precipitation_sum") or [0.0])[0]
    rain_mm = round(float(raw_rain or 0.0), 1)
    solar_wm2 = round(float(cur.get("shortwave_radiation") or 0.0), 1)
    sun_sec = float((daily.get("sunshine_duration") or [0.0])[0] or 0.0)
    sun_hours = round(max(0.0, sun_sec / 3600.0), 1)
    wind_kmh = round(float(cur.get("wind_speed_10m") or 0.0), 1)
    return resolved_city, rain_mm, solar_wm2, sun_hours, wind_kmh


def _build_weather_payload(
    *,
    live: bool,
    city: str,
    rain_mm: float,
    solar_wm2: float,
    sun_hours: float,
    wind_kmh: float,
    condition: str,
    crop: str,
    advisory: str,
    source_provider: str,
    scenario: str = "",
) -> dict:
    risks = compute_weather_risks(
        rain_mm=rain_mm,
        solar_wm2=solar_wm2,
        wind_kmh=wind_kmh,
        crop=crop,
        sun_hours=sun_hours,
    )
    cards = build_rain_solar_wind_summary(rain_mm, solar_wm2, sun_hours, wind_kmh)
    spray_safe = rain_mm < 1.0 and wind_kmh <= 15.0
    solar_pump_hours = round(min(9.0, max(1.0, sun_hours * 0.78)), 1)
    return {
        "live": live,
        "scenario": scenario,
        "city": city,
        "condition": condition,
        "sources": WEATHER_SOURCES,
        "source_provider": source_provider,
        "rain_mm": rain_mm,
        "solar_wm2": solar_wm2,
        "sun_hours": sun_hours,
        "wind_kmh": wind_kmh,
        "spray_safe": spray_safe,
        "solar_pump_hours": solar_pump_hours,
        "weather_cards": cards,
        "advisory": advisory,
        "risks": risks,
    }


@app.route("/api/weather")
def weather():
    if not current_user():
        return jsonify(error="Please sign in."), 401
    city = (request.args.get("city") or "Mandya").strip()[:80]
    crop = (request.args.get("crop") or "all").strip().lower()
    scenario = (request.args.get("scenario") or "").strip().lower()
    if crop != "all" and crop not in CROP_NAMES:
        return jsonify(error="Unknown crop filter."), 400

    # Deterministic Rain / Solar / Wind scenarios for offline demos & testing (no AI)
    presets = {
        "monsoon": (14.5, 160.0, 2.1, 21.0, "Heavy monsoon rain & low solar"),
        "high_solar": (0.0, 890.0, 9.8, 12.0, "High solar irradiance & calm dry spell"),
        "hot_dry": (0.0, 890.0, 9.8, 12.0, "High solar irradiance & calm dry spell"),
        "windy": (0.4, 520.0, 5.5, 29.0, "Strong wind gusts & spray-drift hazard"),
        "humid": (4.5, 240.0, 3.0, 9.0, "Light rain & low solar cloud cover"),
    }
    if scenario in presets:
        rain_mm, solar_wm2, sun_hours, wind_kmh, desc = presets[scenario]
        if rain_mm >= 5.0:
            advisory = "Rain & low-solar alert — pause spraying, open drainage, and scout crops for blight/rot."
        elif wind_kmh >= 22.0:
            advisory = "Strong wind alert — do not spray (drift risk); stake tall plants and check spores."
        else:
            advisory = "High solar window — peak solar pump output; water at root zone to ease dry stress."
        return jsonify(
            _build_weather_payload(
                live=False,
                scenario=scenario,
                city=city,
                rain_mm=rain_mm,
                solar_wm2=solar_wm2,
                sun_hours=sun_hours,
                wind_kmh=wind_kmh,
                condition=desc,
                crop=crop,
                advisory=advisory,
                source_provider="Simulated Rain · Solar · Wind",
            )
        )

    try:
        resolved_city, rain_mm, solar_wm2, sun_hours, wind_kmh = _fetch_open_meteo_rain_solar_wind(city)
        if rain_mm >= 1.0:
            desc = "Rainy & cloudy"
            advisory = "Rain active — hold foliar spraying to prevent wash-off and monitor wet leaves."
        elif wind_kmh >= 22.0:
            desc = "Strong wind"
            advisory = "High wind speed — avoid pesticide spraying due to drift risk."
        elif solar_wm2 >= 700:
            desc = "High solar & calm wind"
            advisory = "High solar radiation — peak solar pumping & grain-drying window."
        else:
            desc = "Balanced solar & calm wind"
            advisory = "Dry foliage & calm wind — suitable window for morning scouting or targeted care."
        return jsonify(
            _build_weather_payload(
                live=True,
                city=resolved_city,
                rain_mm=rain_mm,
                solar_wm2=solar_wm2,
                sun_hours=sun_hours,
                wind_kmh=wind_kmh,
                condition=desc,
                crop=crop,
                advisory=advisory,
                source_provider="Open-Meteo (Rain · Solar · Wind)",
            )
        )
    except (urllib.error.URLError, KeyError, ValueError, TimeoutError):
        rain_mm, solar_wm2, sun_hours, wind_kmh = 1.2, 640.0, 6.8, 11.0
        return jsonify(
            _build_weather_payload(
                live=False,
                city=city,
                rain_mm=rain_mm,
                solar_wm2=solar_wm2,
                sun_hours=sun_hours,
                wind_kmh=wind_kmh,
                condition="Moderate solar & light wind",
                crop=crop,
                advisory="Live Open-Meteo unreachable right now — showing offline Rain, Solar & Wind sample guidance.",
                source_provider="Offline Rain · Solar · Wind Model",
            )
        )


@app.route("/api/market-rates", methods=["GET", "POST", "DELETE"])
def market_rates():
    user = current_user()
    if not user:
        return jsonify(error="Please sign in."), 401

    if request.method == "GET":
        return jsonify(rates=core.get_market_rates_record(), can_update=can_update_market(user))

    if not can_update_market(user):
        return jsonify(error="Only the project owner can update market rates."), 403

    if request.method == "DELETE":
        core.reset_market_rates_record()
        return jsonify(ok=True)

    if not request.is_json:
        return jsonify(error="Bad request."), 415
    body = request.get_json(silent=True) or {}
    prices = body.get("prices")
    if not isinstance(prices, dict) or set(prices) != set(CROP_NAMES):
        return jsonify(error="Enter a rate for each listed crop."), 400
    try:
        clean_prices = {key: float(value) for key, value in prices.items()}
    except (TypeError, ValueError):
        return jsonify(error="Rates must be valid numbers."), 400
    if any(not np.isfinite(value) or value < 0 or value > 10000000 for value in clean_prices.values()):
        return jsonify(error="Rates must be between 0 and 10,000,000."), 400
    rate_date = body.get("date", "")
    source = body.get("source", "")
    try:
        date.fromisoformat(rate_date)
    except (TypeError, ValueError):
        return jsonify(error="Choose a valid rate date."), 400
    if not isinstance(source, str) or len(source.strip()) > 120:
        return jsonify(error="The source must be 120 characters or fewer."), 400

    data = {"prices": clean_prices, "date": rate_date, "source": source.strip()}
    core.save_market_rates_record(data)
    return jsonify(ok=True, rates=data)


@app.route("/predict", methods=["POST"])
def predict():
    user = current_user()
    if not user:
        return jsonify(error="Please sign in."), 401
    lang = "kn" if request.form.get("lang") == "kn" else "en"
    crop_key = request.form.get("crop", "auto")
    if crop_key not in CROP_NAMES and crop_key != "auto":
        msg = (
            "ಟೊಮೇಟೊ, ಭತ್ತ, ಮೆಕ್ಕೆಜೋಳ, ಅಡಿಕೆ, ರಾಗಿ ಅಥವಾ ಸ್ವಯಂ ಗುರುತಿಸುವಿಕೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ."
            if lang == "kn"
            else "Choose one of: tomato, rice, maize, arecanut, ragi, or auto."
        )
        return jsonify(error=msg), 400
    file = request.files.get("photo")
    if file is None:
        return jsonify(error="ಚಿತ್ರ ಅಪ್‌ಲೋಡ್ ಆಗಿಲ್ಲ." if lang == "kn" else "No photo uploaded."), 400
    raw = file.read()

    result = core.run_crop_model(raw, crop_key, lang=lang)
    if "error" in result:
        stage = result.get("stage")
        if stage == "model_missing":
            return jsonify(error=result["error"], stage=stage), 503
        if stage == "crop_identification":
            return jsonify(error=result["error"], stage=stage), 422
        if stage == "crop_validation":
            return jsonify(
                error=result["error"],
                stage=stage,
                detected_crop=result["detected_crop"],
                crop_confidence=result["crop_confidence"],
            ), 409
        is_bad_input = any(tok in result["error"] for tok in ("valid image", "5 MB", "ಮಾನ್ಯವಾದ"))
        status = 400 if is_bad_input else 500
        return jsonify(error=result["error"]), status

    top = result["results"][0]
    image_url = core.upload_scan_image(raw, file.mimetype or "image/jpeg")
    core.save_scan_record(
        user["id"],
        crop=result["crop"],
        label=top["label"],
        confidence=top["confidence"],
        image_url=image_url,
    )

    return jsonify(
        crop_identification={"crop": result["crop"], "confidence": round(result["crop_confidence"], 3)},
        results=[{"label": item["label"], "confidence": round(item["confidence"], 3)} for item in result["results"]],
        knowledge=result.get("knowledge"),
        visual_analysis=result.get("visual_analysis"),
        gradcam_url=result.get("gradcam_url"),
        focus_region=result.get("focus_region"),
        explanations=result.get("explanations"),
        image_url=image_url,
        note=result.get("note"),
    )


@app.route("/api/explain", methods=["POST"])
def explain_scan():
    if not current_user():
        return jsonify(error="Please sign in."), 401
    label = (request.form.get("label") or "").strip()
    lang = "kn" if request.form.get("language") == "kn" else "en"
    kb = core.get_disease_knowledge(label)
    if not kb:
        msg = "ಸ್ಕ್ಯಾನ್ ಫಲಿತಾಂಶ ಗುರುತಿಸಲಾಗಲಿಲ್ಲ." if lang == "kn" else "The scan result is not recognized."
        return jsonify(error=msg), 400

    try:
        confidence = float(request.form.get("confidence", "0.8"))
    except (TypeError, ValueError):
        confidence = 0.8
    confidence = max(0.0, min(1.0, confidence))

    results = [{"label": label, "confidence": confidence}]
    raw_alts = request.form.get("alternatives")
    if raw_alts:
        try:
            alts = json.loads(raw_alts)
            if isinstance(alts, list):
                for item in alts:
                    if isinstance(item, dict) and isinstance(item.get("label"), str) and item["label"] != label:
                        results.append({"label": item["label"], "confidence": float(item.get("confidence", 0.0))})
        except (TypeError, ValueError):
            pass

    visual_analysis = None
    gradcam_meta = None
    photo = request.files.get("photo")
    if photo is not None:
        raw = photo.read()
        if raw:
            image, img_err = core.validate_photo_bytes(raw, lang=lang)
            if image is not None and not img_err:
                visual_analysis = core.analyze_leaf_visuals(image, label)
                try:
                    model, labels = core.load_crop_model_and_labels()
                    if label in labels:
                        x = np.expand_dims(np.asarray(image.resize((core.IMG, core.IMG)), dtype=np.float32), 0)
                        gradcam_meta = core.compute_gradcam_overlay(model, x, image, labels.index(label))
                except Exception:
                    gradcam_meta = None

    built = core.build_local_explanation(
        label=label,
        confidence=confidence,
        results=results,
        visual_analysis=visual_analysis,
        gradcam_meta=gradcam_meta,
        kb=kb,
        language=lang,
    )
    return jsonify(
        explanation=built["text"],
        sections=built["sections"],
        knowledge=kb,
        visual_analysis=visual_analysis,
        gradcam_url=gradcam_meta["gradcam_url"] if gradcam_meta else None,
        focus_region=gradcam_meta["focus_region"] if gradcam_meta else None,
    )


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5001)), debug=True)
