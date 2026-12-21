# Agri AI — Crop Disease Detection & Farmer Services

Standalone Flask + HTML/CSS/JS + Supabase (SQLite fallback) + Custom TensorFlow/Keras CNN project, separate from Streamlit and Render.

## Stack
- **Frontend:** HTML, CSS, JavaScript (`login.html`, `index.html`, `static/images/`)
- **Backend API:** Python + Flask + `flask-cors` (`agri_ai.py`, `core.py`)
- **Model:** Custom CNN trained from scratch in Google Colab (`cropguard_full.keras`, `cropguard_labels.json` — 30 classes across Tomato, Rice, Maize, Arecanut, Ragi)
- **Database & Storage:** Supabase PostgreSQL (`DATABASE_URL`) with automatic SQLite offline fallback (`agri_ai.db`) + optional Supabase Storage (`SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_BUCKET`)
- **Knowledge Base:** 30-class disease explanations, symptoms, treatment & prevention stored in `disease_knowledge` table (Supabase / SQLite)
- **Hosting:** Vercel (`vercel.json`, `api/index.py`)
- **Weather & Maps:** Open-Meteo free API (no API key required; Rain, Solar & Wind telemetry with offline fallback) & Google Maps nearby agri-shop search

## Setup & Run Locally
1. Place your Colab-trained `cropguard_full.keras` (and `cropguard_labels.json`) in this folder.
2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the Flask app:
   ```bash
   python agri_ai.py
   ```
4. Open `http://127.0.0.1:5001/login`.

## Run Tests
```bash
python -m unittest discover -s tests -v
```
