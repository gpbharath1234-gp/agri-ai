"""Tests for the standalone Agri AI Flask + Supabase/SQLite + custom CNN backend."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agri_ai  # noqa: E402
import core  # noqa: E402


def _sample_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(35, 130, 50)).save(buf, format="JPEG")
    return buf.getvalue()


class AgriAITestCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_agri_ai.db")
        self.prev_db = os.environ.get("AGRI_AI_DB")
        self.prev_pg = os.environ.pop("DATABASE_URL", None)
        os.environ["AGRI_AI_DB"] = self.db_path
        core._INITIALIZED_DBS.clear()
        core.init_db(force=True)
        self.client = agri_ai.app.test_client()

    def tearDown(self):
        if self.prev_db is not None:
            os.environ["AGRI_AI_DB"] = self.prev_db
        else:
            os.environ.pop("AGRI_AI_DB", None)
        if self.prev_pg is not None:
            os.environ["DATABASE_URL"] = self.prev_pg
        self.tmpdir.cleanup()

    def test_knowledge_base_seeded_for_all_30_classes(self):
        items = core.list_disease_knowledge()
        self.assertEqual(len(items), 30)
        for item in items:
            self.assertTrue(item["symptoms_kn"], f"Missing symptoms_kn for {item['label']}")
            self.assertTrue(item["treatment_kn"], f"Missing treatment_kn for {item['label']}")
            self.assertTrue(item["prevention_kn"], f"Missing prevention_kn for {item['label']}")
            self.assertTrue(item["cause_type"], f"Missing cause_type for {item['label']}")
        eb = core.get_disease_knowledge("tomato_early_blight")
        self.assertIsNotNone(eb)
        self.assertIn("treatment", eb)
        self.assertIn("prevention", eb)

    def test_legacy_sqlite_migration_adds_kannada_columns(self):
        import sqlite3

        legacy_db = os.path.join(self.tmpdir.name, "legacy.db")
        conn = sqlite3.connect(legacy_db)
        conn.execute(
            """CREATE TABLE disease_knowledge (
                label TEXT PRIMARY KEY, crop TEXT NOT NULL,
                disease_name TEXT NOT NULL, disease_kn TEXT NOT NULL,
                explanation_en TEXT NOT NULL, explanation_kn TEXT NOT NULL,
                symptoms TEXT NOT NULL, treatment TEXT NOT NULL, prevention TEXT NOT NULL
            )"""
        )
        conn.execute(
            "INSERT INTO disease_knowledge VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("tomato_early_blight", "tomato", "Old", "ಹಳೆಯ", "en", "kn", "sym", "trt", "prv"),
        )
        conn.commit()
        conn.close()

        os.environ["AGRI_AI_DB"] = legacy_db
        core._INITIALIZED_DBS.clear()
        core.init_db(force=True)
        eb = core.get_disease_knowledge("tomato_early_blight")
        self.assertIsNotNone(eb)
        self.assertTrue(eb["symptoms_kn"])
        self.assertTrue(eb["treatment_kn"])
        self.assertEqual(eb["cause_type"], "fungal")

    def test_auth_routes_and_protected_api(self):
        self.assertEqual(self.client.get("/").status_code, 302)
        self.assertEqual(self.client.get("/login").status_code, 200)
        self.assertEqual(self.client.get("/api/knowledge").status_code, 401)

        r = self.client.post(
            "/api/register",
            json={"name": "Ravi Kumar", "email": "ravi@example.com", "password": "Password1"},
        )
        self.assertEqual(r.status_code, 200)

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"page-home", home.data)
        self.assertIn(b"page-tools", home.data)
        self.assertIn(b"page-settings", home.data)
        self.assertNotIn(b"MobileNetV2", home.data)

        prof = self.client.post("/api/profile", json={"name": "Ravi K"})
        self.assertEqual(prof.status_code, 200)
        self.assertEqual(self.client.get("/api/me").get_json()["user"]["name"], "Ravi K")
        pw = self.client.post("/api/password", json={"current_password": "Password1", "new_password": "NewPassword2"})
        self.assertEqual(pw.status_code, 200)

        kb_resp = self.client.get("/api/knowledge?crop=tomato")
        self.assertEqual(kb_resp.status_code, 200)
        self.assertEqual(len(kb_resp.get_json()["items"]), 10)

        w_resp = self.client.get("/api/weather?city=Mandya")
        self.assertEqual(w_resp.status_code, 200)
        self.assertEqual(w_resp.get_json()["city"], "Mandya")

    def test_predict_persists_scan_and_returns_knowledge(self):
        self.client.post(
            "/api/register",
            json={"name": "Asha", "email": "asha@example.com", "password": "Password1"},
        )
        labels = ["tomato_early_blight", "tomato_healthy", "rice_healthy"]
        probs = np.array([0.82, 0.12, 0.06], dtype=np.float64)
        fake_model = MagicMock(return_value=[probs])

        with patch.object(core, "load_crop_model_and_labels", return_value=(fake_model, labels)):
            resp = self.client.post(
                "/predict",
                data={"crop": "auto", "photo": (io.BytesIO(_sample_jpeg_bytes()), "leaf.jpg")},
                content_type="multipart/form-data",
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["crop_identification"]["crop"], "tomato")
        self.assertEqual(body["results"][0]["label"], "tomato_early_blight")
        self.assertEqual(body["knowledge"]["label"], "tomato_early_blight")

        scans = self.client.get("/api/scans").get_json()["scans"]
        self.assertEqual(len(scans), 1)
        self.assertEqual(scans[0]["label"], "tomato_early_blight")

        self.assertNotIn(b"East field", self.client.get("/").data)
        self.assertNotIn(b"West field", self.client.get("/").data)

    def test_explicit_crop_selection_honored_over_other_crop_probs(self):
        self.client.post(
            "/api/register",
            json={"name": "Kiran", "email": "kiran@example.com", "password": "Password1"},
        )
        labels = ["tomato_early_blight", "arecanut_koleroga", "arecanut_healthy_leaf"]
        probs = np.array([0.85, 0.10, 0.05], dtype=np.float64)
        fake_model = MagicMock(return_value=[probs])

        with patch.object(core, "load_crop_model_and_labels", return_value=(fake_model, labels)):
            resp = self.client.post(
                "/predict",
                data={"crop": "arecanut", "photo": (io.BytesIO(_sample_jpeg_bytes()), "areca.jpg")},
                content_type="multipart/form-data",
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["crop_identification"]["crop"], "arecanut")
        self.assertEqual(body["results"][0]["label"], "arecanut_koleroga")
        self.assertIsNotNone(body["note"])

        exp = self.client.post("/api/explain", data={"label": "arecanut_koleroga", "language": "en"})
        self.assertEqual(exp.status_code, 200)
        self.assertIn("Treatment:", exp.get_json()["explanation"])

    def test_bilingual_explain_and_real_model_gradcam(self):
        self.client.post(
            "/api/register",
            json={"name": "Meera", "email": "meera@example.com", "password": "Password1"},
        )
        # Bilingual /predict note and /api/explain with close alternative comparison
        labels = ["tomato_early_blight", "tomato_septoria_leaf_spot", "arecanut_healthy_leaf"]
        probs = np.array([0.12, 0.10, 0.78], dtype=np.float64)
        fake_model = MagicMock(return_value=[probs])
        with patch.object(core, "load_crop_model_and_labels", return_value=(fake_model, labels)):
            resp = self.client.post(
                "/predict",
                data={"crop": "tomato", "lang": "kn", "photo": (io.BytesIO(_sample_jpeg_bytes()), "leaf.jpg")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn("ಟೊಮೇಟೊ", body["note"])
        self.assertIn("explanations", body)
        self.assertIn("kn", body["explanations"])
        self.assertIn("en", body["explanations"])
        self.assertIn("Close alternative check", body["explanations"]["en"]["text"])
        self.assertIn("ಹತ್ತಿರದ ಪರ್ಯಾಯ", body["explanations"]["kn"]["text"])

        exp_kn = self.client.post(
            "/api/explain",
            data={
                "label": "tomato_early_blight",
                "confidence": "0.55",
                "alternatives": '[{"label": "tomato_septoria_leaf_spot", "confidence": 0.40}]',
                "language": "kn",
                "photo": (io.BytesIO(_sample_jpeg_bytes()), "leaf.jpg"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(exp_kn.status_code, 200)
        kn_body = exp_kn.get_json()
        self.assertIn("ಲಕ್ಷಣಗಳು:", kn_body["explanation"])
        self.assertIn("ಚಿಕಿತ್ಸೆ / ಮುಂದಿನ ಕ್ರಮ:", kn_body["explanation"])
        self.assertIn("ತಡೆಗಟ್ಟುವಿಕೆ:", kn_body["explanation"])
        self.assertIsNotNone(kn_body["visual_analysis"])

        # Real Keras model Grad-CAM check on an image with leaf-like color variation
        img = Image.new("RGB", (224, 224), color=(36, 128, 48))
        for px_x in range(70, 140):
            for px_y in range(70, 140):
                img.putpixel((px_x, px_y), (110, 72, 35))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        real_res = core.run_crop_model(buf.getvalue(), selected_crop="tomato", lang="en")
        self.assertNotIn("error", real_res)
        self.assertTrue((real_res.get("gradcam_url") or "").startswith("data:image/png;base64,"))
        self.assertIn(
            real_res.get("focus_region"),
            {"center", "upper-left", "upper-right", "lower-left", "lower-right", "spread"},
        )

    def test_rule_based_weather_disease_risk_alerts(self):
        self.client.post(
            "/api/register",
            json={"name": "Meena", "email": "meena@example.com", "password": "Password1"},
        )
        monsoon = self.client.get("/api/weather?city=Shivamogga&scenario=monsoon").get_json()
        self.assertEqual(monsoon["sources"], ["Rain", "Solar", "Wind"])
        self.assertGreater(monsoon["rain_mm"], 5.0)
        self.assertFalse(monsoon["spray_safe"])
        self.assertEqual([c["source"] for c in monsoon["weather_cards"]], ["Rain", "Solar", "Wind"])
        high_crops = {r["crop"]: r["disease_en"] for r in monsoon["risks"] if r["level"] == "high"}
        self.assertIn("arecanut", high_crops)
        self.assertIn("tomato", high_crops)
        self.assertIn("rice", high_crops)

        hot_dry = self.client.get("/api/weather?city=Ballari&crop=tomato&scenario=hot_dry").get_json()
        self.assertEqual(len(hot_dry["risks"]), 1)
        self.assertEqual(hot_dry["risks"][0]["level"], "high")
        self.assertIn("Spider Mites", hot_dry["risks"][0]["disease_en"])
        self.assertGreaterEqual(hot_dry["solar_wm2"], 800)

        windy = self.client.get("/api/weather?city=Haveri&scenario=windy").get_json()
        self.assertFalse(windy["spray_safe"])
        self.assertGreaterEqual(windy["wind_kmh"], 22.0)
        self.assertIn("Strong wind", windy["advisory"])
        maize_wind = [r for r in windy["risks"] if r["crop"] == "maize"][0]
        self.assertEqual(maize_wind["level"], "high")

        page_html = self.client.get("/").get_data(as_text=True)
        for tool_id in ("tool-fert", "tool-spray", "tool-area", "tool-solar"):
            self.assertIn(tool_id, page_html)
        for hidden_text in ("30 classes from Supabase / SQLite", "Rule-based", "weatherRiskGrid", "homeRiskList"):
            self.assertNotIn(hidden_text, page_html)
        login_html = self.client.get("/login").get_data(as_text=True)
        self.assertNotIn("Supabase/SQLite", login_html)


if __name__ == "__main__":
    unittest.main()
