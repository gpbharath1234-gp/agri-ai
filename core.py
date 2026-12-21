"""Core backend for Agri AI: Supabase/SQLite persistence, knowledge base, Storage, and custom CNN inference."""

from __future__ import annotations

import base64
import functools
import io
import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
import uuid
from datetime import date
from typing import Any

import numpy as np
from PIL import Image
from werkzeug.security import check_password_hash, generate_password_hash

BASE = os.path.dirname(os.path.abspath(__file__))
IMG = 224
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s]{2,}$")
DUMMY_HASH = generate_password_hash("not-a-real-password")

CROP_NAMES = {
    "tomato": "Tomato",
    "rice": "Rice",
    "maize": "Maize",
    "arecanut": "Arecanut",
    "ragi": "Ragi",
}

CROP_NAMES_KN = {
    "tomato": "ಟೊಮೇಟೊ",
    "rice": "ಭತ್ತ",
    "maize": "ಮೆಕ್ಕೆಜೋಳ",
    "arecanut": "ಅಡಿಕೆ",
    "ragi": "ರಾಗಿ",
}

# 30-class bilingual agricultural knowledge base:
# (label, crop, cause_type, disease_name, disease_kn,
#  explanation_en, explanation_kn,
#  symptoms, symptoms_kn,
#  treatment, treatment_kn,
#  prevention, prevention_kn)
SEED_KNOWLEDGE: list[tuple[str, str, str, str, str, str, str, str, str, str, str, str, str]] = [
    (
        "arecanut_healthy_foot", "arecanut", "healthy",
        "Arecanut Healthy Foot", "ಅಡಿಕೆ ಆರೋಗ್ಯಕರ ಬುಡ",
        "No root or foot rot signs detected on the palm base.",
        "ಅಡಿಕೆ ಬುಡದಲ್ಲಿ ಕೊಳೆತ ಲಕ್ಷಣಗಳು ಕಂಡುಬಂದಿಲ್ಲ.",
        "Firm root collar, no oozing or dark decay.",
        "ಬುಡದ ಭಾಗ ಗಟ್ಟಿಯಾಗಿದೆ; ದ್ರವ ಸ್ರಾವ ಅಥವಾ ಕಪ್ಪು ಕೊಳೆತ ಇಲ್ಲ.",
        "No chemical treatment needed; maintain organic mulch.",
        "ರಾಸಾಯನಿಕ ಚಿಕಿತ್ಸೆ ಅಗತ್ಯವಿಲ್ಲ; ಸಾವಯವ ಹೊದಿಕೆ (ಮಲ್ಚ್) ನಿರ್ವಹಿಸಿ.",
        "Keep palm basins weed-free and well-drained during monsoon.",
        "ಮಳೆಗಾಲದಲ್ಲಿ ಅಡಿಕೆ ಬುಡದ ಗುಂಡಿಗಳಲ್ಲಿ ನೀರು ನಿಲ್ಲದಂತೆ ಮತ್ತು ಕಳೆ ಇಲ್ಲದಂತೆ ನೋಡಿಕೊಳ್ಳಿ.",
    ),
    (
        "arecanut_healthy_leaf", "arecanut", "healthy",
        "Arecanut Healthy Leaf", "ಅಡಿಕೆ ಆರೋಗ್ಯಕರ ಎಲೆ",
        "Foliage appears green and healthy without yellowing or spots.",
        "ಅಡಿಕೆ ಗರಿಗಳು ಹಸಿರಾಗಿ ಆರೋಗ್ಯಕರವಾಗಿವೆ.",
        "Uniform green fronds without necrotic margins.",
        "ಒಣಗಿದ ಅಂಚುಗಳಿಲ್ಲದೆ ಸಮನಾದ ಹಸಿರು ಗರಿಗಳು ಕಾಣಿಸುತ್ತಿವೆ.",
        "Continue balanced NPK and organic compost.",
        "ಸಮತೋಲಿತ ಎನ್‌ಪಿಕೆ ಗೊಬ್ಬರ ಮತ್ತು ಸಾವಯವ ಕಾಂಪೋಸ್ಟ್ ಮುಂದುವರಿಸಿ.",
        "Ensure adequate drainage and regular irrigation in dry months.",
        "ಸಮರ್ಪಕ ಬಸಿದುಹೋಗುವಿಕೆ ಮತ್ತು ಬೇಸಿಗೆಯಲ್ಲಿ ನಿಯಮಿತ ನೀರಾವರಿ ಒದಗಿಸಿ.",
    ),
    (
        "arecanut_koleroga", "arecanut", "oomycete",
        "Arecanut Koleroga (Fruit Rot)", "ಅಡಿಕೆ ಕೊಳೆರೋಗ",
        "Fungal fruit rot (Phytophthora meadii) common during heavy monsoon humidity.",
        "ಭಾರೀ ಮಳೆಗಾಲದ ತೇವಾಂಶದಲ್ಲಿ ಕಾಣಿಸುವ ಶಿಲೀಂಧ್ರ ಕಾಯಿ ಕೊಳೆರೋಗ.",
        "Dark water-soaked patches near nut calyx and premature nut drop.",
        "ಕಾಯಿಯ ತೊಟ್ಟಿನ ಬಳಿ ನೀರಿನಿಂದ ನೆನೆದ ಕಪ್ಪು ಮಚ್ಚೆಗಳು ಮತ್ತು ಅಕಾಲಿಕ ಕಾಯಿ ಉದುರುವಿಕೆ.",
        "Collect and destroy fallen nuts; consult horticulture officer for 1% Bordeaux mixture spraying.",
        "ಉದುರಿದ ಕಾಯಿಗಳನ್ನು ಸಂಗ್ರಹಿಸಿ ನಾಶಪಡಿಸಿ; 1% ಬೋರ್ಡೋ ಮಿಶ್ರಣ ಸಿಂಪಡಣೆಗೆ ತೋಟಗಾರಿಕೆ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "Apply pre-monsoon protective Bordeaux spray and clear crown debris.",
        "ಮಳೆಗಾಲದ ಮೊದಲು ರಕ್ಷಣಾತ್ಮಕ ಬೋರ್ಡೋ ಸಿಂಪಡಣೆ ಮಾಡಿ ಮತ್ತು ಗೊನೆಯ ಕಸವನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಿ.",
    ),
    (
        "arecanut_stem_damage", "arecanut", "pest",
        "Arecanut Stem Damage", "ಅಡಿಕೆ ಕಾಂಡದ ಹಾನಿ",
        "Bark cracking, stem bleeding, or insect boring on the trunk.",
        "ಕಾಂಡದ ತೊಗಟೆ ಸೀಳು, ದ್ರವ ಸ್ರಾವ ಅಥವಾ ಕೀಟ ಹಾನಿ.",
        "Reddish-brown ooze, cracks, or bore holes on the stem.",
        "ಕಾಂಡದ ಮೇಲೆ ಕೆಂಪು-ಕಂದು ದ್ರವ ಸ್ರಾವ, ಸೀಳುಗಳು ಅಥವಾ ಕೀಟ ರಂಧ್ರಗಳು.",
        "Clean damaged bark and consult KVK/horticulture officer for stem paste or dressing.",
        "ಹಾನಿಗೊಂಡ ತೊಗಟೆಯನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಿ ಮತ್ತು ಕಾಂಡದ ಲೇಪನಕ್ಕೆ ಕೆವಿಕೆ/ತೋಟಗಾರಿಕೆ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "Avoid mechanical injury during weeding and apply neem cake around palm basins.",
        "ಕಳೆ ತೆಗೆಯುವಾಗ ಕಾಂಡಕ್ಕೆ ಗಾಯವಾಗದಂತೆ ಎಚ್ಚರ ವಹಿಸಿ ಮತ್ತು ಬುಡಕ್ಕೆ ಬೇವಿನ ಹಿಂಡಿ ಹಾಕಿ.",
    ),
    (
        "arecanut_yellow_leaf", "arecanut", "abiotic_or_complex",
        "Arecanut Yellow Leaf Disease", "ಅಡಿಕೆ ಹಳದಿ ಎಲೆ ರೋಗ",
        "Yellowing starting from mid-whorl leaflet tips, reducing nut yield.",
        "ಮಧ್ಯದ ಗರಿಗಳ ತುದಿಯಿಂದ ಹಳದಿ ಬಣ್ಣ ಹರಡುವ ರೋಗ.",
        "Tip-to-base yellowing on middle fronds and brittle leaflets.",
        "ಮಧ್ಯದ ಗರಿಗಳ ತುದಿಯಿಂದ ಬುಡದವರೆಗೆ ಹಳದಿ ಬಣ್ಣ ಮತ್ತು ಸುಲಭವಾಗಿ ಮುರಿಯುವ ಎಲೆಗಳು.",
        "Test soil pH and micronutrients; consult CPCRI/KVK for palm nutrition plan.",
        "ಮಣ್ಣಿನ ರಸಸಾರ (pH) ಮತ್ತು ಸೂಕ್ಷ್ಮ ಪೋಷಕಾಂಶ ಪರೀಕ್ಷಿಸಿ; ಪೋಷಣಾ ಯೋಜನೆಗೆ ಕೆವಿಕೆ/ಸಿಪಿಸಿಆರ್‌ಐ ಸಂಪರ್ಕಿಸಿ.",
        "Maintain drainage, apply balanced organic manure with zinc/boron micronutrients.",
        "ನೀರು ಬಸಿದುಹೋಗುವಿಕೆ ಕಾಪಾಡಿ, ಸಾವಯವ ಗೊಬ್ಬರದೊಂದಿಗೆ ಜಿಂಕ್ ಮತ್ತು ಬೋರಾನ್ ಪೋಷಕಾಂಶ ನೀಡಿ.",
    ),
    (
        "maize_common_rust", "maize", "fungal",
        "Maize Common Rust", "ಮೆಕ್ಕೆಜೋಳ ತುಕ್ಕು ರೋಗ",
        "Fungal disease producing cinnamon-brown pustules on leaf surfaces.",
        "ಎಲೆಗಳ ಎರಡೂ ಬದಿಗಳಲ್ಲಿ ಕಂದು-ಕಿತ್ತಳೆ ಉಬ್ಬಿದ ಚುಕ್ಕೆಗಳು.",
        "Elongated powdery reddish-brown pustules on upper and lower leaves.",
        "ಎಲೆಯ ಮೇಲ್ಭಾಗ ಮತ್ತು ಕೆಳಭಾಗದಲ್ಲಿ ಉದ್ದನೆಯ ಪುಡಿಯಂತಹ ಕೆಂಪು-ಕಂದು ಗುಳ್ಳೆಗಳು.",
        "Consult agriculture officer for registered triazole/strobilurin fungicide if severe.",
        "ರೋಗ ತೀವ್ರವಾಗಿದ್ದರೆ ಅನುಮೋದಿತ ಶಿಲೀಂಧ್ರನಾಶಕ ಸಿಂಪಡಣೆಗೆ ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "Grow rust-tolerant maize hybrids and sow on recommended dates.",
        "ತುಕ್ಕು ರೋಗ ನಿರೋಧಕ ಮೆಕ್ಕೆಜೋಳ ತಳಿಗಳನ್ನು ಬೆಳೆಯಿರಿ ಮತ್ತು ಶಿಫಾರಸು ಮಾಡಿದ ಸಮಯದಲ್ಲಿ ಬಿತ್ತನೆ ಮಾಡಿ.",
    ),
    (
        "maize_gray_leaf_spot", "maize", "fungal",
        "Maize Gray Leaf Spot", "ಮೆಕ್ಕೆಜೋಳ ಬೂದು ಎಲೆ ಚುಕ್ಕೆ",
        "Fungal blight forming rectangular gray-tan lesions restricted by leaf veins.",
        "ಎಲೆ ನರಗಳ ನಡುವೆ ಆಯತಾಕಾರದ ಬೂದು-ಕಂದು ಮಚ್ಚೆಗಳು.",
        "Narrow rectangular tan-to-gray lesions running parallel to veins.",
        "ಎಲೆ ನರಗಳಿಗೆ ಸಮಾನಾಂತರವಾಗಿ ಕಾಣಿಸುವ ಕಿರಿದಾದ ಆಯತಾಕಾರದ ಬೂದು-ಕಂದು ಮಚ್ಚೆಗಳು.",
        "Remove heavily infected lower leaves if localized; consult KVK before spraying.",
        "ಸೋಂಕು ಸೀಮಿತವಾಗಿದ್ದರೆ ತೀವ್ರವಾಗಿ ಬಾಧಿತ ಕೆಳಗಿನ ಎಲೆಗಳನ್ನು ತೆಗೆಯಿರಿ; ಸಿಂಪಡಣೆಗೆ ಮುನ್ನ ಕೆವಿಕೆ ಸಲಹೆ ಪಡೆಯಿರಿ.",
        "Rotate maize with legumes and plow under infected crop residue.",
        "ದ್ವಿದಳ ಧಾನ್ಯಗಳೊಂದಿಗೆ ಬೆಳೆ ಪರಿವರ್ತನೆ ಮಾಡಿ ಮತ್ತು ಸೋಂಕಿತ ಬೆಳೆ ಉಳಿಕೆಗಳನ್ನು ಮಣ್ಣಿನಲ್ಲಿ ಉಳುಮೆ ಮಾಡಿ.",
    ),
    (
        "maize_healthy", "maize", "healthy",
        "Maize Healthy", "ಮೆಕ್ಕೆಜೋಳ ಆರೋಗ್ಯಕರ",
        "Maize foliage looks healthy with no blight or rust lesions.",
        "ಮೆಕ್ಕೆಜೋಳದ ಎಲೆಗಳು ಆರೋಗ್ಯಕರವಾಗಿವೆ.",
        "Clean green leaves without pustules or rectangular lesions.",
        "ಗುಳ್ಳೆಗಳು ಅಥವಾ ಆಯತಾಕಾರದ ಮಚ್ಚೆಗಳಿಲ್ಲದೆ ಸ್ವಚ್ಛ ಹಸಿರು ಎಲೆಗಳು ಕಾಣಿಸುತ್ತಿವೆ.",
        "Maintain standard weeding and irrigation schedule.",
        "ಸಾಮಾನ್ಯ ಕಳೆ ನಿಯಂತ್ರಣ ಮತ್ತು ನೀರಾವರಿ ವೇಳಾಪಟ್ಟಿಯನ್ನು ಮುಂದುವರಿಸಿ.",
        "Use certified hybrid seed and balanced nitrogen/potash fertilization.",
        "ಪ್ರಮಾಣೀಕೃತ ಹೈಬ್ರಿಡ್ ಬೀಜ ಮತ್ತು ಸಮತೋಲಿತ ಸಾರಜನಕ/ಪೊಟ್ಯಾಶ್ ಗೊಬ್ಬರ ಬಳಸಿ.",
    ),
    (
        "maize_northern_leaf_blight", "maize", "fungal",
        "Maize Northern Leaf Blight", "ಮೆಕ್ಕೆಜೋಳ ಉತ್ತರದ ಎಲೆ ಅಂಗಮಾರಿ",
        "Cigar-shaped gray-green lesions that coalesce and dry out leaves.",
        "ಎಲೆಗಳ ಮೇಲೆ ಸಿಗಾರ್ ಆಕಾರದ ಬೂದು-ಹಸಿರು ಉದ್ದನೆಯ ಮಚ್ಚೆಗಳು.",
        "Large elliptical gray-green lesions (2–15 cm) starting on lower leaves.",
        "ಕೆಳಗಿನ ಎಲೆಗಳಿಂದ ಆರಂಭವಾಗುವ ದೊಡ್ಡ ಸಿಗಾರ್ ಆಕಾರದ ಬೂದು-ಹಸಿರು ಮಚ್ಚೆಗಳು (2–15 ಸೆಂ.ಮೀ).",
        "Consult extension officer on foliar fungicide if lesions reach upper ear leaves early.",
        "ತೆನೆ ಎಲೆಗಳಿಗೆ ಮಚ್ಚೆ ಬೇಗ ಹರಡಿದರೆ ಸಿಂಪಡಣೆಗೆ ಕೃಷಿ ವಿಸ್ತರಣಾಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "Choose resistant hybrids, space rows properly, and rotate crops.",
        "ರೋಗ ನಿರೋಧಕ ತಳಿಗಳನ್ನು ಆಯ್ಕೆ ಮಾಡಿ, ಸಾಲುಗಳ ಅಂತರ ಕಾಪಾಡಿ ಮತ್ತು ಬೆಳೆ ಪರಿವರ್ತನೆ ಮಾಡಿ.",
    ),
    (
        "ragi_downy_mildew", "ragi", "oomycete",
        "Ragi Downy Mildew", "ರಾಗಿ ಡೌನಿ ಮಿಲ್ಡ್ಯೂ",
        "Oomycete infection causing pale yellowing and downy growth under damp leaves.",
        "ತೇವಾಂಶದಲ್ಲಿ ಎಲೆ ಕೆಳಗೆ ಬೂದು ಬೆಳವಣಿಗೆ ಮತ್ತು ಹಳದಿ ಮಚ್ಚೆಗಳು.",
        "Chlorotic streaks on upper leaf and white-gray downy growth underneath.",
        "ಎಲೆಯ ಮೇಲ್ಭಾಗದಲ್ಲಿ ತಿಳಿ ಹಳದಿ ಗೆರೆಗಳು ಮತ್ತು ಕೆಳಭಾಗದಲ್ಲಿ ಬಿಳಿ-ಬೂದು ಮೃದು ಬೆಳವಣಿಗೆ.",
        "Rogue early infected seedlings and consult KVK for approved seed/foliar options.",
        "ಪ್ರಾರಂಭದಲ್ಲೇ ಸೋಂಕಿತ ಸಸಿಗಳನ್ನು ಕಿತ್ತುಹಾಕಿ ಮತ್ತು ಅನುಮೋದಿತ ಚಿಕಿತ್ಸೆಗೆ ಕೆವಿಕೆ ಸಂಪರ್ಕಿಸಿ.",
        "Use treated seed, improve field drainage, and avoid overcrowding.",
        "ಬೀಜೋಪಚಾರ ಮಾಡಿದ ಬೀಜ ಬಳಸಿ, ನೀರು ಬಸಿದುಹೋಗುವಿಕೆ ಸುಧಾರಿಸಿ ಮತ್ತು ದಟ್ಟ ಬಿತ್ತನೆ ತಪ್ಪಿಸಿ.",
    ),
    (
        "ragi_healthy", "ragi", "healthy",
        "Ragi Healthy", "ರಾಗಿ ಆರೋಗ್ಯಕರ",
        "Finger millet leaves and tillers appear healthy.",
        "ರಾಗಿ ಗಿಡಗಳು ಮತ್ತು ಎಲೆಗಳು ಆರೋಗ್ಯಕರವಾಗಿವೆ.",
        "Vigorous green tillers with no mottling or smut.",
        "ಮಚ್ಚೆ ಅಥವಾ ಕಾಡಿಗೆ ರೋಗವಿಲ್ಲದೆ ಆರೋಗ್ಯಕರ ಹಸಿರು ಕವಲುಗಳು.",
        "Continue normal intercultural weeding and moisture conservation.",
        "ನಿಯಮಿತ ಅಂತರ ಬೇಸಾಯ, ಕಳೆ ನಿಯಂತ್ರಣ ಮತ್ತು ತೇವಾಂಶ ಸಂರಕ್ಷಣೆ ಮುಂದುವರಿಸಿ.",
        "Use certified seed suited to local rainfall and red loam soil.",
        "ಸ್ಥಳೀಯ ಮಳೆ ಮತ್ತು ಕೆಂಪು ಮಣ್ಣಿಗೆ ಸೂಕ್ತವಾದ ಪ್ರಮಾಣೀಕೃತ ಬೀಜ ಬಳಸಿ.",
    ),
    (
        "ragi_mottle", "ragi", "viral",
        "Ragi Leaf Mottle", "ರಾಗಿ ಎಲೆ ಬಣ್ಣ ಮಚ್ಚೆ",
        "Mosaic mottling and uneven pale patches often linked to viral vectors or stress.",
        "ಎಲೆಗಳ ಮೇಲೆ ಅಸಮ ಹಸಿರು-ಹಳದಿ ಮಚ್ಚೆ ಬಣ್ಣ.",
        "Alternating light and dark green streaks with mild stunting.",
        "ತಿಳಿ ಮತ್ತು ಗಾಢ ಹಸಿರು ಪರ್ಯಾಯ ಗೆರೆಗಳು ಹಾಗೂ ಸಸ್ಯದ ಬೆಳವಣಿಗೆ ಕುಂಠಿತ.",
        "Control aphids/leafhoppers and remove severely stunted early plants.",
        "ರಸ ಹೀರುವ ಹೇನು/ಜಿಗಿಹುಳಗಳನ್ನು ನಿಯಂತ್ರಿಸಿ ಮತ್ತು ತೀವ್ರವಾಗಿ ಕುಂಠಿತವಾದ ಗಿಡಗಳನ್ನು ತೆಗೆಯಿರಿ.",
        "Keep field borders weed-free and sow synchronously in the locality.",
        "ಹೊಲದ ಅಂಚುಗಳನ್ನು ಕಳೆಮುಕ್ತವಾಗಿಡಿ ಮತ್ತು ಪ್ರದೇಶದಲ್ಲಿ ಏಕಕಾಲದಲ್ಲಿ ಬಿತ್ತನೆ ಮಾಡಿ.",
    ),
    (
        "ragi_smut", "ragi", "fungal",
        "Ragi Smut", "ರಾಗಿ ಕಾಡಿಗೆ ರೋಗ",
        "Fungal disease turning developing grains in earheads into dark spore sacs.",
        "ತೆನೆಯ ಕಾಳುಗಳು ಕಪ್ಪು ಪುಡಿಯಂತಹ ಬೀಜಕ ಚೀಲಗಳಾಗಿ ಬದಲಾಗುವುದು.",
        "Swollen dark-brown to black powdery grains on earheads.",
        "ತೆನೆಯ ಕಾಳುಗಳು ಉಬ್ಬಿ ಕಪ್ಪು-ಕಂದು ಪುಡಿಯಂತಹ ಬೀಜಕ ಚೀಲಗಳಾಗಿ ಮಾರ್ಪಡುವುದು.",
        "Carefully bag and destroy infected earheads before spores disperse.",
        "ಬೀಜಕಗಳು ಹರಡುವ ಮೊದಲು ಸೋಂಕಿತ ತೆನೆಗಳನ್ನು ಚೀಲದಲ್ಲಿ ಕಟ್ಟಿ ಸುರಕ್ಷಿತವಾಗಿ ನಾಶಪಡಿಸಿ.",
        "Do not reuse seed from affected plots; practice seed treatment and rotation.",
        "ಸೋಂಕಿತ ಹೊಲದ ಬೀಜವನ್ನು ಮರುಬಳಕೆ ಮಾಡಬೇಡಿ; ಬೀಜೋಪಚಾರ ಮತ್ತು ಬೆಳೆ ಪರಿವರ್ತನೆ ಪಾಲಿಸಿ.",
    ),
    (
        "ragi_wilt", "ragi", "fungal",
        "Ragi Wilt", "ರಾಗಿ ಬಾಡುವಿಕೆ",
        "Root or vascular wilt causing drooping and premature drying.",
        "ಬೇರು ಅಥವಾ ನಾಳೀಯ ಸೋಂಕಿನಿಂದ ಗಿಡ ಬಾಡಿ ಒಣಗುವುದು.",
        "Drooping foliage despite soil moisture and darkened lower stem/roots.",
        "ಮಣ್ಣಿನಲ್ಲಿ ತೇವಾಂಶವಿದ್ದರೂ ಎಲೆಗಳು ಬಾಡುವುದು ಮತ್ತು ಕೆಳಕಾಂಡ/ಬೇರುಗಳು ಕಪ್ಪಾಗುವುದು.",
        "Improve drainage and consult KVK before any soil drench.",
        "ನೀರು ನಿಲ್ಲದಂತೆ ಬಸಿದುಹೋಗುವಿಕೆ ಸರಿಪಡಿಸಿ ಮತ್ತು ಮಣ್ಣಿನ ಚಿಕಿತ್ಸೆಗೆ ಮುನ್ನ ಕೆವಿಕೆ ಸಲಹೆ ಪಡೆಯಿರಿ.",
        "Enrich soil with Trichoderma-fortified compost and rotate with pulses.",
        "ಟ್ರೈಕೋಡರ್ಮಾ ಮಿಶ್ರಿತ ಕಾಂಪೋಸ್ಟ್ ಬಳಸಿ ಮತ್ತು ದ್ವಿದಳ ಧಾನ್ಯಗಳೊಂದಿಗೆ ಬೆಳೆ ಪರಿವರ್ತನೆ ಮಾಡಿ.",
    ),
    (
        "rice_bacterial_leaf_blight", "rice", "bacterial",
        "Rice Bacterial Leaf Blight", "ಭತ್ತದ ಬ್ಯಾಕ್ಟೀರಿಯಾ ಎಲೆ ಅಂಗಮಾರಿ",
        "Bacterial infection causing water-soaked stripes turning yellow-white along leaf margins.",
        "ಎಲೆ ಅಂಚಿನಲ್ಲಿ ನೀರಿನಿಂದ ನೆನೆದ ಗೆರೆಗಳು ಹಳದಿ-ಬಿಳುಪಾಗುವುದು.",
        "Wavy yellow-to-straw stripes starting from leaf tips and margins.",
        "ಎಲೆ ತುದಿ ಮತ್ತು ಅಂಚುಗಳಿಂದ ಆರಂಭವಾಗುವ ಅಲೆಯಾಕಾರದ ಹಳದಿ-ಒಣಹುಲ್ಲು ಬಣ್ಣದ ಗೆರೆಗಳು.",
        "Drain standing water temporarily and avoid excess nitrogen top-dressing.",
        "ತಾತ್ಕಾಲಿಕವಾಗಿ ನಿಂತ ನೀರನ್ನು ಬಸಿದುಹಾಕಿ ಮತ್ತು ಹೆಚ್ಚುವರಿ ಯೂರಿಯಾ/ಸಾರಜನಕ ಮೇಲುಗೊಬ್ಬರ ತಪ್ಪಿಸಿ.",
        "Plant resistant paddy varieties, use clean seed, and balance potassium.",
        "ರೋಗ ನಿರೋಧಕ ಭತ್ತದ ತಳಿಗಳನ್ನು ಬೆಳೆಸಿ, ಶುದ್ಧ ಬೀಜ ಬಳಸಿ ಮತ್ತು ಪೊಟ್ಯಾಶ್ ಸಮತೋಲನ ಕಾಪಾಡಿ.",
    ),
    (
        "rice_brown_spot", "rice", "fungal",
        "Rice Brown Spot", "ಭತ್ತದ ಕಂದು ಚುಕ್ಕೆ ರೋಗ",
        "Fungal leaf spot common in nutrient-deficient or moisture-stressed paddy.",
        "ಪೋಷಕಾಂಶ ಕೊರತೆ ಇರುವ ಭತ್ತದಲ್ಲಿ ಕಾಣಿಸುವ ಕಂದು ಚುಕ್ಕೆಗಳು.",
        "Oval dark-brown spots with yellow halos on leaves and glumes.",
        "ಎಲೆ ಮತ್ತು ಕಾಳುಗಳ ಮೇಲೆ ಹಳದಿ ವಲಯದೊಂದಿಗೆ ಅಂಡಾಕಾರದ ಗಾಢ ಕಂದು ಚುಕ್ಕೆಗಳು.",
        "Correct potassium/zinc deficiency after soil check; ask officer if spraying is needed.",
        "ಮಣ್ಣು ಪರೀಕ್ಷೆಯ ನಂತರ ಪೊಟ್ಯಾಶ್/ಜಿಂಕ್ ಕೊರತೆ ಸರಿಪಡಿಸಿ; ಸಿಂಪಡಣೆ ಅಗತ್ಯವಿದ್ದರೆ ಅಧಿಕಾರಿಯನ್ನು ಕೇಳಿ.",
        "Use hot-water or fungicide-treated seed and maintain balanced NPK nutrition.",
        "ಬೀಜೋಪಚಾರ ಮಾಡಿದ ಬೀಜ ಬಳಸಿ ಮತ್ತು ಸಮತೋಲಿತ ಎನ್‌ಪಿಕೆ ಪೋಷಣೆ ನೀಡಿ.",
    ),
    (
        "rice_healthy", "rice", "healthy",
        "Rice Healthy", "ಭತ್ತ ಆರೋಗ್ಯಕರ",
        "Rice leaves look clean and free of blast, blight, or brown spots.",
        "ಭತ್ತದ ಎಲೆಗಳು ರೋಗಮುಕ್ತವಾಗಿ ಆರೋಗ್ಯಕರವಾಗಿವೆ.",
        "Uniform green leaf blades without lesions or tip scald.",
        "ಮಚ್ಚೆ ಅಥವಾ ತುದಿ ಸುಟ್ಟ ಲಕ್ಷಣಗಳಿಲ್ಲದೆ ಸಮನಾದ ಹಸಿರು ಎಲೆಗಳು.",
        "Maintain recommended shallow water level and weed control.",
        "ಶಿಫಾರಸು ಮಾಡಿದ ಆಳದಲ್ಲಿ ನೀರು ಮತ್ತು ಕಳೆ ನಿಯಂತ್ರಣವನ್ನು ಮುಂದುವರಿಸಿ.",
        "Follow balanced split nitrogen application and periodic scouting.",
        "ಸಮತೋಲಿತ ಕಂತುಗಳಲ್ಲಿ ಸಾರಜನಕ ಗೊಬ್ಬರ ನೀಡಿ ಮತ್ತು ನಿಯಮಿತವಾಗಿ ಗದ್ದೆ ಪರಿಶೀಲಿಸಿ.",
    ),
    (
        "rice_leaf_blast", "rice", "fungal",
        "Rice Leaf Blast", "ಭತ್ತದ ಎಲೆ ಬ್ಲಾಸ್ಟ್ ರೋಗ",
        "Fungal disease producing diamond/spindle-shaped spots with gray centers.",
        "ಎಲೆಯ ಮೇಲೆ ಬೂದು ಮಧ್ಯಭಾಗದ ವಜ್ರಾಕಾರದ ಮಚ್ಚೆಗಳು.",
        "Spindle-shaped lesions with brown borders and gray-white centers.",
        "ಕಂದು ಅಂಚು ಮತ್ತು ಬೂದು-ಬಿಳಿ ಮಧ್ಯಭಾಗವಿರುವ ವಜ್ರಾಕಾರದ/ಕದಿರು ಆಕಾರದ ಮಚ್ಚೆಗಳು.",
        "Avoid excess urea; consult agriculture officer for timely blast fungicide.",
        "ಹೆಚ್ಚುವರಿ ಯೂರಿಯಾ ಬಳಸಬೇಡಿ; ಸಮಯೋಚಿತ ಬ್ಲಾಸ್ಟ್ ನಿಯಂತ್ರಣಕ್ಕೆ ಕೃಷಿ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "Use blast-resistant paddy varieties and avoid dense planting.",
        "ಬ್ಲಾಸ್ಟ್ ನಿರೋಧಕ ಭತ್ತದ ತಳಿಗಳನ್ನು ಬೆಳೆಸಿ ಮತ್ತು ಅತಿಯಾದ ದಟ್ಟ ನಾಟಿ ತಪ್ಪಿಸಿ.",
    ),
    (
        "rice_leaf_scald", "rice", "fungal",
        "Rice Leaf Scald", "ಭತ್ತದ ಎಲೆ ಸುಡುವಿಕೆ",
        "Fungal zonation bands forming along rice leaf tips and margins.",
        "ಎಲೆ ತುದಿ ಮತ್ತು ಅಂಚುಗಳಲ್ಲಿ ಸುಟ್ಟಂತಹ ಪಟ್ಟಿಗಳು.",
        "Alternating light tan and dark brown bands from leaf tips.",
        "ಎಲೆ ತುದಿಯಿಂದ ಪರ್ಯಾಯವಾಗಿ ಕಾಣಿಸುವ ತಿಳಿ ಮತ್ತು ಗಾಢ ಕಂದು ಬಣ್ಣದ ಪಟ್ಟಿಗಳು.",
        "Reduce excessive nitrogen and maintain good field aeration.",
        "ಹೆಚ್ಚುವರಿ ಸಾರಜನಕ ಗೊಬ್ಬರ ಕಡಿಮೆ ಮಾಡಿ ಮತ್ತು ಗದ್ದೆಯಲ್ಲಿ ಉತ್ತಮ ಗಾಳಿಯಾಡುವಿಕೆ ಕಾಪಾಡಿ.",
        "Use clean seed and balanced fertilizer doses.",
        "ಶುದ್ಧ ಬೀಜ ಮತ್ತು ಸಮತೋಲಿತ ರಸಗೊಬ್ಬರ ಪ್ರಮಾಣ ಬಳಸಿ.",
    ),
    (
        "rice_sheath_blight", "rice", "fungal",
        "Rice Sheath Blight", "ಭತ್ತದ ಕವಚ ಅಂಗಮಾರಿ",
        "Fungal lesions on lower leaf sheaths near the waterline spreading upward.",
        "ನೀರಿನ ಮಟ್ಟದ ಬಳಿ ಎಲೆ ಕವಚದಲ್ಲಿ ಬೂದು-ಹಸಿರು ಮಚ್ಚೆಗಳು.",
        "Oval greenish-gray lesions with brown margins on leaf sheaths.",
        "ಎಲೆ ಕವಚಗಳ ಮೇಲೆ ಕಂದು ಅಂಚಿನ ಅಂಡಾಕಾರದ ಹಸಿರು-ಬೂದು ಮಚ್ಚೆಗಳು.",
        "Drain excess water briefly and avoid over-dense transplanting; consult KVK if spreading.",
        "ಹೆಚ್ಚುವರಿ ನೀರನ್ನು ಸ್ವಲ್ಪ ಕಾಲ ಬಸಿದುಹಾಕಿ; ಹರಡುತ್ತಿದ್ದರೆ ಕೆವಿಕೆ ಸಲಹೆ ಪಡೆಯಿರಿ.",
        "Clear bund weeds, space hills properly, and avoid excess nitrogen.",
        "ಬದುಗಳ ಕಳೆ ಸ್ವಚ್ಛಗೊಳಿಸಿ, ಸರಿಯಾದ ಅಂತರದಲ್ಲಿ ನಾಟಿ ಮಾಡಿ ಮತ್ತು ಹೆಚ್ಚುವರಿ ಸಾರಜನಕ ತಪ್ಪಿಸಿ.",
    ),
    (
        "tomato_bacterial_spot", "tomato", "bacterial",
        "Tomato Bacterial Spot", "ಟೊಮೇಟೊ ಬ್ಯಾಕ್ಟೀರಿಯಾ ಚುಕ್ಕೆ",
        "Small dark water-soaked spots on leaves and scabby spots on fruits.",
        "ಎಲೆ ಮತ್ತು ಕಾಯಿಗಳ ಮೇಲೆ ಸಣ್ಣ ಕಪ್ಪು ಚುಕ್ಕೆಗಳು.",
        "Dark greasy spots (<3 mm) often surrounded by yellow halos.",
        "ಹಳದಿ ವಲಯದೊಂದಿಗೆ 3 ಮಿ.ಮೀ ಗಿಂತ ಸಣ್ಣದಾದ ಕಪ್ಪು ಜಿಡ್ಡಿನಂತಹ ಚುಕ್ಕೆಗಳು.",
        "Avoid working in wet foliage; consult officer for copper + bio-agent schedule.",
        "ಎಲೆಗಳು ಒದ್ದೆಯಾಗಿರುವಾಗ ಕೆಲಸ ಮಾಡಬೇಡಿ; ತಾಮ್ರ + ಜೈವಿಕ ನಿಯಂತ್ರಣಕ್ಕೆ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "Use disease-free transplants, drip/base watering, and crop rotation.",
        "ರೋಗಮುಕ್ತ ಸಸಿಗಳು, ಬುಡಕ್ಕೆ ನೀರಾವರಿ (ಡ್ರಿಪ್) ಮತ್ತು ಬೆಳೆ ಪರಿವರ್ತನೆ ಬಳಸಿ.",
    ),
    (
        "tomato_early_blight", "tomato", "fungal",
        "Tomato Early Blight", "ಟೊಮೇಟೊ ಆರಂಭಿಕ ಅಂಗಮಾರಿ",
        "Fungal leaf blight showing characteristic concentric target rings on older leaves.",
        "ಹಳೆಯ ಎಲೆಗಳ ಮೇಲೆ ವೃತ್ತಾಕಾರದ ಕಂದು ಮಚ್ಚೆಗಳು.",
        "Dark brown spots with concentric rings and surrounding leaf yellowing.",
        "ಹಳದಿ ಬಣ್ಣದಿಂದ ಸುತ್ತುವರಿದ ವೃತ್ತಾಕಾರದ ಉಂಗುರಗಳಿರುವ ಗಾಢ ಕಂದು ಮಚ್ಚೆಗಳು.",
        "Prune heavily infected lower leaves, irrigate at base, and consult KVK for registered fungicide.",
        "ತೀವ್ರ ಸೋಂಕಿತ ಕೆಳಗಿನ ಎಲೆಗಳನ್ನು ಕತ್ತರಿಸಿ, ಬುಡಕ್ಕೆ ನೀರು ಕೊಡಿ ಮತ್ತು ಶಿಫಾರಸು ಚಿಕಿತ್ಸೆಗೆ ಕೆವಿಕೆ ಸಂಪರ್ಕಿಸಿ.",
        "Mulch soil to prevent splash, stake plants for airflow, and rotate away from solanaceous crops.",
        "ಮಣ್ಣಿಗೆ ಹೊದಿಕೆ (ಮಲ್ಚ್) ಹಾಕಿ, ಗಿಡಗಳಿಗೆ ಆಧಾರ (ಸ್ಟೇಕಿಂಗ್) ನೀಡಿ ಮತ್ತು ಬೆಳೆ ಪರಿವರ್ತನೆ ಮಾಡಿ.",
    ),
    (
        "tomato_healthy", "tomato", "healthy",
        "Tomato Healthy", "ಟೊಮೇಟೊ ಆರೋಗ್ಯಕರ",
        "Tomato foliage appears healthy without blight, spots, or curling.",
        "ಟೊಮೇಟೊ ಎಲೆಗಳು ಆರೋಗ್ಯಕರವಾಗಿವೆ.",
        "Deep green, flat leaflets free of concentric spots or webbing.",
        "ಮಚ್ಚೆಗಳು ಅಥವಾ ಬಲೆಯಿಲ್ಲದೆ ಗಾಢ ಹಸಿರು, ಸಮತಟ್ಟಾದ ಆರೋಗ್ಯಕರ ಎಲೆಗಳು.",
        "Continue morning base watering and weekly leaf checks.",
        "ಬೆಳಗ್ಗೆ ಬುಡಕ್ಕೆ ನೀರು ಕೊಡುವುದು ಮತ್ತು ವಾರಕ್ಕೊಮ್ಮೆ ಎಲೆ ಪರಿಶೀಲನೆ ಮುಂದುವರಿಸಿ.",
        "Maintain stake support, balanced nutrients, and clean field borders.",
        "ಗಿಡದ ಆಧಾರ, ಸಮತೋಲಿತ ಪೋಷಕಾಂಶಗಳು ಮತ್ತು ಸ್ವಚ್ಛ ಹೊಲದ ಅಂಚುಗಳನ್ನು ಕಾಪಾಡಿ.",
    ),
    (
        "tomato_late_blight", "tomato", "oomycete",
        "Tomato Late Blight", "ಟೊಮೇಟೊ ತಡ ಅಂಗಮಾರಿ",
        "Fast-spreading oomycete blight favored by cool, wet weather.",
        "ತಂಪು ಮತ್ತು ತೇವ ವಾತಾವರಣದಲ್ಲಿ ವೇಗವಾಗಿ ಹರಡುವ ಅಂಗಮಾರಿ.",
        "Irregular dark water-soaked patches with white mold ring underneath in humid mornings.",
        "ತೇವ ಮುಂಜಾನೆಯಲ್ಲಿ ಎಲೆ ಕೆಳಗೆ ಬಿಳಿ ಬೂಷ್ಟಿನೊಂದಿಗೆ ಅಸಮ ಕಪ್ಪು ನೀರು ತುಂಬಿದ ಮಚ್ಚೆಗಳು.",
        "Act quickly: remove badly blighted leaves and consult KVK immediately for approved late-blight control.",
        "ತಕ್ಷಣ ಕ್ರಮ ಕೈಗೊಳ್ಳಿ: ತೀವ್ರ ಬಾಧಿತ ಎಲೆಗಳನ್ನು ತೆಗೆಯಿರಿ ಮತ್ತು ತಕ್ಷಣ ಕೆವಿಕೆ ಸಂಪರ್ಕಿಸಿ.",
        "Avoid overhead irrigation, space rows for rapid drying, and destroy cull piles.",
        "ಮೇಲಿನಿಂದ ನೀರು ಸಿಂಪಡಿಸಬೇಡಿ, ಎಲೆ ಬೇಗ ಒಣಗಲು ಸಾಲು ಅಂತರ ಕಾಪಾಡಿ ಮತ್ತು ಕೊಳೆತ ಗಿಡಗಳನ್ನು ನಾಶಪಡಿಸಿ.",
    ),
    (
        "tomato_leaf_curl_virus", "tomato", "viral",
        "Tomato Leaf Curl Virus", "ಟೊಮೇಟೊ ಎಲೆ ಮುದುಡುವ ವೈರಸ್",
        "Whitefly-transmitted virus causing upward curling, puckering, and stunting.",
        "ಬಿಳಿನೊಣದಿಂದ ಹರಡುವ ಎಲೆ ಮುದುಡುವ ವೈರಸ್ ರೋಗ.",
        "Upward cupping of leaves, yellow margins, and stunted flower/fruit set.",
        "ಎಲೆಗಳು ಮೇಲಕ್ಕೆ ಮುದುಡುವುದು, ಹಳದಿ ಅಂಚುಗಳು ಮತ್ತು ಹೂವು/ಕಾಯಿ ಬೆಳವಣಿಗೆ ಕುಂಠಿತ.",
        "Install yellow sticky traps for whiteflies and rogue early severely infected plants.",
        "ಬಿಳಿನೊಣ ನಿಯಂತ್ರಣಕ್ಕೆ ಹಳದಿ ಅಂಟು ಬಲೆಗಳನ್ನು ಅಳವಡಿಸಿ ಮತ್ತು ಆರಂಭಿಕ ತೀವ್ರ ಸೋಂಕಿತ ಗಿಡಗಳನ್ನು ಕಿತ್ತುಹಾಕಿ.",
        "Raise nurseries under 40-mesh insect net and control whiteflies early.",
        "40-ಮೆಶ್ ಕೀಟ ನಿರೋಧಕ ಬಲೆಯೊಳಗೆ ಸಸಿ ಬೆಳೆಸಿ ಮತ್ತು ಆರಂಭದಲ್ಲೇ ಬಿಳಿನೊಣ ನಿಯಂತ್ರಿಸಿ.",
    ),
    (
        "tomato_leaf_mold", "tomato", "fungal",
        "Tomato Leaf Mold", "ಟೊಮೇಟೊ ಎಲೆ ಬೂಷ್ಟು",
        "Fungal disease thriving in high humidity with olive-green mold under leaves.",
        "ಹೆಚ್ಚಿನ ತೇವಾಂಶದಲ್ಲಿ ಎಲೆ ಕೆಳಗೆ ಬೂದು-ಹಸಿರು ಬೂಷ್ಟು.",
        "Pale yellow spots on upper surface with velvety olive-green growth below.",
        "ಎಲೆಯ ಮೇಲ್ಭಾಗದಲ್ಲಿ ತಿಳಿ ಹಳದಿ ಮಚ್ಚೆಗಳು ಮತ್ತು ಕೆಳಭಾಗದಲ್ಲಿ ಆಲಿವ್-ಹಸಿರು ಮೃದು ಬೂಷ್ಟು.",
        "Improve ventilation/pruning and water at soil level early in the day.",
        "ಗಾಳಿಯಾಡುವಿಕೆ ಸುಧಾರಿಸಿ/ಹೆಚ್ಚುವರಿ ಎಲೆ ಕತ್ತರಿಸಿ ಮತ್ತು ಬೆಳಗ್ಗೆ ಮಣ್ಣಿನ ಮಟ್ಟದಲ್ಲಿ ನೀರು ನೀಡಿ.",
        "Avoid dense foliage crowding and sanitize greenhouse/polyhouse supports.",
        "ಎಲೆಗಳು ದಟ್ಟವಾಗದಂತೆ ನೋಡಿಕೊಳ್ಳಿ ಮತ್ತು ಪಾಲಿಹೌಸ್/ಕಂಬಗಳನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಿ.",
    ),
    (
        "tomato_mosaic_virus", "tomato", "viral",
        "Tomato Mosaic Virus", "ಟೊಮೇಟೊ ಮೊಸಾಯಿಕ್ ವೈರಸ್",
        "Mechanically transmitted virus causing mottled light/dark green leaves.",
        "ಎಲೆಗಳ ಮೇಲೆ ತಿಳಿ ಮತ್ತು ಗಾಢ ಹಸಿರು ಮಿಶ್ರ ಬಣ್ಣ.",
        "Light-dark green mosaic mottling and fern-like narrow leaflets.",
        "ತಿಳಿ ಮತ್ತು ಗಾಢ ಹಸಿರು ಮಿಶ್ರ ಮಚ್ಚೆ ಬಣ್ಣ ಮತ್ತು ಕಿರಿದಾದ ವಿರೂಪ ಎಲೆಗಳು.",
        "Wash hands/tools with soap or milk solution after touching infected plants; rogue infected seedlings.",
        "ಸೋಂಕಿತ ಗಿಡಗಳನ್ನು ಮುಟ್ಟಿದ ನಂತರ ಕೈ/ಉಪಕರಣಗಳನ್ನು ಸಾಬೂನು ಅಥವಾ ಹಾಲಿನ ದ್ರಾವಣದಿಂದ ತೊಳೆಯಿರಿ.",
        "Use certified virus-free seed and avoid tobacco contact before handling plants.",
        "ವೈರಸ್-ಮುಕ್ತ ಪ್ರಮಾಣೀಕೃತ ಬೀಜ ಬಳಸಿ ಮತ್ತು ಗಿಡ ಮುಟ್ಟುವ ಮುನ್ನ ತಂಬಾಕು ಸ್ಪರ್ಶ ತಪ್ಪಿಸಿ.",
    ),
    (
        "tomato_septoria_leaf_spot", "tomato", "fungal",
        "Tomato Septoria Leaf Spot", "ಟೊಮೇಟೊ ಸೆಪ್ಟೋರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ",
        "Fungal disease causing numerous small circular spots with gray centers on lower leaves.",
        "ಕೆಳಗಿನ ಎಲೆಗಳ ಮೇಲೆ ಬೂದು ಮಧ್ಯದ ಸಣ್ಣ ವೃತ್ತಾಕಾರದ ಚುಕ್ಕೆಗಳು.",
        "Many small (2–3 mm) circular spots with dark borders and tan-gray centers.",
        "ಕಪ್ಪು ಅಂಚು ಮತ್ತು ಬೂದು ಮಧ್ಯಭಾಗವಿರುವ ಅನೇಕ ಸಣ್ಣ (2–3 ಮಿ.ಮೀ) ವೃತ್ತಾಕಾರದ ಚುಕ್ಕೆಗಳು.",
        "Remove infected lower leaves, keep foliage dry, and consult KVK on preventive spray.",
        "ಸೋಂಕಿತ ಕೆಳಗಿನ ಎಲೆಗಳನ್ನು ತೆಗೆಯಿರಿ, ಎಲೆ ಒಣಗಿದಂತೆ ನೋಡಿಕೊಳ್ಳಿ ಮತ್ತು ತಡೆಗಟ್ಟುವ ಸಿಂಪಡಣೆಗೆ ಕೆವಿಕೆ ಸಂಪರ್ಕಿಸಿ.",
        "Mulch under plants, clean stakes between seasons, and rotate crops.",
        "ಗಿಡದ ಬುಡಕ್ಕೆ ಮಲ್ಚ್ ಹಾಕಿ, ಹಂಗಾಮಿನ ನಡುವೆ ಕೋಲುಗಳನ್ನು ಸ್ವಚ್ಛಗೊಳಿಸಿ ಮತ್ತು ಬೆಳೆ ಪರಿವರ್ತನೆ ಮಾಡಿ.",
    ),
    (
        "tomato_spider_mites", "tomato", "pest",
        "Tomato Spider Mites", "ಟೊಮೇಟೊ ಜೇಡ ಹುಳಗಳು",
        "Tiny sap-sucking mites multiplying in hot, dry weather.",
        "ಬಿಸಿ ಮತ್ತು ಒಣ ವಾತಾವರಣದಲ್ಲಿ ಹೆಚ್ಚಾಗುವ ಸೂಕ್ಷ್ಮ ಜೇಡ ಹುಳಗಳು.",
        "Fine yellow stippling on upper leaves and delicate webbing underneath.",
        "ಎಲೆ ಮೇಲ್ಭಾಗದಲ್ಲಿ ಸಣ್ಣ ಹಳದಿ ಚುಕ್ಕೆಗಳು ಮತ್ತು ಕೆಳಭಾಗದಲ್ಲಿ ಸೂಕ್ಷ್ಮ ಜೇಡ ಬಲೆ.",
        "Wash leaf undersides with water spray on small plots or consult officer for approved miticide.",
        "ಸಣ್ಣ ತೋಟದಲ್ಲಿ ಎಲೆ ಕೆಳಭಾಗವನ್ನು ನೀರಿನಿಂದ ತೊಳೆಯಿರಿ ಅಥವಾ ಅನುಮೋದಿತ ಹುಳನಾಶಕಕ್ಕೆ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "Avoid water stress during dry spells and preserve natural mite predators.",
        "ಒಣ ಹವೆಯಲ್ಲಿ ನೀರಿನ ಕೊರತೆಯಾಗದಂತೆ ನೋಡಿಕೊಳ್ಳಿ ಮತ್ತು ನೈಸರ್ಗಿಕ ಮಿತ್ರ ಕೀಟಗಳನ್ನು ರಕ್ಷಿಸಿ.",
    ),
    (
        "tomato_target_spot", "tomato", "fungal",
        "Tomato Target Spot", "ಟೊಮೇಟೊ ಗುರಿ ಚುಕ್ಕೆ ರೋಗ",
        "Fungal necrotic spots with concentric rings on leaves, stems, and fruit.",
        "ಎಲೆ ಮತ್ತು ಕಾಯಿಗಳ ಮೇಲೆ ವೃತ್ತಾಕಾರದ ಗುರಿ ಚುಕ್ಕೆಗಳು.",
        "Round brown lesions that enlarge with light-brown centers and yellow halos.",
        "ತಿಳಿ ಕಂದು ಮಧ್ಯಭಾಗ ಮತ್ತು ಹಳದಿ ಅಂಚಿನೊಂದಿಗೆ ಬೆಳೆಯುವ ದುಂಡಾದ ಕಂದು ಗುರಿ ಚುಕ್ಕೆಗಳು.",
        "Improve canopy airflow, avoid overhead watering, and consult KVK before spraying.",
        "ಗಿಡಗಳ ನಡುವೆ ಗಾಳಿಯಾಡುವಿಕೆ ಹೆಚ್ಚಿಸಿ, ಮೇಲಿನಿಂದ ನೀರು ಹಾಕಬೇಡಿ ಮತ್ತು ಸಿಂಪಡಣೆಗೆ ಮುನ್ನ ಕೆವಿಕೆ ಕೇಳಿ.",
        "Remove post-harvest debris and rotate with non-solanaceous crops.",
        "ಕೊಯ್ಲಿನ ನಂತರ ಬೆಳೆ ತ್ಯಾಜ್ಯವನ್ನು ತೆಗೆದುಹಾಕಿ ಮತ್ತು ಬೇರೆ ವರ್ಗದ ಬೆಳೆಗಳೊಂದಿಗೆ ಪರಿವರ್ತನೆ ಮಾಡಿ.",
    ),
]


class DuplicateEmailError(Exception):
    """Raised when registering an email address that already exists."""


def _database_url() -> str:
    return (os.environ.get("DATABASE_URL") or os.environ.get("POSTGRES_URL") or "").strip()


def is_postgres() -> bool:
    url = _database_url().lower()
    return url.startswith("postgres://") or url.startswith("postgresql://")


def sqlite_db_path() -> str:
    default_dir = "/tmp" if os.environ.get("VERCEL") else BASE
    return os.environ.get("AGRI_AI_DB", os.path.join(default_dir, "agri_ai.db"))


def _connect():
    """Open a DB connection for Supabase PostgreSQL or SQLite offline fallback."""
    if is_postgres():
        import psycopg
        from psycopg.rows import dict_row

        url = _database_url()
        if url.startswith("postgres://"):
            url = "postgresql://" + url[len("postgres://") :]
        return psycopg.connect(url, row_factory=dict_row), True

    conn = sqlite3.connect(sqlite_db_path())
    conn.row_factory = sqlite3.Row
    return conn, False


_INITIALIZED_DBS: set[str] = set()


def _db_cache_key() -> str:
    return f"pg:{_database_url()}" if is_postgres() else f"sqlite:{sqlite_db_path()}"


def init_db(*, force: bool = False) -> None:
    """Create schema tables and seed the 30-class disease knowledge base once per DB target."""
    cache_key = _db_cache_key()
    if not force and cache_key in _INITIALIZED_DBS:
        return
    conn, pg = _connect()
    try:
        pk = "SERIAL PRIMARY KEY" if pg else "INTEGER PRIMARY KEY"
        ts = "TIMESTAMP DEFAULT CURRENT_TIMESTAMP" if pg else "TEXT DEFAULT CURRENT_TIMESTAMP"
        float_col = "DOUBLE PRECISION" if pg else "REAL"
        p = "%s" if pg else "?"
        cur = conn.cursor()
        cur.execute(
            f"""CREATE TABLE IF NOT EXISTS users (
                id {pk},
                email TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                pw_hash TEXT NOT NULL,
                created {ts}
            )"""
        )
        cur.execute(
            """CREATE TABLE IF NOT EXISTS market_rates (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                data TEXT NOT NULL
            )"""
        )
        cur.execute(
            f"""CREATE TABLE IF NOT EXISTS scan_history (
                id {pk},
                user_id INTEGER NOT NULL,
                crop TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence {float_col} NOT NULL,
                image_url TEXT,
                created_at {ts}
            )"""
        )
        cur.execute(
            """CREATE TABLE IF NOT EXISTS disease_knowledge (
                label TEXT PRIMARY KEY,
                crop TEXT NOT NULL,
                cause_type TEXT NOT NULL DEFAULT 'fungal',
                disease_name TEXT NOT NULL,
                disease_kn TEXT NOT NULL,
                explanation_en TEXT NOT NULL,
                explanation_kn TEXT NOT NULL,
                symptoms TEXT NOT NULL,
                symptoms_kn TEXT NOT NULL DEFAULT '',
                treatment TEXT NOT NULL,
                treatment_kn TEXT NOT NULL DEFAULT '',
                prevention TEXT NOT NULL,
                prevention_kn TEXT NOT NULL DEFAULT ''
            )"""
        )
        # Migrate pre-existing databases lacking the extended bilingual/cause columns
        if pg:
            cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'disease_knowledge'"
            )
            existing_cols = {r["column_name"] for r in cur.fetchall()}
        else:
            cur.execute("PRAGMA table_info(disease_knowledge)")
            existing_cols = {r["name"] for r in cur.fetchall()}

        extra_cols = {
            "cause_type": "TEXT NOT NULL DEFAULT 'fungal'",
            "symptoms_kn": "TEXT NOT NULL DEFAULT ''",
            "treatment_kn": "TEXT NOT NULL DEFAULT ''",
            "prevention_kn": "TEXT NOT NULL DEFAULT ''",
        }
        for col_name, col_def in extra_cols.items():
            if col_name not in existing_cols:
                cur.execute(f"ALTER TABLE disease_knowledge ADD COLUMN {col_name} {col_def}")

        placeholders = ", ".join([p] * 13)
        cur.executemany(
            f"INSERT INTO disease_knowledge (label, crop, cause_type, disease_name, disease_kn, "
            f"explanation_en, explanation_kn, symptoms, symptoms_kn, "
            f"treatment, treatment_kn, prevention, prevention_kn) "
            f"VALUES ({placeholders}) "
            f"ON CONFLICT (label) DO UPDATE SET "
            f"crop = EXCLUDED.crop, "
            f"cause_type = EXCLUDED.cause_type, "
            f"disease_name = EXCLUDED.disease_name, "
            f"disease_kn = EXCLUDED.disease_kn, "
            f"explanation_en = EXCLUDED.explanation_en, "
            f"explanation_kn = EXCLUDED.explanation_kn, "
            f"symptoms = EXCLUDED.symptoms, "
            f"symptoms_kn = EXCLUDED.symptoms_kn, "
            f"treatment = EXCLUDED.treatment, "
            f"treatment_kn = EXCLUDED.treatment_kn, "
            f"prevention = EXCLUDED.prevention, "
            f"prevention_kn = EXCLUDED.prevention_kn",
            SEED_KNOWLEDGE,
        )
        conn.commit()
        _INITIALIZED_DBS.add(cache_key)
    finally:
        conn.close()


def create_user(email: str, name: str, password: str) -> dict[str, Any]:
    """Register a new user and return their public record."""
    init_db()
    clean_email = email.strip().lower()
    clean_name = name.strip()
    pw_hash = generate_password_hash(password)
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        if pg:
            try:
                cur.execute(
                    "INSERT INTO users (email, name, pw_hash) VALUES (%s, %s, %s) RETURNING id",
                    (clean_email, clean_name, pw_hash),
                )
                uid = cur.fetchone()["id"]
                conn.commit()
            except Exception as exc:
                conn.rollback()
                if "unique" in str(exc).lower() or getattr(exc, "sqlstate", None) == "23505":
                    raise DuplicateEmailError(clean_email) from exc
                raise
        else:
            try:
                cur.execute(
                    "INSERT INTO users (email, name, pw_hash) VALUES (?, ?, ?)",
                    (clean_email, clean_name, pw_hash),
                )
                conn.commit()
                uid = cur.lastrowid
            except sqlite3.IntegrityError as exc:
                raise DuplicateEmailError(clean_email) from exc
        return {"id": uid, "email": clean_email, "name": clean_name}
    finally:
        conn.close()


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    """Verify credentials using constant-work hashing when user is missing."""
    init_db()
    clean_email = email.strip().lower()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        cur.execute(f"SELECT id, email, name, pw_hash FROM users WHERE email = {p}", (clean_email,))
        row = cur.fetchone()
    finally:
        conn.close()

    if row is None:
        check_password_hash(DUMMY_HASH, password)
        return None
    if not check_password_hash(row["pw_hash"], password):
        return None
    return {"id": row["id"], "email": row["email"], "name": row["name"]}


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    """Fetch a user's public profile by ID."""
    init_db()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        cur.execute(f"SELECT id, email, name FROM users WHERE id = {p}", (user_id,))
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def update_user_name(user_id: int, name: str) -> None:
    """Update a user's display name."""
    init_db()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        cur.execute(f"UPDATE users SET name = {p} WHERE id = {p}", (name.strip(), user_id))
        conn.commit()
    finally:
        conn.close()


def update_user_password(user_id: int, current_password: str, new_password: str) -> bool:
    """Verify current_password and update password hash."""
    init_db()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        cur.execute(f"SELECT pw_hash FROM users WHERE id = {p}", (user_id,))
        row = cur.fetchone()
        if not row or not check_password_hash(row["pw_hash"], current_password):
            return False
        new_hash = generate_password_hash(new_password)
        cur.execute(f"UPDATE users SET pw_hash = {p} WHERE id = {p}", (new_hash, user_id))
        conn.commit()
        return True
    finally:
        conn.close()


def get_disease_knowledge(label: str) -> dict[str, Any] | None:
    """Fetch disease explanation, symptoms, treatment, and prevention from Supabase or SQLite."""
    init_db()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        cur.execute(f"SELECT * FROM disease_knowledge WHERE label = {p}", (label,))
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_disease_knowledge(crop: str | None = None) -> list[dict[str, Any]]:
    """List knowledge base records, optionally filtered by crop."""
    init_db()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        p = "%s" if pg else "?"
        if crop:
            cur.execute(f"SELECT * FROM disease_knowledge WHERE crop = {p} ORDER BY label", (crop,))
        else:
            cur.execute("SELECT * FROM disease_knowledge ORDER BY crop, label")
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def get_market_rates_record() -> dict[str, Any] | None:
    """Read stored shared market rates JSON or return None."""
    init_db()
    conn, _ = _connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT data FROM market_rates WHERE id = 1")
        row = cur.fetchone()
        if not row:
            return None
        try:
            data = json.loads(row["data"])
            return data if isinstance(data, dict) else None
        except (TypeError, ValueError):
            return None
    finally:
        conn.close()


def save_market_rates_record(data: dict[str, Any]) -> None:
    """Upsert shared market rates JSON."""
    init_db()
    payload = json.dumps(data)
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        if pg:
            cur.execute(
                "INSERT INTO market_rates (id, data) VALUES (1, %s) "
                "ON CONFLICT (id) DO UPDATE SET data = EXCLUDED.data",
                (payload,),
            )
        else:
            cur.execute("INSERT OR REPLACE INTO market_rates (id, data) VALUES (1, ?)", (payload,))
        conn.commit()
    finally:
        conn.close()


def reset_market_rates_record() -> None:
    """Delete shared market rates override."""
    init_db()
    conn, _ = _connect()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM market_rates WHERE id = 1")
        conn.commit()
    finally:
        conn.close()


def save_scan_record(
    user_id: int,
    *,
    crop: str,
    label: str,
    confidence: float,
    image_url: str | None = None,
) -> int:
    """Persist a crop scan record and return its ID."""
    init_db()
    conn, pg = _connect()
    try:
        cur = conn.cursor()
        if pg:
            cur.execute(
                "INSERT INTO scan_history (user_id, crop, label, confidence, image_url) "
                "VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (user_id, crop, label, float(confidence), image_url),
            )
            scan_id = cur.fetchone()["id"]
        else:
            cur.execute(
                "INSERT INTO scan_history (user_id, crop, label, confidence, image_url) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, crop, label, float(confidence), image_url),
            )
            scan_id = cur.lastrowid
        conn.commit()
        return int(scan_id)
    finally:
        conn.close()


def list_user_scans(user_id: int, limit: int = 12) -> list[dict[str, Any]]:
    """Return recent persisted scans for a user, newest first."""
    init_db()
    conn, pg = _connect()
    p = "%s" if pg else "?"
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT id, crop, label, confidence, image_url, created_at "
            f"FROM scan_history WHERE user_id = {p} ORDER BY id DESC LIMIT {p}",
            (user_id, int(limit)),
        )
        rows = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()
    for item in rows:
        created = item.get("created_at")
        item["date"] = str(created)[:10] if created else date.today().isoformat()
    return rows


def upload_scan_image(photo_bytes: bytes, content_type: str = "image/jpeg") -> str | None:
    """Upload a leaf scan image to Supabase Storage if configured; return public URL or None."""
    base_url = (os.environ.get("SUPABASE_URL") or "").strip().rstrip("/")
    service_key = (os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    bucket = (os.environ.get("SUPABASE_BUCKET") or "crop-scans").strip()
    if not base_url or not service_key:
        return None

    ext = "png" if "png" in content_type.lower() else "jpg"
    object_path = f"scans/{date.today().isoformat()}/{uuid.uuid4().hex}.{ext}"
    upload_url = f"{base_url}/storage/v1/object/{bucket}/{object_path}"
    req = urllib.request.Request(
        upload_url,
        data=photo_bytes,
        method="POST",
        headers={
            "Authorization": f"Bearer {service_key}",
            "apikey": service_key,
            "Content-Type": content_type,
            "x-upsert": "true",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            if 200 <= resp.status < 300:
                return f"{base_url}/storage/v1/object/public/{bucket}/{object_path}"
    except (urllib.error.URLError, TimeoutError):
        return None
    return None


@functools.lru_cache(maxsize=1)
def load_crop_labels() -> list[str]:
    """Load ordered 30 disease labels."""
    with open(os.path.join(BASE, "cropguard_labels.json"), encoding="utf-8") as f:
        labels = json.load(f)
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
        raise RuntimeError("cropguard_labels.json must be a non-empty JSON list of class names.")
    return labels


@functools.lru_cache(maxsize=1)
def load_crop_model_and_labels():
    """Load the custom-trained TensorFlow/Keras CNN model and ordered class labels."""
    model_path = os.path.join(BASE, "cropguard_full.keras")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            "Custom model 'cropguard_full.keras' not found. "
            "Download your trained model from Colab into the 'agri ai' folder."
        )
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = tf.keras.models.load_model(model_path)
    labels = load_crop_labels()
    try:
        output_count = int(model.output_shape[-1])
    except Exception:
        output_count = len(labels)
    if output_count != len(labels):
        raise RuntimeError(f"Model outputs {output_count} classes but labels file has {len(labels)} entries.")
    return model, labels


_GRAD_MODELS: dict[int, Any] = {}

_CAUSE_PROFILE = {
    "healthy": (
        "Healthy tissue — no active pathogen pattern detected.",
        "ಆರೋಗ್ಯಕರ ಎಲೆ — ಯಾವುದೇ ಸಕ್ರಿಯ ರೋಗ ಲಕ್ಷಣ ಕಂಡುಬಂದಿಲ್ಲ.",
    ),
    "fungal": (
        "Fungal pathogen — spreads faster in humid, crowded foliage or wet leaf surfaces.",
        "ಶಿಲೀಂಧ್ರ ಸೋಂಕು — ತೇವಾಂಶ, ದಟ್ಟ ಬೆಳೆ ಮತ್ತು ಒದ್ದೆ ಎಲೆಗಳಲ್ಲಿ ವೇಗವಾಗಿ ಹರಡುತ್ತದೆ.",
    ),
    "oomycete": (
        "Water-mold (oomycete) — multiplies rapidly during cool, wet weather and monsoon rains.",
        "ತೇವ-ಶಿಲೀಂಧ್ರ (ಓಮೈಸೀಟ್) — ತಂಪು, ಮಳೆ ಮತ್ತು ಹೆಚ್ಚಿನ ತೇವಾಂಶದಲ್ಲಿ ಅತಿ ವೇಗವಾಗಿ ಹರಡುತ್ತದೆ.",
    ),
    "bacterial": (
        "Bacterial infection — spreads through rain splash, overhead irrigation, and wet-leaf handling.",
        "ಬ್ಯಾಕ್ಟೀರಿಯಾ ಸೋಂಕು — ಮಳೆ ಹನಿ ಚಿಮ್ಮುವಿಕೆ, ಮೇಲ್ಭಾಗದ ನೀರಾವರಿ ಮತ್ತು ಒದ್ದೆ ಎಲೆಗಳ ಸ್ಪರ್ಶದಿಂದ ಹರಡುತ್ತದೆ.",
    ),
    "viral": (
        "Viral disease — spreads via sap-sucking insects (whiteflies/aphids) or contaminated tools; chemical sprays cannot cure infected plants.",
        "ವೈರಸ್ ರೋಗ — ಬಿಳಿನೊಣ/ಹೇನುಗಳ ಮೂಲಕ ಅಥವಾ ಉಪಕರಣಗಳಿಂದ ಹರಡುತ್ತದೆ; ರಾಸಾಯನಿಕ ಸಿಂಪಡಣೆಯಿಂದ ವೈರಸ್ ಗುಣವಾಗುವುದಿಲ್ಲ.",
    ),
    "pest": (
        "Pest / mite damage — commonly builds up during warm, dry spells or bark injury.",
        "ಕೀಟ / ಹುಳ ಹಾನಿ — ಬಿಸಿ, ಒಣ ಹವಾಮಾನ ಅಥವಾ ಕಾಂಡದ ಗಾಯಗಳಲ್ಲಿ ಹೆಚ್ಚಾಗಿ ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತದೆ.",
    ),
    "abiotic_or_complex": (
        "Complex / nutritional stress — linked to soil pH, drainage, micronutrient gaps, or root stress.",
        "ಸಂಕೀರ್ಣ / ಪೋಷಕಾಂಶ ಒತ್ತಡ — ಮಣ್ಣಿನ ರಸಸಾರ, ನೀರು ಬಸಿದುಹೋಗುವಿಕೆ ಅಥವಾ ಸೂಕ್ಷ್ಮ ಪೋಷಕಾಂಶ ಕೊರತೆಯಿಂದ ಉಂಟಾಗಬಹುದು.",
    ),
}

_REGION_LABELS = {
    "center": ("center of the leaf", "ಎಲೆಯ ಮಧ್ಯಭಾಗದಲ್ಲಿ"),
    "upper-left": ("upper-left area", "ಮೇಲಿನ ಎಡ ಭಾಗದಲ್ಲಿ"),
    "upper-right": ("upper-right area", "ಮೇಲಿನ ಬಲ ಭಾಗದಲ್ಲಿ"),
    "lower-left": ("lower-left area", "ಕೆಳಗಿನ ಎಡ ಭಾಗದಲ್ಲಿ"),
    "lower-right": ("lower-right area", "ಕೆಳಗಿನ ಬಲ ಭಾಗದಲ್ಲಿ"),
    "spread": ("across multiple areas of the leaf", "ಎಲೆಯ ಹಲವು ಭಾಗಗಳಲ್ಲಿ"),
}

_ERROR_COPY = {
    "too_large": (
        "Choose an image smaller than 5 MB.",
        "5 MB ಗಿಂತ ಕಡಿಮೆ ಗಾತ್ರದ ಚಿತ್ರವನ್ನು ಆಯ್ಕೆಮಾಡಿ.",
    ),
    "invalid_image": (
        "That file is not a valid image.",
        "ಆಯ್ಕೆಮಾಡಿದ ಫೈಲ್ ಮಾನ್ಯವಾದ ಚಿತ್ರವಲ್ಲ.",
    ),
    "analyze_failed": (
        "The server could not analyze this photo. Please try again later.",
        "ಸರ್ವರ್ ಈ ಚಿತ್ರವನ್ನು ವಿಶ್ಲೇಷಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ನಂತರ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
    ),
    "shape_mismatch": (
        "The model output does not match the configured disease labels.",
        "ಮಾದರಿಯ ಫಲಿತಾಂಶವು ರೋಗದ ಪಟ್ಟಿಗೆ ಹೊಂದಿಕೆಯಾಗುತ್ತಿಲ್ಲ.",
    ),
    "no_crop_labels": (
        "No disease labels are configured for this crop.",
        "ಈ ಬೆಳೆಗೆ ಯಾವುದೇ ರೋಗದ ವರ್ಗಗಳನ್ನು ಹೊಂದಿಸಲಾಗಿಲ್ಲ.",
    ),
    "crop_unidentified": (
        "The supported crop could not be identified clearly. Try a close, well-lit photo of a tomato, rice, maize, arecanut, or ragi leaf.",
        "ಬೆಳೆಯನ್ನು ಸ್ಪಷ್ಟವಾಗಿ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ಟೊಮೇಟೊ, ಭತ್ತ, ಮೆಕ್ಕೆಜೋಳ, ಅಡಿಕೆ ಅಥವಾ ರಾಗಿ ಎಲೆಯ ಹತ್ತಿರದ, ಬೆಳಕಿರುವ ಚಿತ್ರ ತೆಗೆಯಿರಿ.",
    ),
}


def _err_msg(key: str, lang: str = "en") -> str:
    en, kn = _ERROR_COPY[key]
    return kn if lang == "kn" else en


def validate_photo_bytes(photo_bytes: bytes, lang: str = "en") -> tuple[Image.Image | None, str | None]:
    """Verify image payload size and format and return an RGB PIL image."""
    if len(photo_bytes) > 5 * 1024 * 1024:
        return None, _err_msg("too_large", lang)
    try:
        Image.open(io.BytesIO(photo_bytes)).verify()
        image = Image.open(io.BytesIO(photo_bytes)).convert("RGB")
        return image, None
    except Exception:
        return None, _err_msg("invalid_image", lang)


def _get_gradcam_model(model):
    """Build and cache a sub-model outputting (last_4d_conv_activation, predictions)."""
    key = id(model)
    if key in _GRAD_MODELS:
        return _GRAD_MODELS[key]

    if not hasattr(model, "layers") or not hasattr(model, "inputs"):
        return None

    target_layer = None
    for layer in reversed(model.layers):
        cls_name = layer.__class__.__name__.lower()
        if any(tok in cls_name for tok in ("activation", "conv2d", "batchnorm")):
            try:
                shape = layer.output.shape
            except Exception:
                shape = getattr(layer, "output_shape", None)
            if shape is not None and len(shape) == 4:
                target_layer = layer
                break
    if target_layer is None:
        return None

    import tensorflow as tf

    out_tensor = model.outputs[0] if getattr(model, "outputs", None) else model.output
    grad_model = tf.keras.Model(inputs=model.inputs, outputs=[target_layer.output, out_tensor])
    _GRAD_MODELS[key] = grad_model
    return grad_model


def _describe_cam_region(heatmap: np.ndarray) -> str:
    """Summarize where the Grad-CAM activation is concentrated."""
    hot = heatmap >= 0.45
    coverage = float(np.mean(hot))
    if coverage >= 0.45:
        return "spread"
    ys, xs = np.where(heatmap >= np.maximum(0.5, float(np.max(heatmap)) * 0.7))
    if len(ys) == 0:
        return "center"
    cy = float(np.mean(ys)) / heatmap.shape[0]
    cx = float(np.mean(xs)) / heatmap.shape[1]
    if 0.34 <= cy <= 0.66 and 0.34 <= cx <= 0.66:
        return "center"
    vert = "upper" if cy < 0.5 else "lower"
    horiz = "left" if cx < 0.5 else "right"
    return f"{vert}-{horiz}"


def compute_gradcam_overlay(model, x: np.ndarray, image: Image.Image, class_idx: int) -> dict[str, Any] | None:
    """Compute a local Grad-CAM heatmap overlay PNG data URL and region metadata."""
    try:
        grad_model = _get_gradcam_model(model)
        if grad_model is None:
            return None
        import tensorflow as tf

        x_tensor = tf.convert_to_tensor(x, dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(x_tensor, training=False)
            predictions = tf.cast(predictions, tf.float32)
            loss = tf.math.log(tf.maximum(predictions[:, int(class_idx)], 1e-7))
        grads = tape.gradient(loss, conv_outputs)
        if grads is None:
            return None
        conv_outputs_f32 = tf.cast(conv_outputs, tf.float32)
        grads_f32 = tf.cast(grads, tf.float32)
        pooled_grads = tf.reduce_mean(grads_f32, axis=(0, 1, 2))
        conv_map = conv_outputs_f32[0]
        heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
        heatmap = tf.nn.relu(heatmap).numpy()
        max_val = float(np.max(heatmap))
        if max_val <= 1e-8 or not np.isfinite(max_val):
            # Fallback for low-probability crop-locked classes where pooled weights turn net-negative
            heatmap = tf.reduce_sum(conv_map * tf.nn.relu(grads_f32[0]), axis=-1).numpy()
            max_val = float(np.max(heatmap))
        if max_val <= 1e-8 or not np.isfinite(max_val):
            heatmap = tf.reduce_sum(tf.abs(conv_map * grads_f32[0]), axis=-1).numpy()
            max_val = float(np.max(heatmap))
        if max_val <= 1e-8 or not np.isfinite(max_val):
            return None
        heatmap = heatmap / max_val

        region = _describe_cam_region(heatmap)
        focus_pct = round(float(np.mean(heatmap >= 0.45)) * 100.0, 1)

        heat_img = Image.fromarray(np.uint8(np.clip(heatmap, 0.0, 1.0) * 255), mode="L").resize(
            (IMG, IMG), Image.Resampling.BILINEAR
        )
        heat_arr = np.asarray(heat_img, dtype=np.float32) / 255.0

        # Yellow -> Orange -> Red heatmap blended only over salient regions (> 0.25)
        r_ch = np.full((IMG, IMG), 255.0, dtype=np.float32)
        g_ch = np.clip(255.0 * (1.0 - np.maximum(0.0, heat_arr - 0.35) / 0.65), 25.0, 240.0)
        b_ch = np.full((IMG, IMG), 20.0, dtype=np.float32)
        heat_rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)

        alpha = np.clip((heat_arr - 0.22) / 0.78, 0.0, 1.0) * 0.62
        alpha = alpha[:, :, None]

        base_rgb = np.asarray(image.resize((IMG, IMG), Image.Resampling.BILINEAR), dtype=np.float32)
        blended = np.clip(base_rgb * (1.0 - alpha) + heat_rgb * alpha, 0, 255).astype(np.uint8)
        out_img = Image.fromarray(blended, mode="RGB")
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return {
            "gradcam_url": f"data:image/png;base64,{encoded}",
            "focus_region": region,
            "focus_coverage_pct": focus_pct,
        }
    except Exception:
        return None


def analyze_leaf_visuals(image: Image.Image, predicted_label: str = "") -> dict[str, Any]:
    """Estimate visible green, yellowing, and lesion/spot ratios using pure NumPy."""
    arr = np.asarray(image.resize((IMG, IMG)), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    brightness = (r + g + b) / 3.0

    # Filter out washed-out white background or near-black shadow where possible
    fg = (brightness > 22.0) & (brightness < 245.0)
    if int(np.sum(fg)) < int(0.15 * arr.shape[0] * arr.shape[1]):
        fg = np.ones_like(brightness, dtype=bool)

    exg = 2.0 * g - r - b
    healthy_green = fg & (exg > 18.0) & (g >= r) & (g > b * 1.08)
    yellowing = fg & (~healthy_green) & (r > 105.0) & (g > 95.0) & (b < g * 0.82) & (np.abs(r - g) < 55.0)
    necrotic_spot = fg & (~healthy_green) & (~yellowing) & (
        ((r >= b) & (brightness < 135.0) & (exg < 10.0))
        | ((r > g * 1.12) & (r > b * 1.18))
    )

    fg_count = max(1, int(np.sum(fg)))
    green_pct = round(float(np.sum(healthy_green)) / fg_count * 100.0, 1)
    yellow_pct = round(float(np.sum(yellowing)) / fg_count * 100.0, 1)
    spot_pct = round(float(np.sum(necrotic_spot)) / fg_count * 100.0, 1)
    affected_pct = round(min(100.0, yellow_pct + spot_pct), 1)

    is_healthy = predicted_label.endswith("_healthy") or "_healthy_" in predicted_label
    if is_healthy:
        severity = "healthy"
    elif affected_pct < 12.0:
        severity = "mild"
    elif affected_pct < 30.0:
        severity = "moderate"
    else:
        severity = "severe"

    return {
        "healthy_green_pct": green_pct,
        "yellowing_pct": yellow_pct,
        "lesion_spot_pct": spot_pct,
        "affected_pct": affected_pct,
        "severity": severity,
    }


def _severity_label(severity: str, lang: str) -> str:
    table = {
        "healthy": ("Healthy foliage", "ಆರೋಗ್ಯಕರ ಎಲೆ"),
        "mild": ("Mild visible stress", "ಸೌಮ್ಯ ಪ್ರಮಾಣದ ಲಕ್ಷಣ"),
        "moderate": ("Moderate spread", "ಮಧ್ಯಮ ಪ್ರಮಾಣದ ಹರಡುವಿಕೆ"),
        "severe": ("High visible stress", "ತೀವ್ರ ಪ್ರಮಾಣದ ಲಕ್ಷಣ"),
    }
    en, kn = table.get(severity, table["moderate"])
    return kn if lang == "kn" else en


def build_local_explanation(
    *,
    label: str,
    confidence: float,
    results: list[dict[str, Any]],
    visual_analysis: dict[str, Any] | None,
    gradcam_meta: dict[str, Any] | None,
    kb: dict[str, Any] | None,
    language: str = "en",
    crop_confidence: float | None = None,
) -> dict[str, Any]:
    """Generate a structured, zero-API explanation in English or Kannada."""
    lang = "kn" if language == "kn" else "en"
    kb = kb or get_disease_knowledge(label) or {}
    cause_type = kb.get("cause_type") or ("healthy" if "healthy" in label else "fungal")
    cause_en, cause_kn = _CAUSE_PROFILE.get(cause_type, _CAUSE_PROFILE["fungal"])

    vis = visual_analysis or {}
    severity = vis.get("severity", "healthy" if cause_type == "healthy" else "moderate")
    sev_text = _severity_label(severity, lang)
    pct = round(confidence * 100)

    # Differential diagnosis against runner-up
    runner_up = results[1] if len(results) > 1 else None
    diff_text = ""
    if runner_up and (confidence - float(runner_up["confidence"]) < 0.22 or confidence < 0.75):
        alt_kb = get_disease_knowledge(runner_up["label"]) or {}
        alt_pct = round(float(runner_up["confidence"]) * 100)
        if lang == "kn":
            alt_name = alt_kb.get("disease_kn") or runner_up["label"]
            alt_sym = alt_kb.get("symptoms_kn") or alt_kb.get("symptoms") or ""
            top_sym = kb.get("symptoms_kn") or kb.get("symptoms") or ""
            diff_text = (
                f"ಹತ್ತಿರದ ಪರ್ಯಾಯ ({alt_name}, {alt_pct}%) ನೊಂದಿಗೆ ಹೋಲಿಕೆ: "
                f"ಗುರುತಿಸಿದ ರೋಗದ ಲಕ್ಷಣ ({top_sym}) ಹಾಗೂ ಪರ್ಯಾಯದ ಲಕ್ಷಣ ({alt_sym}) ಅನ್ನು ಗಮನಿಸಿ."
            )
        else:
            alt_name = alt_kb.get("disease_name") or runner_up["label"]
            alt_sym = alt_kb.get("symptoms") or ""
            top_sym = kb.get("symptoms") or ""
            diff_text = (
                f"Close alternative check ({alt_name}, {alt_pct}%): "
                f"compare '{top_sym}' against '{alt_sym}' on nearby leaves."
            )

    region_key = (gradcam_meta or {}).get("focus_region")
    region_en, region_kn = _REGION_LABELS.get(region_key or "center", _REGION_LABELS["center"])

    if lang == "kn":
        name = kb.get("disease_kn") or label
        alt_title = kb.get("disease_name") or ""
        conf_note = (
            "ಹೆಚ್ಚಿನ ಹೊಂದಾಣಿಕೆ" if pct >= 80 else "ಮಧ್ಯಮ ಹೊಂದಾಣಿಕೆ" if pct >= 55 else "ಕಡಿಮೆ ಹೊಂದಾಣಿಕೆ — ಮತ್ತೊಂದು ಹತ್ತಿರದ ಚಿತ್ರ ತೆಗೆದು ದೃಢಪಡಿಸಿ"
        )
        visual_parts = []
        if gradcam_meta:
            visual_parts.append(f"AI ಗಮನ ನಕ್ಷೆ (Grad-CAM): ಮಾದರಿಯು ಮುಖ್ಯವಾಗಿ {region_kn} ಗಮನಿಸಿದೆ.")
        if vis:
            visual_parts.append(
                f"ಚಿತ್ರದ ಬಣ್ಣ ವಿಶ್ಲೇಷಣೆ: ಹಸಿರು ಭಾಗ {vis.get('healthy_green_pct', 0)}%, "
                f"ಹಳದಿ/ಒತ್ತಡ {vis.get('yellowing_pct', 0)}%, ಮಚ್ಚೆ/ಕಪ್ಪು ಭಾಗ {vis.get('lesion_spot_pct', 0)}% ({sev_text})."
            )
        if crop_confidence is not None and crop_confidence < 0.25:
            visual_parts.append("ಗಮನಿಸಿ: ಆಯ್ಕೆಮಾಡಿದ ಬೆಳೆಯ ಚಿತ್ರಗಳೊಂದಿಗೆ ಹೊಂದಾಣಿಕೆ ಕಡಿಮೆ ಇದೆ; ಎಲೆಯ ಹತ್ತಿರದ, ಬೆಳಕಿರುವ ಚಿತ್ರ ಬಳಸಿ.")

        symptoms = kb.get("symptoms_kn") or kb.get("symptoms") or ""
        treatment = kb.get("treatment_kn") or kb.get("treatment") or ""
        prevention = kb.get("prevention_kn") or kb.get("prevention") or ""
        summary = f"{name} ({alt_title}) — {pct}% ({conf_note}). {kb.get('explanation_kn', '')}"
        lines = [
            summary,
            f"ತೀವ್ರತೆ ಮತ್ತು ದೃಶ್ಯ ಕಾರಣ: {' '.join(visual_parts)}" if visual_parts else f"ತೀವ್ರತೆ: {sev_text}",
            f"ಹರಡುವಿಕೆ ಸ್ವಭಾವ: {cause_kn}",
        ]
        if diff_text:
            lines.append(diff_text)
        lines.extend([
            f"ಲಕ್ಷಣಗಳು: {symptoms}",
            f"ಚಿಕಿತ್ಸೆ / ಮುಂದಿನ ಕ್ರಮ: {treatment}",
            f"ತಡೆಗಟ್ಟುವಿಕೆ: {prevention}",
            "ಸೂಚನೆ: ಇದು AI ಪ್ರಾಥಮಿಕ ಪರಿಶೀಲನೆ ಮಾತ್ರ. ರಾಸಾಯನಿಕ ಸಿಂಪಡಣೆಗೂ ಮೊದಲು ಸ್ಥಳೀಯ ಕೃಷಿ ಅಧಿಕಾರಿ/ಕೆವಿಕೆ ಸಲಹೆ ಪಡೆಯಿರಿ.",
        ])
    else:
        name = kb.get("disease_name") or label
        conf_note = (
            "high confidence" if pct >= 80 else "moderate confidence" if pct >= 55 else "low confidence — verify with a clearer close-up photo"
        )
        visual_parts = []
        if gradcam_meta:
            visual_parts.append(f"AI focus map (Grad-CAM) concentrated on the {region_en}.")
        if vis:
            visual_parts.append(
                f"Leaf color profile: {vis.get('healthy_green_pct', 0)}% green tissue, "
                f"{vis.get('yellowing_pct', 0)}% yellowing, {vis.get('lesion_spot_pct', 0)}% dark/spotted area ({sev_text})."
            )
        if crop_confidence is not None and crop_confidence < 0.25:
            visual_parts.append("Note: low visual match to the selected crop; retake with one clear, well-lit leaf.")

        symptoms = kb.get("symptoms", "")
        treatment = kb.get("treatment", "")
        prevention = kb.get("prevention", "")
        summary = f"{name} — {pct}% ({conf_note}). {kb.get('explanation_en', '')}"
        lines = [
            summary,
            f"Visual Evidence: {' '.join(visual_parts)}" if visual_parts else f"Severity: {sev_text}",
            f"Spread Profile: {cause_en}",
        ]
        if diff_text:
            lines.append(diff_text)
        lines.extend([
            f"Symptoms: {symptoms}",
            f"Treatment: {treatment}",
            f"Prevention: {prevention}",
            "Note: AI screening only — confirm with your local KVK or agriculture officer before spraying.",
        ])

    return {
        "language": lang,
        "text": "\n\n".join(lines),
        "sections": {
            "summary": summary,
            "severity": sev_text,
            "severity_key": severity,
            "visual_evidence": " ".join(visual_parts),
            "spread_profile": cause_kn if lang == "kn" else cause_en,
            "differential": diff_text,
            "symptoms": symptoms,
            "treatment": treatment,
            "prevention": prevention,
        },
    }


def run_crop_model(photo_bytes: bytes, selected_crop: str = "auto", lang: str = "en") -> dict[str, Any]:
    """Validate an image and run the custom CNN crop + disease prediction with local explainability."""
    lang = "kn" if lang == "kn" else "en"
    image, img_err = validate_photo_bytes(photo_bytes, lang=lang)
    if img_err or image is None:
        return {"error": img_err or _err_msg("invalid_image", lang)}

    try:
        model, labels = load_crop_model_and_labels()
    except FileNotFoundError as exc:
        return {"error": str(exc), "stage": "model_missing"}

    x = np.expand_dims(np.asarray(image.resize((IMG, IMG)), dtype=np.float32), 0)
    try:
        probs = np.asarray(model(x, training=False)[0], dtype=np.float64)
    except Exception:
        return {"error": _err_msg("analyze_failed", lang)}
    if probs.ndim != 1 or len(probs) != len(labels) or not np.all(np.isfinite(probs)):
        return {"error": _err_msg("shape_mismatch", lang)}

    crop_scores = {
        key: float(sum(probs[i] for i, label in enumerate(labels) if label.startswith(key + "_")))
        for key in CROP_NAMES
    }

    note = None
    if selected_crop and selected_crop != "auto":
        detected_crop = selected_crop
        crop_confidence = crop_scores[detected_crop]
        crop_indices = [i for i, label in enumerate(labels) if label.startswith(detected_crop + "_")]
        if not crop_indices:
            return {"error": _err_msg("no_crop_labels", lang)}
        crop_sum = sum(probs[i] for i in crop_indices)
        ranked = sorted(crop_indices, key=lambda i: probs[i], reverse=True)[:3]
        results = [
            {
                "label": labels[i],
                "confidence": float(probs[i] / crop_sum) if crop_sum > 0 else float(1.0 / len(crop_indices)),
            }
            for i in ranked
        ]
        if crop_confidence < 0.25:
            if lang == "kn":
                note = (
                    f"{CROP_NAMES_KN[detected_crop]} ತರಬೇತಿ ಮಾದರಿಗಳೊಂದಿಗೆ ಕಡಿಮೆ ದೃಶ್ಯ ಹೊಂದಾಣಿಕೆ — "
                    "ಉತ್ತಮ ನಿಖರತೆಗಾಗಿ ಬಾಧಿತ ಎಲೆ, ಕಾಯಿ ಅಥವಾ ಕಾಂಡದ ಹತ್ತಿರದ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ."
                )
            else:
                note = (
                    f"Low visual match to {CROP_NAMES[detected_crop]} training samples — "
                    "for best accuracy, upload a close-up photo of the affected leaf, nut, or stem."
                )
    else:
        detected_crop = max(crop_scores, key=crop_scores.get)
        crop_confidence = crop_scores[detected_crop]
        if crop_confidence < 0.35:
            return {
                "error": _err_msg("crop_unidentified", lang),
                "stage": "crop_identification",
            }
        crop_indices = [i for i, label in enumerate(labels) if label.startswith(detected_crop + "_")]
        if not crop_indices:
            return {"error": _err_msg("no_crop_labels", lang)}
        ranked = sorted(crop_indices, key=lambda i: probs[i], reverse=True)[:3]
        results = [{"label": labels[i], "confidence": float(probs[i])} for i in ranked]

    top_label = results[0]["label"]
    top_conf = float(results[0]["confidence"])
    top_idx = labels.index(top_label) if top_label in labels else 0
    kb = get_disease_knowledge(top_label)
    visual_analysis = analyze_leaf_visuals(image, top_label)
    gradcam_meta = compute_gradcam_overlay(model, x, image, top_idx)

    explanations = {
        code: build_local_explanation(
            label=top_label,
            confidence=top_conf,
            results=results,
            visual_analysis=visual_analysis,
            gradcam_meta=gradcam_meta,
            kb=kb,
            language=code,
            crop_confidence=crop_confidence,
        )
        for code in ("en", "kn")
    }

    out: dict[str, Any] = {
        "crop": detected_crop,
        "crop_confidence": crop_confidence,
        "results": results,
        "knowledge": kb,
        "visual_analysis": visual_analysis,
        "gradcam_url": gradcam_meta["gradcam_url"] if gradcam_meta else None,
        "focus_region": gradcam_meta["focus_region"] if gradcam_meta else None,
        "explanations": explanations,
        "date": date.today().isoformat(),
    }
    if note:
        out["note"] = note
    return out
