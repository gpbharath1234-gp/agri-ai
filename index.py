"""Vercel WSGI entrypoint for Agri AI Flask app."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agri_ai import app  # noqa: E402, F401
