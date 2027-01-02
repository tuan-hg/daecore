"""Tests for the Python SDK in `sdk/python`. The package is not installed, so this adds its source to the import path."""
import sys
from pathlib import Path

SDK = Path(__file__).resolve().parents[2] / 'sdk' / 'python'
sys.path.insert(0, str(SDK / 'src'))
