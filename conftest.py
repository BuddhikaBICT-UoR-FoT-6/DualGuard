"""
DualGuard — pytest configuration and shared fixtures.
"""
import sys
from pathlib import Path

# Ensure project root is always on sys.path for all test files
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
