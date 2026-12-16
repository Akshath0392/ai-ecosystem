"""
Shared fixtures and helpers for the test suite.

We add ai_os/ to sys.path so imports like ``from tools.calculator import ...``
resolve the same way they do when running from inside ai_os/.

We also set dummy API keys so that module-level client instantiation
(e.g. ``client = OpenAI()`` in planner.py) does not fail at import time.
The actual API calls are always mocked in the tests.
"""

import os
import sys

# Set dummy API keys BEFORE any ai_os modules are imported.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key-for-unit-tests")
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-dummy-key-for-unit-tests")

# Make sure the ai_os package directory is importable by the tests,
# mirroring how the application itself resolves its own imports.
AI_OS_DIR = os.path.join(os.path.dirname(__file__), "..", "ai_os")
if AI_OS_DIR not in sys.path:
    sys.path.insert(0, os.path.abspath(AI_OS_DIR))
