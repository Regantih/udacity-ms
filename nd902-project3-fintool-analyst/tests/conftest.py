"""
pytest configuration for the FinTool Analyst project.

* Makes helper_modules importable and runs every test from the starter_code directory
  (the helper modules locate data/ relative to the current working directory).
* Builds data/financial.db if it does not exist yet.
* If no real OPENAI_API_KEY is configured (or FINTOOL_USE_MOCK=1) a local OpenAI-compatible
  mock server (tests/mock_openai_server.py) is started and OPENAI_API_BASE points at it, so
  the complete LlamaIndex pipeline runs offline.  When a real key IS present (e.g. in the
  Udacity/Vocareum workspace) the same tests run against the live endpoint; the few tests
  that assert mock-specific wording/behaviour are skipped automatically.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv

STARTER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STARTER_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Pick up a real key from .env (if the student created one) before deciding on mock vs live
load_dotenv(STARTER_DIR / ".env")


@pytest.fixture(scope="session")
def mock_state():
    """Start the mock OpenAI server unless a real key is configured. Yields MockState or None."""
    use_mock = os.getenv("FINTOOL_USE_MOCK") == "1" or not os.getenv("OPENAI_API_KEY")
    if not use_mock:
        yield None
        return
    from mock_openai_server import start_mock_server
    server, url, state = start_mock_server()
    saved = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "OPENAI_API_BASE")}
    os.environ["OPENAI_API_KEY"] = "mock-key-not-real"
    os.environ["OPENAI_API_BASE"] = url
    yield state
    server.shutdown()
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture(scope="session", autouse=True)
def database(mock_state):
    """Ensure data/financial.db exists (created with the provided build_database.py)."""
    db = STARTER_DIR / "data" / "financial.db"
    if not db.exists():
        subprocess.run([sys.executable, "data/build_database.py"], cwd=STARTER_DIR, check=True,
                       capture_output=True)
    assert db.exists()
    return db


@pytest.fixture(autouse=True)
def in_starter_dir(monkeypatch):
    """All helper modules use Path.cwd() to find data/ - run each test from starter_code/."""
    monkeypatch.chdir(STARTER_DIR)


@pytest.fixture
def mock(mock_state):
    """Mock server state with behaviour switches reset; skips the test when running live."""
    if mock_state is None:
        pytest.skip("requires the local mock OpenAI server (live key configured)")
    mock_state.bad_sql_once = False
    mock_state.fail_routing = False
    mock_state.fail_chat = False
    return mock_state


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Retries use exponential back-off; do not actually wait in unit tests."""
    import helper_modules.fintool_config as cfg
    monkeypatch.setattr(cfg.time, "sleep", lambda *_: None)
