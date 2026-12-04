"""Smoke test for the Streamlit demo (runs the script headless with Streamlit's AppTest)."""
import pytest

from reviews import config

pytestmark = pytest.mark.skipif(
    not (config.CLASSICAL_MODEL_FILE.exists() and config.CNN_STATE_FILE.exists() and config.METADATA_FILE.exists()),
    reason="saved models not created yet (Step 13)")


def run_app(text):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    at.text_area[0].input(text)
    at.button[0].click()
    at.run()
    return at


def test_negative_review_is_flagged():
    at = run_app("Not worth the money. Stale, broken cookies. Very disappointed.")
    assert not at.exception
    assert [m.value for m in at.metric] == ["NEGATIVE", "NEGATIVE"]


def test_positive_review_with_negation():
    at = run_app("Not bad at all, my kids love it.")
    assert not at.exception
    assert at.metric[0].value == "positive"
