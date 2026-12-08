"""End-to-end smoke tests of the Streamlit UI using Streamlit's AppTest."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def test_demo_plan_renders(app):
    assert any("subject(s) ready" in s.value for s in app.success)
    assert any("Every topic fits" in s.value for s in app.success)
    assert len(app.metric) >= 4


def test_offline_tutor_works_without_key(app):
    next(b for b in app.button if "Explain" in b.label).click().run()
    assert not app.exception
    assert any("Feynman" in m.value for m in app.markdown)
    next(b for b in app.button if "Quiz me" in b.label).click().run()
    assert any("Self-check questions" in m.value for m in app.markdown)


def test_less_study_time_triggers_overload(app):
    app.sidebar.slider(key="weekday_hours").set_value(1.0).run()
    app.sidebar.slider(key="weekend_hours").set_value(1.0).run()
    assert not app.exception
    assert any("over capacity" in e.value for e in app.error)


def test_marking_topics_done_reduces_hours(app):
    before = next(m for m in app.metric if m.label == "Study hours needed").value
    app.multiselect(key="done__DBMS").set_value(["ER model", "Indexing"]).run()
    assert not app.exception
    after = next(m for m in app.metric if m.label == "Study hours needed").value
    assert float(after.split()[0]) < float(before.split()[0])


def test_clear_all_shows_guidance(app):
    next(b for b in app.button if b.label == "Clear all").click().run()
    assert not app.exception
    assert any("Add at least one subject" in i.value for i in app.info)


def test_ai_path_with_fake_gemini(monkeypatch):
    """The AI tutor path, with Gemini replaced by a fake (no network)."""
    import planner.ai as ai

    class FakeTutor:
        def __init__(self, key, model=None):
            pass

        def explain(self, s, t, level):
            return f"AI EXPLANATION of {t}"

        def quiz(self, s, t, n):
            return [ai.QuizQuestion("2+2?", ["3", "4", "5", "6"], 1, "basic")]

        def review(self, summary):
            return "AI REVIEW"

    monkeypatch.setattr(ai, "GeminiTutor", FakeTutor)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    next(b for b in at.button if "Explain" in b.label).click().run()
    assert any("AI EXPLANATION" in m.value for m in at.markdown)
    next(b for b in at.button if "Quiz me" in b.label).click().run()
    at.radio[0].set_value("4")
    next(b for b in at.button if "Check my answers" in b.label).click().run()
    assert not at.exception
    assert any("Correct" in s.value for s in at.success)
