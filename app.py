"""StudyPilot - AI study planner (Streamlit front end).

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from planner.ai import AIError, GeminiTutor, offline_explain, offline_questions
from planner.data import (COLUMNS, demo_rows, export_setup, import_setup, plan_to_ics,
                          rows_to_subjects)
from planner.scheduler import Plan, Settings, Subject, make_plan

MAX_AI_CALLS = 40
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
KIND_LABEL = {"weak": "🔥 Weak topic", "study": "📘 Study", "revision": "🔁 Revision"}

st.set_page_config(page_title="StudyPilot - AI Study Planner", page_icon="🎓", layout="wide")


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

def init_state() -> None:
    ss = st.session_state
    if "rows" not in ss:
        ss.rows = demo_rows(date.today())
        ss.editor_version = 0
        ss.done = set()
        ss.ai_calls = 0
        ss.ai_result = None
        ss.quiz = None
        ss.review = None
        ss.start_date = date.today()
        ss.weekday_hours = 4.0
        ss.weekend_hours = 5.0
        ss.rest_days = []
        ss.block_hours = 1.0
        ss.base_topic_hours = 2.0
        ss.start_hour = 9


def load_rows(rows: list[dict], done: set[tuple[str, str]] | None = None) -> None:
    ss = st.session_state
    ss.rows = rows
    ss.done = done or set()
    ss.editor_version += 1  # new key forces the editor to show the new data
    for key in [k for k in ss.keys() if str(k).startswith("done__")]:
        del ss[key]
    ss.ai_result = ss.quiz = ss.review = None


def get_api_key() -> str:
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:  # no secrets file locally
        key = ""
    return key or os.environ.get("GEMINI_API_KEY", "") or st.session_state.get("user_api_key", "")


def get_model() -> str | None:
    try:
        return st.secrets.get("GEMINI_MODEL") or os.environ.get("GEMINI_MODEL")
    except Exception:
        return os.environ.get("GEMINI_MODEL")


def use_ai_quota() -> bool:
    if st.session_state.ai_calls >= MAX_AI_CALLS:
        st.warning(f"You've used the {MAX_AI_CALLS} AI requests allowed per session. Reload the page to continue.")
        return False
    st.session_state.ai_calls += 1
    return True


@st.cache_data(ttl=3600, show_spinner=False, max_entries=200)
def cached_ai(kind: str, a: str, b: str, c, _key: str, _model: str | None):
    """Cache identical AI requests for an hour to save quota and time."""
    tutor = GeminiTutor(_key, _model)
    if kind == "explain":
        return tutor.explain(a, b, c)
    if kind == "quiz":
        return tutor.quiz(a, b, c)
    return tutor.review(a)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def show_alert(level: str, message: str) -> None:
    {"error": st.error, "warning": st.warning, "info": st.info, "success": st.success}[level](message)


def tasks_frame(plan: Plan) -> pd.DataFrame:
    return pd.DataFrame([
        {"Date": t.day, "Day": WEEKDAYS[t.day.weekday()], "Subject": t.subject,
         "Topic": t.topic, "Hours": t.hours, "Type": KIND_LABEL[t.kind]}
        for t in plan.tasks
    ], columns=["Date", "Day", "Subject", "Topic", "Hours", "Type"])


def plan_summary(plan: Plan, subjects: list[Subject], settings: Settings) -> str:
    lines = [
        f"Plan starts {settings.start_date}. Weekday hours {settings.weekday_hours}, "
        f"weekend hours {settings.weekend_hours}, rest days "
        f"{[WEEKDAYS[d] for d in sorted(settings.rest_days)] or 'none'}.",
    ]
    for s in sorted(subjects, key=lambda x: x.exam_date):
        weak = [t.name for t in s.topics if t.weak and not t.done]
        left = [t.name for t in s.topics if not t.done]
        lines.append(
            f"- {s.name}: exam {s.exam_date}, difficulty {s.difficulty}/5, confidence {s.confidence}/5, "
            f"{len(left)} topics left, weak: {weak or 'none'}, needs {plan.required.get(s.name, 0):.1f} h, "
            f"scheduled {plan.scheduled.get(s.name, 0):.1f} h ({plan.readiness(s.name):.0f}% ready)."
        )
    lines.append("Alerts: " + " | ".join(a.message.replace("**", "") for a in plan.alerts))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

def sidebar() -> Settings:
    ss = st.session_state
    with st.sidebar:
        st.title("🎓 StudyPilot")
        st.caption("Your exams in, a smart revision plan out.")

        st.subheader("⏱️ Study time")
        st.date_input("Plan starts on", key="start_date",
                      help="Missed some days? Set this to today and the plan rebalances.")
        st.slider("Hours per weekday", 0.0, 12.0, step=0.5, key="weekday_hours")
        st.slider("Hours per weekend day", 0.0, 12.0, step=0.5, key="weekend_hours")
        st.multiselect("Rest days (no study)", options=list(range(7)),
                       format_func=lambda d: WEEKDAYS[d], key="rest_days")

        with st.expander("Advanced"):
            st.select_slider("Study block length (h)", options=[0.5, 1.0, 1.5, 2.0], key="block_hours")
            st.slider("Base hours per topic", 0.5, 5.0, step=0.5, key="base_topic_hours",
                      help="Hours an average topic takes before adjusting for difficulty, confidence and weakness.")
            st.slider("Calendar: first session starts at", 5, 20, key="start_hour", format="%d:00")

        st.subheader("🤖 AI tutor")
        if get_api_key():
            st.success("Gemini AI is on.")
        else:
            st.info("Offline mode. The planner works fully; add a free Gemini key for the AI tutor.")
            st.text_input("Gemini API key (kept for this session only)", type="password", key="user_api_key",
                          help="Get a free key at aistudio.google.com/apikey")
        st.caption(f"AI requests used: {ss.ai_calls}/{MAX_AI_CALLS}")

        st.subheader("💾 Save & load")
        uploaded = st.file_uploader("Load a saved plan (.json)", type="json")
        if uploaded is not None and ss.get("last_upload") != uploaded.file_id:
            ss.last_upload = uploaded.file_id
            try:
                rows, saved, done = import_setup(uploaded.getvalue().decode("utf-8")[:200_000])
                load_rows(rows, done)
                for k in ("weekday_hours", "weekend_hours", "block_hours", "base_topic_hours"):
                    if isinstance(saved.get(k), (int, float)):
                        ss[k] = float(saved[k])
                if isinstance(saved.get("rest_days"), list):
                    ss.rest_days = [d for d in saved["rest_days"] if isinstance(d, int) and 0 <= d <= 6]
                st.success("Plan loaded.")
                st.rerun()
            except (ValueError, UnicodeDecodeError) as exc:
                st.error(f"Could not load that file: {exc}")

    return Settings(
        start_date=ss.start_date,
        weekday_hours=float(ss.weekday_hours),
        weekend_hours=float(ss.weekend_hours),
        rest_days=frozenset(ss.rest_days),
        block_hours=float(ss.block_hours),
        base_topic_hours=float(ss.base_topic_hours),
    )


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------

def setup_tab() -> list[dict]:
    st.subheader("Your subjects and exams")
    st.write("Edit the table directly. List topics separated by commas, and copy the ones you "
             "struggle with into **Weak topics**. Difficulty and confidence go from 1 to 5.")
    c1, c2, _ = st.columns([1, 1, 3])
    if c1.button("Load demo data"):
        load_rows(demo_rows(date.today()))
        st.rerun()
    if c2.button("Clear all"):
        load_rows([])
        st.rerun()

    df = pd.DataFrame(st.session_state.rows, columns=COLUMNS)
    df["Exam date"] = pd.to_datetime(df["Exam date"], errors="coerce").dt.date
    edited = st.data_editor(
        df,
        key=f"editor_{st.session_state.editor_version}",
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Subject": st.column_config.TextColumn(required=True, max_chars=80),
            "Exam date": st.column_config.DateColumn(format="DD MMM YYYY", required=True),
            "Difficulty": st.column_config.NumberColumn(min_value=1, max_value=5, step=1, default=3,
                                                        help="1 = easy, 5 = very hard"),
            "Confidence": st.column_config.NumberColumn(min_value=1, max_value=5, step=1, default=3,
                                                        help="1 = lost, 5 = very confident"),
            "Topics": st.column_config.TextColumn(width="large", max_chars=1000),
            "Weak topics": st.column_config.TextColumn(width="medium", max_chars=500),
        },
    )
    rows = edited.to_dict("records")
    st.session_state.rows = rows
    return rows


def plan_tab(plan: Plan, subjects: list[Subject], settings: Settings) -> None:
    if not subjects:
        st.info("Add at least one subject with an exam date and topics in the **Setup** tab.")
        return

    first_exam = min(s.exam_date for s in subjects)
    coverage = 100 * plan.total_scheduled / plan.total_required if plan.total_required else 100
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Study hours needed", f"{plan.total_required:.1f} h")
    m2.metric("Hours scheduled", f"{plan.total_scheduled:.1f} h")
    m3.metric("Plan coverage", f"{coverage:.0f}%")
    m4.metric("Days to first exam", max(0, (first_exam - settings.start_date).days))

    for alert in plan.alerts:
        show_alert(alert.level, alert.message)

    left, right = st.columns([1, 1])
    with left:
        st.subheader(f"📌 Focus for {settings.start_date:%A %d %b}")
        today = plan.tasks_on(settings.start_date)
        if not today:
            st.write("Nothing planned for this day (rest day or all done). 🎉")
        for t in today:
            st.markdown(f"- **{t.subject}**: {t.topic} · {t.hours:g} h · {KIND_LABEL[t.kind]}")
    with right:
        st.subheader("🎯 Exam readiness")
        for s in sorted(subjects, key=lambda x: x.exam_date):
            if s.name not in plan.required:
                continue
            pct = plan.readiness(s.name)
            days = (s.exam_date - settings.start_date).days
            st.progress(int(pct), text=f"{s.name}: {pct:.0f}% covered · exam in {days} days")

    df = tasks_frame(plan)
    if df.empty:
        st.success("All topics are marked done. Nothing left to schedule!")
        return

    st.subheader("📊 Daily workload")
    chart_df = df.groupby(["Date", "Subject"], as_index=False)["Hours"].sum()
    chart_df["Date"] = pd.to_datetime(chart_df["Date"])
    bars = alt.Chart(chart_df).mark_bar().encode(
        x=alt.X("yearmonthdate(Date):O", title=None, axis=alt.Axis(format="%d %b", labelAngle=-45)),
        y=alt.Y("sum(Hours):Q", title="Hours"),
        color=alt.Color("Subject:N", legend=alt.Legend(orient="bottom")),
        tooltip=["Date:T", "Subject:N", "Hours:Q"],
    )
    exams = pd.DataFrame([{"Date": pd.Timestamp(s.exam_date), "Exam": f"Exam: {s.name}"} for s in subjects
                          if s.name in plan.required])
    rules = alt.Chart(exams).mark_text(text="🎓", size=18, dy=-8, baseline="bottom").encode(
        x=alt.X("yearmonthdate(Date):O"), y=alt.value(0), tooltip=["Exam:N", "Date:T"])
    st.altair_chart(bars + rules, use_container_width=True)
    st.caption("🎓 marks exam days that fall inside the plan window.")

    st.subheader("🗓️ Day-by-day plan")
    pick = st.multiselect("Filter by subject", sorted(df["Subject"].unique()))
    view = df[df["Subject"].isin(pick)] if pick else df
    st.dataframe(view, hide_index=True, use_container_width=True,
                 column_config={"Date": st.column_config.DateColumn(format="ddd DD MMM"),
                                "Hours": st.column_config.NumberColumn(format="%.1f h")})

    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇️ Download plan (CSV)", df.to_csv(index=False), "studypilot_plan.csv", "text/csv")
    d2.download_button("📅 Add to calendar (.ics)",
                       plan_to_ics(plan, subjects, int(st.session_state.start_hour)),
                       "studypilot_plan.ics", "text/calendar",
                       help="Import into Google Calendar, Outlook or Apple Calendar.")
    d3.download_button("💾 Save setup (.json)",
                       export_setup(st.session_state.rows, {
                           "weekday_hours": settings.weekday_hours, "weekend_hours": settings.weekend_hours,
                           "rest_days": sorted(settings.rest_days), "block_hours": settings.block_hours,
                           "base_topic_hours": settings.base_topic_hours}, st.session_state.done),
                       "studypilot_setup.json", "application/json")

    st.subheader("🧠 AI plan review")
    if st.button("Ask the AI coach to review my plan"):
        key = get_api_key()
        if not key:
            st.session_state.review = ("offline", None)
        elif use_ai_quota():
            with st.spinner("The coach is reading your plan..."):
                try:
                    st.session_state.review = ("ai", cached_ai(
                        "review", plan_summary(plan, subjects, settings), "", None, key, get_model()))
                except AIError as exc:
                    st.session_state.review = ("error", str(exc))
    if st.session_state.review:
        mode, text = st.session_state.review
        if mode == "ai":
            st.markdown(text)
        elif mode == "error":
            st.error(text)
        else:
            st.info("Add a Gemini API key in the sidebar for an AI review. Built-in tips: "
                    "start each day with your 🔥 weak topics while you're fresh, use 25-50 minute "
                    "focus blocks, and test yourself instead of re-reading.")


def progress_tab(subjects: list[Subject]) -> None:
    st.subheader("Mark the topics you've finished")
    st.write("Finished topics are removed from the plan and the remaining time is rebalanced "
             "automatically. Missed a day? Change **Plan starts on** in the sidebar to today.")
    if not subjects:
        st.info("Add subjects in the Setup tab first.")
        return

    def on_change(subject: str) -> None:
        chosen = st.session_state[f"done__{subject}"]
        ss_done = {d for d in st.session_state.done if d[0] != subject}
        st.session_state.done = ss_done | {(subject, t) for t in chosen}

    total = finished = 0
    cols = st.columns(min(3, len(subjects)))
    for i, s in enumerate(subjects):
        names = [t.name for t in s.topics]
        key = f"done__{s.name}"
        current = [n for n in names if (s.name, n) in st.session_state.done]
        if key not in st.session_state or set(st.session_state[key]) - set(names):
            st.session_state[key] = current
        with cols[i % len(cols)]:
            with st.container(border=True):
                st.markdown(f"**{s.name}** · exam {s.exam_date:%d %b}")
                st.multiselect("Done", names, key=key, on_change=on_change, args=(s.name,),
                               label_visibility="collapsed", placeholder="Pick finished topics")
                pct = 100 * len(current) / len(names)
                st.progress(int(pct), text=f"{len(current)}/{len(names)} topics done")
        total += len(names)
        finished += len(current)
    if total:
        st.metric("Overall syllabus completed", f"{100 * finished / total:.0f}%")


def tutor_tab(subjects: list[Subject]) -> None:
    st.subheader("Your AI tutor")
    if not subjects:
        st.info("Add subjects in the Setup tab first.")
        return
    key = get_api_key()
    if not key:
        st.caption("Offline mode: you'll get study frameworks and self-check questions. "
                   "Add a Gemini API key in the sidebar for AI explanations and graded quizzes.")

    c1, c2, c3 = st.columns([1, 1, 1])
    subject = c1.selectbox("Subject", [s.name for s in subjects])
    chosen = next(s for s in subjects if s.name == subject)
    weak_first = sorted(chosen.topics, key=lambda t: (not t.weak, t.done))
    topic = c2.selectbox("Topic", [t.name for t in weak_first],
                         format_func=lambda n: f"🔥 {n}" if any(t.name == n and t.weak for t in chosen.topics) else n)
    level = c3.selectbox("Level", ["Beginner", "Exam-ready", "Advanced"], index=1)

    b1, b2, b3 = st.columns([1, 1, 2])
    count = b3.slider("Quiz questions", 3, 10, 5)
    if b1.button("💡 Explain this topic", use_container_width=True):
        st.session_state.quiz = None
        if not key:
            st.session_state.ai_result = ("offline", offline_explain(subject, topic))
        elif use_ai_quota():
            with st.spinner("Thinking..."):
                try:
                    st.session_state.ai_result = ("ai", cached_ai("explain", subject, topic, level, key, get_model()))
                except AIError as exc:
                    st.session_state.ai_result = ("error", str(exc))
    if b2.button("📝 Quiz me", use_container_width=True):
        st.session_state.ai_result = None
        if not key:
            st.session_state.quiz = ("offline", topic, offline_questions(topic))
        elif use_ai_quota():
            with st.spinner("Writing your quiz..."):
                try:
                    st.session_state.quiz = ("ai", topic, cached_ai("quiz", subject, topic, count, key, get_model()))
                except AIError as exc:
                    st.session_state.quiz = ("error", topic, str(exc))

    if st.session_state.ai_result:
        mode, text = st.session_state.ai_result
        (st.error if mode == "error" else st.markdown)(text)

    if st.session_state.quiz:
        mode, q_topic, payload = st.session_state.quiz
        if mode == "error":
            st.error(payload)
        elif mode == "offline":
            st.markdown(f"**Self-check questions: {q_topic}**. Answer out loud or on paper, then check your notes.")
            for i, q in enumerate(payload, 1):
                st.markdown(f"{i}. {q}")
        else:
            st.markdown(f"**Quiz: {q_topic}**")
            with st.form("quiz_form"):
                answers = [st.radio(f"{i}. {q.question}", q.options, index=None, key=f"q_{i}_{q_topic}")
                           for i, q in enumerate(payload, 1)]
                submitted = st.form_submit_button("Check my answers")
            if submitted:
                score = 0
                for i, (q, a) in enumerate(zip(payload, answers), 1):
                    right = q.options[q.answer]
                    if a == right:
                        score += 1
                        st.success(f"{i}. Correct! {q.explanation}")
                    else:
                        st.error(f"{i}. Answer: **{right}**. {q.explanation}")
                pct = 100 * score / len(payload)
                st.metric("Your score", f"{score}/{len(payload)}")
                if pct < 60:
                    st.warning(f"Below 60%: consider adding **{q_topic}** to Weak topics so it gets more time.")
                else:
                    st.balloons()


def about_tab() -> None:
    st.markdown("""
### How StudyPilot decides your plan

1. **Estimates effort.** Each topic gets `base hours × difficulty factor × confidence factor`,
   and weak topics get 1.5× more time. Each subject also gets a final revision block
   (15% of its study time) placed in the last 3 study days before the exam.
2. **Checks feasibility.** Exams are sorted by date and the hours you need are compared with the
   hours you have before each one. If they don't fit, you get a warning with a concrete fix.
3. **Schedules by urgency.** Each day is filled block by block with the subject that has the least
   slack (`remaining hours ÷ free hours left until its exam`). Subjects are mixed within a day, and
   weak topics come first. A safety check never gives away an hour that an earlier exam needs,
   so if step 2 says your workload fits, every topic gets scheduled.
4. **Adapts.** Tick off finished topics or move the start date, and everything rebalances instantly.

The **AI tutor** (Google Gemini) explains topics, writes graded quizzes and reviews your plan.
Without an API key, the app still works fully and uses built-in active-recall techniques.

*Your data stays in your browser session. Nothing is stored on a server.*
""")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    init_state()
    settings = sidebar()
    st.title("🎓 StudyPilot")
    st.caption("An AI study planner that turns your exam dates and weak topics into a realistic, "
               "prioritized revision plan.")

    tabs = st.tabs(["📝 Setup", "📅 My Plan", "✅ Progress", "🤖 AI Tutor", "ℹ️ How it works"])
    with tabs[0]:
        rows = setup_tab()
        subjects, problems = rows_to_subjects(rows, st.session_state.done)
        for p in problems:
            st.warning(p)
        if subjects:
            st.success(f"{len(subjects)} subject(s) ready. Open **📅 My Plan** to see your schedule.")

    plan = make_plan(subjects, settings)
    valid = [s for s in subjects if s.name in plan.required]
    with tabs[1]:
        plan_tab(plan, valid, settings)
    with tabs[2]:
        progress_tab(subjects)
    with tabs[3]:
        tutor_tab(subjects)
    with tabs[4]:
        about_tab()


if __name__ == "__main__":
    main()
