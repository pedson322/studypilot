# 🎓 StudyPilot: AI Study Planner

**Vertical:** Campus (student productivity and academic assistance)

**Live app:** `https://studypilot-paehash.streamlit.app/` *(replace this after you deploy)*

StudyPilot turns a student's exam dates, topics and weak areas into a realistic, prioritized,
day-by-day revision plan. It warns early when the workload doesn't fit, rebalances as you make
progress, and includes an AI tutor that explains topics and quizzes you.

---

## 1. The problem

During exam season, students juggle several subjects with different exam dates, difficulty levels
and weak spots. Most plan by gut feeling, and that usually goes wrong in a few ways:

- **Unrealistic plans.** Students find out too late that the hours they need don't fit the time they have.
- **Bad prioritization.** Easy, comfortable topics get studied first while weak topics are left for the last night.
- **No adaptation.** Once you miss a day or finish early, a static timetable on paper is useless.
- **Passive revision.** Re-reading notes feels productive but tests poorly. Active recall works better, but needs questions.

## 2. The solution

StudyPilot is a web app where a student:

1. Enters subjects, exam dates, difficulty (1-5), confidence (1-5), topics and weak topics.
2. Sets how many hours they can study on weekdays and weekends, plus rest days.
3. Instantly gets:
   - a **day-by-day schedule** that mixes subjects, puts weak topics first and reserves final revision just before each exam
   - a **feasibility check** with overload warnings and concrete fixes ("add 1.5 h per study day")
   - **exam readiness** percentages, a workload chart and a "focus for today" list
   - exports to **CSV** and **calendar (.ics)** for Google Calendar, Outlook or Apple Calendar
4. Ticks off finished topics, and the plan **rebalances automatically**.
5. Uses the **AI tutor** (Google Gemini) to get explanations at three levels, graded multiple-choice
   quizzes, and an AI review of their plan. Quiz scores below 60% suggest marking the topic as weak.

The planner is fully algorithmic and works **without any API key**. Without a key, the tutor falls back
to built-in active-recall study frameworks, so the app never breaks.

## 3. Approach and logic

All decision-making lives in `planner/scheduler.py`, which is pure Python and unit-tested.

### Effort estimation
```
topic_hours = base_hours × difficulty_factor × confidence_factor × weak_factor   (rounded up to study blocks)
difficulty_factor = 0.7 + 0.15 × difficulty     # 1 → 0.85 … 5 → 1.45
confidence_factor = 1.3 − 0.1 × confidence      # 1 → 1.2  … 5 → 0.8
weak_factor       = 1.5 for weak topics, else 1
```
Each subject also gets a **final revision** block (15% of its study time). It can only be placed in the
last 3 *study* days before the exam, because spaced, late revision improves recall.

### Feasibility analysis
Exams are sorted by date. For each exam, the **cumulative** hours needed by it and every earlier exam are
compared with the hours available from the start date until that exam. Any shortfall produces a warning
with the extra hours per study day that would fix it. The app also flags exam clashes, back-to-back
exams and burnout-level study hours.

### Scheduling: least-slack greedy with a feasibility guard
Each day is filled block by block. Candidates are ranked by urgency:
```
urgency = remaining_hours / (hours until its exam − work still owed to earlier exams)
```
A small penalty for repeating a subject on the same day keeps days varied (interleaving). The
top-ranked subject is accepted only if that block does not make any exam deadline harder to meet.
Otherwise the next candidate is tried. As a result:

- the plan stays varied instead of cramming one subject at a time
- **if the feasibility check says the workload fits, every hour is scheduled.** A randomized
  property test checks this over hundreds of generated scenarios, and an offline run of 3,000 found no failures.

### Adaptation
Finished topics are removed from the queue, and changing "Plan starts on" re-plans from that day.
The whole plan recomputes in milliseconds on every change.

### AI tutor
`planner/ai.py` calls Gemini with structured prompts: explanations in fixed sections, and quizzes as
**JSON**, which is validated before it is rendered as an interactive, graded quiz. It falls back through
several model names. Identical requests are cached for an hour to save quota.

## 4. Technology stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+ |
| UI and hosting | Streamlit, Streamlit Community Cloud |
| Charts | Altair |
| Data | pandas |
| AI | Google Gemini via the `google-genai` SDK |
| Testing | pytest, Streamlit `AppTest`, GitHub Actions CI |

## 5. Project structure
```
app.py                 Streamlit UI (tabs: Setup, My Plan, Progress, AI Tutor, How it works)
planner/scheduler.py   Effort estimation, feasibility analysis, scheduling algorithm
planner/data.py        Input validation, demo data, JSON save/load, calendar (.ics) export
planner/ai.py          Gemini tutor, prompt building, quiz parsing, offline fallback
tests/                 Unit, property and UI tests (30 tests)
.github/workflows/     CI that runs the tests on every push
```

## 6. Working methodology

Built with AI-assisted development: the problem and requirements were described to an AI coding
assistant, which proposed the architecture and algorithm. Each part was then generated, run and
checked against tests. Stress testing exposed two scheduling flaws, which were fixed through
iteration: urgency that ignored earlier exams, and revision windows that fell on rest days.

## 7. Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q        # run the tests
```
Optional AI: create `.streamlit/secrets.toml` containing `GEMINI_API_KEY = "your-key"`
(free key at https://aistudio.google.com/apikey). This file is git-ignored.

## 8. Security and responsible AI
- The API key comes from Streamlit secrets or environment variables, or is typed into a
  session-only field. It is never committed, logged or stored.
- User text is cleaned, length-limited and wrapped in `<student_input>` tags. The system prompt tells
  the model to treat it as data, which limits prompt injection.
- AI output for quizzes is schema-validated before display.
- Each session is capped at 40 AI requests, and uploads are limited to 1 MB and validated.
- No database, no accounts: data stays in the user's browser session. Save and load go through a
  JSON file the user keeps.

## 9. Assumptions
- Study time is estimated from difficulty and confidence. The base hours per topic are adjustable,
  because courses differ.
- One block (default 1 h) is the smallest unit of study, and a topic may span several days.
- Students study the hours they set. If they miss a day, they move the start date and the plan rebalances.
- Exam dates are fixed, and the exam day itself is not used for study.
- AI features need internet access and a Gemini key. Everything else works offline.
