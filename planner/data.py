"""Input parsing, validation, demo data and export helpers (no Streamlit)."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

from .scheduler import Plan, Subject, Topic

MAX_SUBJECTS = 15
MAX_TOPICS = 40
MAX_NAME_LEN = 80

COLUMNS = ["Subject", "Exam date", "Difficulty", "Confidence", "Topics", "Weak topics"]


def clean_text(value: Any, max_len: int = MAX_NAME_LEN) -> str:
    """Strip control characters and collapse whitespace."""
    if value is None:
        return ""
    text = re.sub(r"[\x00-\x1f\x7f]", " ", str(value))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len]


def split_topics(value: Any) -> list[str]:
    if value is None:
        return []
    parts = re.split(r"[,;\n]", str(value))
    seen: set[str] = set()
    out: list[str] = []
    for part in parts:
        name = clean_text(part)
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


def _to_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if hasattr(value, "to_pydatetime"):  # pandas Timestamp
        try:
            return value.to_pydatetime().date()
        except (ValueError, TypeError):
            return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _to_level(value: Any, default: int = 3) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return default
    return max(1, min(5, number))


def rows_to_subjects(rows: list[dict], done: set[tuple[str, str]] | None = None
                     ) -> tuple[list[Subject], list[str]]:
    """Convert editor rows into Subject objects. Returns (subjects, problems)."""
    done = done or set()
    subjects: list[Subject] = []
    problems: list[str] = []
    names: set[str] = set()
    for i, row in enumerate(rows, start=1):
        name = clean_text(row.get("Subject"))
        if not name:
            if any(clean_text(row.get(c)) for c in COLUMNS[1:] if c not in ("Difficulty", "Confidence")):
                problems.append(f"Row {i}: subject name is missing, row skipped.")
            continue
        if name.lower() in names:
            problems.append(f"Row {i}: '{name}' appears twice, duplicate skipped.")
            continue
        exam = _to_date(row.get("Exam date"))
        if exam is None:
            problems.append(f"{name}: exam date is missing or invalid, subject skipped.")
            continue
        topic_names = split_topics(row.get("Topics"))
        weak_names = split_topics(row.get("Weak topics"))
        for w in weak_names:  # a weak topic not listed in Topics is added
            if w.lower() not in {t.lower() for t in topic_names}:
                topic_names.append(w)
        if not topic_names:
            problems.append(f"{name}: no topics listed, subject skipped.")
            continue
        if len(topic_names) > MAX_TOPICS:
            problems.append(f"{name}: only the first {MAX_TOPICS} topics are used.")
            topic_names = topic_names[:MAX_TOPICS]
        weak_lower = {w.lower() for w in weak_names}
        topics = [Topic(t, weak=t.lower() in weak_lower, done=(name, t) in done) for t in topic_names]
        subjects.append(Subject(name, exam, _to_level(row.get("Difficulty")),
                                _to_level(row.get("Confidence")), topics))
        names.add(name.lower())
        if len(subjects) >= MAX_SUBJECTS:
            problems.append(f"Only the first {MAX_SUBJECTS} subjects are used.")
            break
    return subjects, problems


def demo_rows(today: date) -> list[dict]:
    return [
        {"Subject": "Data Structures", "Exam date": today + timedelta(days=9), "Difficulty": 4,
         "Confidence": 2, "Topics": "Arrays, Linked lists, Stacks & queues, Trees, Graphs, Hashing, Sorting",
         "Weak topics": "Graphs, Trees"},
        {"Subject": "Engineering Maths", "Exam date": today + timedelta(days=13), "Difficulty": 5,
         "Confidence": 3, "Topics": "Matrices, Differential equations, Laplace transform, Fourier series, Probability",
         "Weak topics": "Laplace transform"},
        {"Subject": "DBMS", "Exam date": today + timedelta(days=16), "Difficulty": 3,
         "Confidence": 4, "Topics": "ER model, Normalization, SQL queries, Transactions, Indexing",
         "Weak topics": "Transactions"},
    ]


# --------------------------------------------------------------------------
# Save / load setup as JSON
# --------------------------------------------------------------------------

def export_setup(rows: list[dict], settings: dict, done: set[tuple[str, str]]) -> str:
    def conv(v: Any) -> Any:
        d = _to_date(v) if not isinstance(v, (int, float, str)) else None
        return d.isoformat() if d else v

    payload = {
        "app": "StudyPilot",
        "version": 1,
        "rows": [{k: conv(row.get(k)) for k in COLUMNS} for row in rows],
        "settings": {k: (v.isoformat() if isinstance(v, date) else v) for k, v in settings.items()},
        "done": sorted([list(x) for x in done]),
    }
    return json.dumps(payload, indent=2, default=str)


def import_setup(text: str) -> tuple[list[dict], dict, set[tuple[str, str]]]:
    data = json.loads(text)
    if not isinstance(data, dict) or data.get("app") != "StudyPilot":
        raise ValueError("This file is not a StudyPilot save file.")
    rows = []
    for row in data.get("rows", [])[:MAX_SUBJECTS]:
        if not isinstance(row, dict):
            continue
        clean = {k: row.get(k) for k in COLUMNS}
        clean["Exam date"] = _to_date(clean["Exam date"])
        clean["Difficulty"] = _to_level(clean["Difficulty"])
        clean["Confidence"] = _to_level(clean["Confidence"])
        for k in ("Subject", "Topics", "Weak topics"):
            clean[k] = clean_text(clean[k], 1000)
        rows.append(clean)
    settings = data.get("settings", {}) if isinstance(data.get("settings"), dict) else {}
    done = {(clean_text(a), clean_text(b)) for a, b in
            (x for x in data.get("done", []) if isinstance(x, list) and len(x) == 2)}
    return rows, settings, done


# --------------------------------------------------------------------------
# Calendar export
# --------------------------------------------------------------------------

def _ics_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def plan_to_ics(plan: Plan, subjects: list[Subject], start_hour: int = 9,
                break_minutes: int = 10) -> str:
    """Timed study blocks plus all-day exam events, importable into Google Calendar."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//StudyPilot//EN", "CALSCALE:GREGORIAN"]
    clock: dict[date, datetime] = {}
    for i, task in enumerate(plan.tasks):
        start = clock.get(task.day, datetime.combine(task.day, datetime.min.time()).replace(hour=start_hour))
        end = start + timedelta(minutes=round(task.hours * 60))
        clock[task.day] = end + timedelta(minutes=break_minutes)
        label = {"weak": "Weak topic", "revision": "Revision", "study": "Study"}[task.kind]
        lines += [
            "BEGIN:VEVENT", f"UID:studypilot-{i}-{task.day:%Y%m%d}@studypilot", f"DTSTAMP:{stamp}",
            f"DTSTART:{start:%Y%m%dT%H%M%S}", f"DTEND:{end:%Y%m%dT%H%M%S}",
            f"SUMMARY:{_ics_escape(f'{task.subject}: {task.topic}')}",
            f"DESCRIPTION:{_ics_escape(f'{label} session planned by StudyPilot')}", "END:VEVENT",
        ]
    for j, s in enumerate(subjects):
        lines += [
            "BEGIN:VEVENT", f"UID:studypilot-exam-{j}-{s.exam_date:%Y%m%d}@studypilot", f"DTSTAMP:{stamp}",
            f"DTSTART;VALUE=DATE:{s.exam_date:%Y%m%d}",
            f"DTEND;VALUE=DATE:{s.exam_date + timedelta(days=1):%Y%m%d}",
            f"SUMMARY:{_ics_escape(f'EXAM: {s.name}')}", "END:VEVENT",
        ]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"
