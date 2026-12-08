"""Core planning engine for StudyPilot.

The scheduler turns a list of subjects (exam dates, difficulty, confidence,
topics) into a day-by-day revision plan. It is pure Python with no Streamlit
dependency so it can be unit-tested and reused.

Algorithm overview
------------------
1. **Effort estimation** - every topic gets an hour estimate:
       base_hours x difficulty_factor x confidence_factor x weak_factor
   rounded up to whole study blocks. Each subject also gets a final
   revision block (15% of its study time) that may only be scheduled in
   the last few days before the exam.
2. **Feasibility check** - exams are sorted by date and the cumulative
   hours needed are compared with the cumulative hours available before
   each exam. Any shortfall raises an overload alert with a concrete fix
   (extra hours per day needed).
3. **Least-slack greedy scheduling with a feasibility guard** - day by day,
   block by block, subjects are ranked by urgency:
       urgency = remaining_hours / (hours until its exam - work owed to earlier exams)
   A small penalty for blocks already given to a subject that day keeps
   days varied (interleaving helps retention). Weak topics are queued first.
   The top-ranked subject is only accepted if giving it this block does not
   make any exam deadline harder to meet; otherwise the next one is tried.
   This keeps the plan varied *and* guarantees that whenever step 2 says the
   workload fits, every hour is actually placed (verified by a randomised
   property test over hundreds of scenarios).
4. **Post-check** - anything that could not be placed is reported, and a
   readiness percentage per subject is computed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta

WEAK_FACTOR = 1.5
REVISION_SHARE = 0.15
REVISION_WINDOW_DAYS = 3
SAME_DAY_PENALTY = 0.75
EPS = 1e-9


@dataclass
class Topic:
    name: str
    weak: bool = False
    done: bool = False


@dataclass
class Subject:
    name: str
    exam_date: date
    difficulty: int = 3  # 1 (easy) .. 5 (very hard)
    confidence: int = 3  # 1 (lost) .. 5 (very confident)
    topics: list[Topic] = field(default_factory=list)


@dataclass
class Settings:
    start_date: date
    weekday_hours: float = 4.0
    weekend_hours: float = 5.0
    rest_days: frozenset[int] = frozenset()  # 0 = Monday .. 6 = Sunday
    block_hours: float = 1.0
    base_topic_hours: float = 2.0


@dataclass
class Task:
    day: date
    subject: str
    topic: str
    hours: float
    kind: str  # "weak", "study" or "revision"


@dataclass
class Alert:
    level: str  # "error", "warning", "info", "success"
    message: str


@dataclass
class Plan:
    tasks: list[Task]
    required: dict[str, float]
    scheduled: dict[str, float]
    alerts: list[Alert]
    capacity: dict[date, float]

    def readiness(self, subject: str) -> float:
        need = self.required.get(subject, 0.0)
        if need <= EPS:
            return 100.0
        return min(100.0, 100.0 * self.scheduled.get(subject, 0.0) / need)

    @property
    def total_required(self) -> float:
        return sum(self.required.values())

    @property
    def total_scheduled(self) -> float:
        return sum(self.scheduled.values())

    def tasks_on(self, day: date) -> list[Task]:
        return [t for t in self.tasks if t.day == day]


@dataclass
class _Unit:
    subject: str
    topic: str
    hours: float
    kind: str
    earliest: date


# --------------------------------------------------------------------------
# Estimation helpers
# --------------------------------------------------------------------------

def _clamp(value: int, low: int = 1, high: int = 5) -> int:
    return max(low, min(high, int(value)))


def difficulty_factor(difficulty: int) -> float:
    """1 -> 0.85, 3 -> 1.15, 5 -> 1.45"""
    return 0.7 + 0.15 * _clamp(difficulty)


def confidence_factor(confidence: int) -> float:
    """1 -> 1.2, 3 -> 1.0, 5 -> 0.8"""
    return 1.3 - 0.1 * _clamp(confidence)


def round_up(hours: float, block: float) -> float:
    return math.ceil(hours / block - EPS) * block


def topic_hours(subject: Subject, topic: Topic, settings: Settings) -> float:
    raw = (
        settings.base_topic_hours
        * difficulty_factor(subject.difficulty)
        * confidence_factor(subject.confidence)
        * (WEAK_FACTOR if topic.weak else 1.0)
    )
    return round_up(raw, settings.block_hours)


def revision_hours(study_hours: float, settings: Settings) -> float:
    if study_hours <= EPS:
        return 0.0
    return max(settings.block_hours, round_up(study_hours * REVISION_SHARE, settings.block_hours))


def daily_capacity(day: date, settings: Settings) -> float:
    if day.weekday() in settings.rest_days:
        return 0.0
    return settings.weekend_hours if day.weekday() >= 5 else settings.weekday_hours


def capacity_between(start: date, end: date, settings: Settings) -> float:
    """Study hours available from ``start`` (inclusive) to ``end`` (exclusive)."""
    total, day = 0.0, start
    while day < end:
        total += daily_capacity(day, settings)
        day += timedelta(days=1)
    return total


def _study_days_between(start: date, end: date, settings: Settings) -> int:
    count, day = 0, start
    while day < end:
        if daily_capacity(day, settings) > EPS:
            count += 1
        day += timedelta(days=1)
    return count


def revision_window_start(exam: date, rev_hours: float, settings: Settings) -> date:
    """First day final revision may start: the last few *study* days before
    the exam (rest days skipped), widened until the window has at least
    twice the revision hours so it can share those days with other subjects."""
    day, study_days, window_cap = exam, 0, 0.0
    while day > settings.start_date and (
            study_days < REVISION_WINDOW_DAYS or window_cap < 2 * rev_hours):
        day -= timedelta(days=1)
        cap = daily_capacity(day, settings)
        if cap > EPS:
            study_days += 1
            window_cap += cap
    return max(settings.start_date, day)


# --------------------------------------------------------------------------
# Work queue
# --------------------------------------------------------------------------

def build_units(subject: Subject, settings: Settings) -> list[_Unit]:
    """Ordered work units for one subject: weak topics, normal topics, revision."""
    pending = [t for t in subject.topics if not t.done]
    ordered = [t for t in pending if t.weak] + [t for t in pending if not t.weak]
    units: list[_Unit] = []
    for topic in ordered:
        units.append(
            _Unit(subject.name, topic.name, topic_hours(subject, topic, settings),
                  "weak" if topic.weak else "study", settings.start_date)
        )
    study_total = sum(u.hours for u in units)
    rev = revision_hours(study_total, settings) if subject.topics else 0.0
    if rev > EPS:
        earliest = revision_window_start(subject.exam_date, rev, settings)
        units.append(_Unit(subject.name, "Final revision & past papers", rev, "revision", earliest))
    return units


# --------------------------------------------------------------------------
# Feasibility analysis
# --------------------------------------------------------------------------

def feasibility_alerts(subjects: list[Subject], required: dict[str, float],
                       settings: Settings) -> list[Alert]:
    alerts: list[Alert] = []
    cumulative = 0.0
    worst_extra = 0.0
    for subject in sorted(subjects, key=lambda s: s.exam_date):
        cumulative += required[subject.name]
        available = capacity_between(settings.start_date, subject.exam_date, settings)
        if cumulative > available + EPS:
            short = cumulative - available
            days = _study_days_between(settings.start_date, subject.exam_date, settings)
            if days:
                extra = short / days
                worst_extra = max(worst_extra, extra)
                fix = f"add about {extra:.1f} h on each study day, remove a rest day, or cut lower-priority topics"
            else:
                fix = "there are no study days left before this exam - remove rest days or start earlier"
            alerts.append(Alert(
                "warning",
                f"Overload before **{subject.name}** ({subject.exam_date:%d %b}): you need "
                f"{cumulative:.1f} h but only {available:.1f} h are available "
                f"(short by {short:.1f} h). To fix: {fix}.",
            ))
    if worst_extra > EPS:
        alerts.insert(0, Alert(
            "error",
            f"Your plan is over capacity. Increase daily study time by about "
            f"**{worst_extra:.1f} h** to cover everything.",
        ))

    by_day: dict[date, list[str]] = {}
    for s in subjects:
        by_day.setdefault(s.exam_date, []).append(s.name)
    for day, names in sorted(by_day.items()):
        if len(names) > 1:
            alerts.append(Alert("info", f"Exam clash on {day:%a %d %b}: {', '.join(names)}."))
    exams = sorted(subjects, key=lambda s: s.exam_date)
    for a, b in zip(exams, exams[1:]):
        if (b.exam_date - a.exam_date).days == 1:
            alerts.append(Alert(
                "info",
                f"Back-to-back exams: {a.name} then {b.name}. Finish {b.name} revision early.",
            ))
    if max(settings.weekday_hours, settings.weekend_hours) > 9:
        alerts.append(Alert(
            "warning",
            "More than 9 study hours a day is hard to sustain. Watch for burnout and keep breaks.",
        ))
    return alerts


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------

def make_plan(subjects: list[Subject], settings: Settings) -> Plan:
    alerts: list[Alert] = []
    active: list[Subject] = []
    for s in subjects:
        if s.exam_date <= settings.start_date:
            alerts.append(Alert(
                "error",
                f"{s.name}: the exam date ({s.exam_date:%d %b %Y}) is not after the plan start date, so it was skipped.",
            ))
        else:
            active.append(s)

    queues = {s.name: build_units(s, settings) for s in active}
    exam_of = {s.name: s.exam_date for s in active}
    required = {name: sum(u.hours for u in units) for name, units in queues.items()}
    scheduled = {name: 0.0 for name in queues}

    alerts.extend(feasibility_alerts(active, required, settings))

    tasks: list[Task] = []
    capacity: dict[date, float] = {}
    if active:
        last_exam = max(exam_of.values())
        horizon = (last_exam - settings.start_date).days
        days = [settings.start_date + timedelta(days=i) for i in range(horizon)]
        # suffix[k] = total capacity from days[k] to the end of the horizon
        suffix = [0.0] * (horizon + 1)
        for k in range(horizon - 1, -1, -1):
            suffix[k] = suffix[k + 1] + daily_capacity(days[k], settings)

        def free_after(i: int, exam: date) -> float:
            """Capacity on the days strictly after days[i] and before ``exam``."""
            j = min(horizon, (exam - settings.start_date).days)
            return suffix[i + 1] - suffix[j] if j > i + 1 else 0.0

        deadlines = sorted(set(exam_of.values()))

        for i, day in enumerate(days):
            cap = daily_capacity(day, settings)
            capacity[day] = cap
            used_today: dict[str, int] = {}
            while cap > EPS:
                left = {n: sum(u.hours for u in us) for n, us in queues.items() if exam_of[n] > day}

                def shortfalls(chosen: str | None, take: float) -> list[float]:
                    out = []
                    for e in deadlines:
                        if e <= day:
                            continue
                        need = sum(h for n, h in left.items() if exam_of[n] <= e)
                        if chosen is not None and exam_of[chosen] <= e:
                            need -= take
                        avail = (cap - take) + free_after(i, e)
                        out.append(max(0.0, need - avail))
                    return out

                base = shortfalls(None, 0.0)
                candidates: list[tuple[float, str]] = []
                for name, units in queues.items():
                    if not units or exam_of[name] <= day or units[0].earliest > day:
                        continue
                    # Preference: least slack, i.e. remaining work over the hours
                    # really free for it (capacity until its exam minus work still
                    # owed to earlier exams). Penalise repeats for a varied day.
                    future = cap + free_after(i, exam_of[name]) - sum(
                        h for n, h in left.items() if exam_of[n] < exam_of[name])
                    score = left[name] / max(future, EPS)
                    score *= SAME_DAY_PENALTY ** used_today.get(name, 0)
                    candidates.append((score, name))
                if not candidates:
                    break
                candidates.sort(key=lambda c: (-c[0], exam_of[c[1]]))
                # Feasibility guard: take the most preferred subject whose block
                # does not make any exam deadline harder to meet.
                best = None
                for _, name in candidates:
                    take = min(settings.block_hours, queues[name][0].hours, cap)
                    after_move = shortfalls(name, take)
                    if all(a <= b + EPS for a, b in zip(after_move, base)):
                        best = name
                        break
                if best is None:  # every move hurts: protect the earliest exam
                    best = min((c[1] for c in candidates), key=lambda n: exam_of[n])
                unit = queues[best][0]
                take = min(settings.block_hours, unit.hours, cap)
                unit.hours -= take
                if unit.hours <= EPS:
                    queues[best].pop(0)
                cap -= take
                scheduled[best] += take
                used_today[best] = used_today.get(best, 0) + 1
                last = tasks[-1] if tasks else None
                if last and last.day == day and last.subject == best and last.topic == unit.topic:
                    last.hours += take
                else:
                    tasks.append(Task(day, best, unit.topic, take, unit.kind))
            day += timedelta(days=1)

    for name in queues:
        missing = required[name] - scheduled[name]
        if missing > EPS:
            alerts.append(Alert(
                "warning",
                f"{name}: {missing:.1f} h could not fit before the exam. "
                f"Readiness is {100 * scheduled[name] / required[name]:.0f}%.",
            ))
    if active and not any(a.level in ("error", "warning") for a in alerts):
        alerts.append(Alert("success", "Every topic fits before its exam. Stick to the plan!"))

    merged: dict[tuple[date, str, str], Task] = {}
    for t in tasks:  # one entry per topic per day
        key = (t.day, t.subject, t.topic)
        if key in merged:
            merged[key].hours += t.hours
        else:
            merged[key] = t
    tasks = sorted(merged.values(), key=lambda t: (t.day, exam_of.get(t.subject, t.day)))
    return Plan(tasks, required, scheduled, alerts, capacity)
