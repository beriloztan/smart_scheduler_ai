"""
Scheduler engine — manages an in-memory task list per session.

Rules:
  - Working hours: 09:00 – 21:00
  - Default slot duration: 60 minutes
  - Conflict detection + alternative slot suggestion
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional


@dataclass
class Task:
    title: str
    day: str          # ISO date "YYYY-MM-DD"
    start: str        # "HH:MM"
    end: str          # "HH:MM"
    task_id: int = field(default=0)

    # ── Convenience helpers ────────────────────────────────────────
    def start_dt(self) -> datetime:
        return datetime.fromisoformat(f"{self.day}T{self.start}")

    def end_dt(self) -> datetime:
        return datetime.fromisoformat(f"{self.day}T{self.end}")

    def overlaps(self, other: "Task") -> bool:
        if self.day != other.day:
            return False
        return self.start_dt() < other.end_dt() and other.start_dt() < self.end_dt()

    def display(self) -> str:
        day_label = _day_label(self.day)
        return f"[{self.task_id}] {self.title} — {day_label}, {self.start}–{self.end}"


# ── Helpers ────────────────────────────────────────────────────────────────

WORK_START = 9   # 09:00
WORK_END = 23    # 23:00  (allows evening scheduling up to 11 PM)
DEFAULT_DURATION = 60  # minutes


def _day_label(iso: str) -> str:
    d = date.fromisoformat(iso)
    today = date.today()
    if d == today:
        return f"Today ({d.strftime('%A, %b %d')})"
    if d == today + timedelta(days=1):
        return f"Tomorrow ({d.strftime('%A, %b %d')})"
    return d.strftime("%A, %b %d")


def _hm(dt: datetime) -> str:
    return dt.strftime("%H:%M")


def _slots_on_day(iso_day: str, duration_min: int) -> list[tuple[str, str]]:
    """Return all candidate (start, end) pairs within working hours."""
    base = datetime.fromisoformat(f"{iso_day}T{WORK_START:02d}:00")
    end_limit = datetime.fromisoformat(f"{iso_day}T{WORK_END:02d}:00")
    step = timedelta(minutes=30)
    dur = timedelta(minutes=duration_min)
    slots = []
    current = base
    while current + dur <= end_limit:
        slots.append((_hm(current), _hm(current + dur)))
        current += step
    return slots


# ── Main engine ────────────────────────────────────────────────────────────

class SchedulerEngine:
    def __init__(self):
        self._tasks: list[Task] = []
        self._counter: int = 0

    # ── Internal ───────────────────────────────────────────────────

    def _next_id(self) -> int:
        self._counter += 1
        return self._counter

    def _conflicts_with(self, candidate: Task) -> list[Task]:
        return [t for t in self._tasks if t.overlaps(candidate)]

    def _find_free_slot(
        self,
        iso_day: str,
        duration_min: int,
        preferred_start: Optional[str] = None,
    ) -> Optional[tuple[str, str]]:
        """
        Find first free (start, end) slot.
        If preferred_start ('HH:MM') is given, search from that time onward
        instead of from WORK_START.
        """
        all_slots = _slots_on_day(iso_day, duration_min)

        if preferred_start:
            # Keep only slots at or after the preferred time
            filtered = [s for s in all_slots if s[0] >= preferred_start]
            # If nothing fits after preferred time, fall back to any free slot
            search_order = filtered if filtered else all_slots
        else:
            search_order = all_slots

        for start, end in search_order:
            probe = Task("probe", iso_day, start, end)
            if not self._conflicts_with(probe):
                return start, end
        return None

    # ── Public API ─────────────────────────────────────────────────

    def add_task(
        self,
        title: str,
        day: Optional[str],
        duration_minutes: Optional[int],
        preferred_start: Optional[str] = None,
    ) -> dict:
        """
        Returns a result dict:
          status: "added" | "no_slot"
          task: Task | None
          conflict_with: list[Task]
          suggested_start: str | None
          suggested_end: str | None
          day: str | None
        """
        if not day:
            day = date.today().isoformat()

        dur = duration_minutes or DEFAULT_DURATION

        # Try first free slot at/after preferred_start (or from WORK_START)
        slot = self._find_free_slot(day, dur, preferred_start)
        if slot is None:
            return {
                "status": "no_slot",
                "task": None,
                "conflict_with": [],
                "suggested_start": None,
                "suggested_end": None,
                "day": day,
            }

        start, end = slot
        task = Task(title, day, start, end, task_id=self._next_id())
        self._tasks.append(task)
        return {
            "status": "added",
            "task": task,
            "conflict_with": [],
            "suggested_start": None,
            "suggested_end": None,
            "day": day,
        }

    def remove_task(self, title_keyword: str) -> dict:
        """Remove first task whose title contains the keyword (case-insensitive)."""
        kw = title_keyword.lower()
        for i, t in enumerate(self._tasks):
            if kw in t.title.lower():
                removed = self._tasks.pop(i)
                return {"status": "removed", "task": removed}
        return {"status": "not_found", "task": None}

    def reschedule_task(
        self,
        title_keyword: str,
        new_day: Optional[str],
        duration_minutes: Optional[int],
        preferred_start: Optional[str] = None,
    ) -> dict:
        """Move matching task to new_day (keeps same duration if not specified)."""
        kw = title_keyword.lower()
        for i, t in enumerate(self._tasks):
            if kw in t.title.lower():
                old_task = t
                # Compute original duration
                orig_dur = int(
                    (old_task.end_dt() - old_task.start_dt()).total_seconds() / 60
                )
                dur = duration_minutes or orig_dur
                day = new_day or old_task.day

                # Temporarily remove so it doesn't block itself
                self._tasks.pop(i)
                slot = self._find_free_slot(day, dur, preferred_start)
                if slot is None:
                    self._tasks.insert(i, old_task)  # put back
                    return {"status": "no_slot", "task": None, "old_task": old_task}

                start, end = slot
                new_task = Task(old_task.title, day, start, end, task_id=old_task.task_id)
                self._tasks.insert(i, new_task)
                return {"status": "rescheduled", "task": new_task, "old_task": old_task}

        return {"status": "not_found", "task": None, "old_task": None}

    def get_schedule(self, day: Optional[str] = None) -> list[Task]:
        """Return tasks sorted by day + start time. Filter by day if given."""
        tasks = self._tasks
        if day:
            tasks = [t for t in tasks if t.day == day]
        return sorted(tasks, key=lambda t: (t.day, t.start))

    def all_tasks(self) -> list[Task]:
        return sorted(self._tasks, key=lambda t: (t.day, t.start))

    def clear(self):
        self._tasks = []
        self._counter = 0
