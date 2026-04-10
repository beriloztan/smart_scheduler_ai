"""
AI-Based Smart Scheduler — Streamlit Application
Run with:  streamlit run app.py
"""

import os
import pickle
import sys

import pandas as pd
import streamlit as st

# ── Import local modules ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from nlp.entity_extractor import extract_entities
from scheduler.engine import SchedulerEngine

# ── Model path ───────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(BASE_DIR, "model", "intent_model.pkl")


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Smart Scheduler",
    page_icon="📅",
    layout="centered",
)

# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


# ── Session state init ────────────────────────────────────────────────────────
if "scheduler" not in st.session_state:
    st.session_state.scheduler = SchedulerEngine()

if "history" not in st.session_state:
    st.session_state.history = []   # list of result dicts for display

scheduler: SchedulerEngine = st.session_state.scheduler


# ── Helper: classify intent ───────────────────────────────────────────────────
INTENT_LABELS = {
    "add_task": "Add Task",
    "show_schedule": "Show Schedule",
    "remove_task": "Remove Task",
    "reschedule_task": "Reschedule Task",
}


def classify(text: str, model) -> tuple[str, float]:
    """Return (intent_label, confidence_0_to_1)."""
    proba = model.predict_proba([text.lower()])[0]
    classes = model.classes_
    idx = proba.argmax()
    return classes[idx], float(proba[idx])


# ── Helper: process user input ────────────────────────────────────────────────

def process_input(user_text: str, model) -> dict:
    intent, confidence = classify(user_text, model)
    entities = extract_entities(user_text)
    result = {
        "user_text": user_text,
        "intent": intent,
        "confidence": confidence,
        "entities": entities,
        "action_result": None,
        "message": "",
        "status": "ok",
    }

    if intent == "add_task":
        action = scheduler.add_task(
            title=entities["title"] or "Task",
            day=entities["day"],
            duration_minutes=entities["duration_minutes"],
            preferred_start=entities.get("time"),
        )
        result["action_result"] = action
        if action["status"] == "added":
            t = action["task"]
            result["message"] = (
                f"Task **{t.title}** added on {t.day} from {t.start} to {t.end}."
            )
        elif action["status"] == "no_slot":
            result["message"] = (
                "No free slot found on that day within working hours (09:00–23:00)."
            )
            result["status"] = "warning"

    elif intent == "show_schedule":
        tasks = scheduler.all_tasks()
        result["action_result"] = tasks
        if tasks:
            result["message"] = f"You have **{len(tasks)}** task(s) scheduled."
        else:
            result["message"] = "Your schedule is empty."

    elif intent == "remove_task":
        kw = entities["title"] or "task"
        action = scheduler.remove_task(kw)
        result["action_result"] = action
        if action["status"] == "removed":
            result["message"] = f"Task **{action['task'].title}** has been removed."
        else:
            result["message"] = (
                f"No task matching **\"{kw}\"** was found in your schedule."
            )
            result["status"] = "warning"

    elif intent == "reschedule_task":
        kw = entities["title"] or "task"
        action = scheduler.reschedule_task(
            title_keyword=kw,
            new_day=entities["day"],
            duration_minutes=entities["duration_minutes"],
            preferred_start=entities.get("time"),
        )
        result["action_result"] = action
        if action["status"] == "rescheduled":
            t = action["task"]
            old = action["old_task"]
            result["message"] = (
                f"Task **{t.title}** moved from {old.day} {old.start} "
                f"to {t.day} {t.start}–{t.end}."
            )
        elif action["status"] == "not_found":
            result["message"] = (
                f"No task matching **\"{kw}\"** was found."
            )
            result["status"] = "warning"
        else:
            result["message"] = "No free slot found for rescheduling."
            result["status"] = "warning"

    return result


# ── UI ────────────────────────────────────────────────────────────────────────

st.title("📅 AI-Based Smart Scheduler")
st.caption(
    "Type a natural English sentence to add, view, remove, or reschedule tasks."
)

model = load_model()

if model is None:
    st.error(
        "Model not found. Please run `python model/train_model.py` first to train "
        "the intent classifier."
    )
    st.stop()

# ── Input form ────────────────────────────────────────────────────────────────
with st.form("input_form", clear_on_submit=True):
    user_input = st.text_input(
        "Your request:",
        placeholder='e.g. "I need to study machine learning for 2 hours tomorrow"',
    )
    submitted = st.form_submit_button("Process", type="primary")

if submitted and user_input.strip():
    result = process_input(user_input.strip(), model)
    st.session_state.history.insert(0, result)

# ── Latest result panel ───────────────────────────────────────────────────────
if st.session_state.history:
    latest = st.session_state.history[0]

    st.divider()
    st.subheader("Result")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Intent", INTENT_LABELS.get(latest["intent"], latest["intent"]))
    with col2:
        pct = round(latest["confidence"] * 100, 1)
        st.metric("Confidence", f"{pct}%")

    # Confidence progress bar
    bar_color = "green" if pct >= 70 else "orange" if pct >= 50 else "red"
    st.progress(latest["confidence"], text=f"Model certainty: {pct}%")

    # Extracted entities
    ent = latest["entities"]
    with st.expander("Extracted Entities", expanded=True):
        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.metric("Title", ent["title"] or "—")
        ec2.metric("Day", ent["day"] or "—")
        ec3.metric("Time", ent.get("time") or "—")
        dur = ent["duration_minutes"]
        ec4.metric("Duration", f"{dur} min" if dur else "—")

    # Action message
    if latest["status"] == "warning":
        st.warning(latest["message"])
    else:
        st.success(latest["message"])

    # Show schedule table if applicable
    if latest["intent"] == "show_schedule":
        tasks = latest["action_result"]
        if tasks:
            rows = [
                {
                    "ID": t.task_id,
                    "Title": t.title,
                    "Day": t.day,
                    "Start": t.start,
                    "End": t.end,
                }
                for t in tasks
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ── Sidebar: live schedule ────────────────────────────────────────────────────
st.sidebar.header("Current Schedule")
all_tasks = scheduler.all_tasks()
if all_tasks:
    for t in all_tasks:
        st.sidebar.markdown(
            f"**{t.title}**  \n{t.day} • {t.start}–{t.end}"
        )
        st.sidebar.divider()
else:
    st.sidebar.info("No tasks scheduled yet.")

if st.sidebar.button("Clear all tasks"):
    scheduler.clear()
    st.session_state.history = []
    st.rerun()

# ── Conversation history ──────────────────────────────────────────────────────
if len(st.session_state.history) > 1:
    st.divider()
    with st.expander("Conversation History", expanded=False):
        for i, r in enumerate(st.session_state.history[1:], start=1):
            intent_label = INTENT_LABELS.get(r["intent"], r["intent"])
            pct = round(r["confidence"] * 100, 1)
            st.markdown(
                f"**{i}.** _{r['user_text']}_  \n"
                f"Intent: `{intent_label}` ({pct}%) — {r['message']}"
            )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "AI Smart Scheduler | NLP Assignment Project | "
    "Model: TF-IDF + Logistic Regression"
)
