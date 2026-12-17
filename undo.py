"""
undo.py
Undo for data preparation: a copy of the data is kept after every recorded step (recipe.py), so the last
step can be taken back. Copies are made once per step, not on every rerun, and their total size is capped
so the history fits on a laptop and on Streamlit Community Cloud.
"""

import pandas as pd
import streamlit as st
from session_state import working_data

MAX_UNDO_STEPS = 5                 # how many steps can be undone in a row
MAX_HISTORY_BYTES = 200 * 1024**2  # total size of the kept copies (200 MB)


def _size(df: pd.DataFrame) -> int:
    # Memory used by the data, in bytes
    return int(df.memory_usage(deep=True).sum())


def checkpoint() -> None:
    # Keep a copy of the data whenever a new step has been recorded since the last copy.
    # Called at the start of every run (and before an undo), so a step applied in the previous run is captured.
    data = working_data()
    if data is None:
        return
    df, recipe, history = data.df, data.recipe, data.undo_history
    if history and history[-1]["steps"] == len(recipe):
        return
    size = _size(df)
    if size > MAX_HISTORY_BYTES:
        # Too large to copy: nothing before this point can be restored
        history.clear()
        history.append({"steps": len(recipe), "df": None, "recipe": list(recipe), "bytes": 0})
        return
    history.append({"steps": len(recipe), "df": df.copy(), "recipe": list(recipe), "bytes": size})
    # Forget the oldest copies beyond the step limit or the size budget (the current state is always kept)
    while len(history) > MAX_UNDO_STEPS + 1 or sum(h["bytes"] for h in history) > MAX_HISTORY_BYTES:
        history.pop(0)


def can_undo() -> bool:
    data = working_data()
    history = data.undo_history if data is not None else []
    return len(history) >= 2 and history[-2]["df"] is not None


def undo_last_step() -> None:
    # Button callback: runs before the page, so every section sees the restored data
    checkpoint()
    if not can_undo():
        return
    data = working_data()
    history = data.undo_history
    undone = [step["label"] for step in history[-1]["recipe"][len(history[-2]["recipe"]):]]
    history.pop()
    # Work on a copy, so later in-place changes don't alter the kept copy
    data.df = history[-1]["df"].copy()
    data.recipe = list(history[-1]["recipe"])
    st.session_state['undo_message'] = "Undone: " + "; ".join(undone)


def show_steps_panel() -> None:
    # Sidebar: the steps applied to the data so far, with Undo
    data = working_data()
    recipe, history = data.recipe, data.undo_history
    with st.sidebar:
        st.markdown("### Steps Applied")
        message = st.session_state.pop('undo_message', None)
        if message:
            st.success(message)
        if not recipe:
            st.caption("No changes yet. Every change you make to the data is listed here and can be undone.")
            return
        shown = recipe[-10:]
        if len(recipe) > len(shown):
            st.caption(f"… {len(recipe) - len(shown)} earlier steps")
        st.markdown("\n".join(f"{i}. {step['label']}" for i, step in enumerate(shown, start=len(recipe) - len(shown) + 1)))
        if can_undo():
            st.button("Undo Last Step", on_click=undo_last_step, use_container_width=True, key="undo_last_step",
                      help=f"Restores the data as it was before the last step. Up to {MAX_UNDO_STEPS} steps can be undone in a row.")
        elif history and history[-1]["df"] is None:
            st.caption("Undo isn't available: the data is too large to keep copies of it.")
        else:
            st.caption("Nothing more to undo.")
