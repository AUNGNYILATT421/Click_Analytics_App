# guide.py
# Workflow guide in the sidebar: the usual order of the steps, which ones are done, and a suggested next step.
# It only guides; every section stays available on the page.

import pandas as pd
import streamlit as st
from typing import NamedTuple


class GuideStep(NamedTuple):
    # One line of the Workflow Guide
    name: str             # e.g. "Split the data"
    where: str            # the section(s) of the page where it is done
    done: bool | None     # True = done, False = still to do, None = optional step


def _no_missing(df: pd.DataFrame) -> bool:
    # Cached until the data changes (every change records a step), so wide data isn't scanned on every click
    key = (tuple(step["label"] for step in st.session_state.get('recipe') or []), df.shape)
    saved = st.session_state.get('guide_no_missing')
    if saved is None or saved[0] != key:
        saved = (key, not df.isna().any().any())
        st.session_state['guide_no_missing'] = saved
    return saved[1]


def guide_steps() -> list[GuideStep]:
    ss = st.session_state
    df = ss.get('df')
    loaded = df is not None
    is_split = loaded and ss.get('split') is not None     # preparation happens after the split (training rows only)
    trained = bool(ss.get('trained_model_bool')) and ss.get('trained_model') is not None
    metrics = ss.get('metrics_df')
    return [
        GuideStep("Load data", "Getting Started", loaded),
        GuideStep("Check the data", "Data Check", None),
        GuideStep("Split the data", "Data Splitting", is_split),
        GuideStep("Explore the training rows", "Exploratory Data Analysis", None),
        GuideStep("Handle missing values", "Missing Values", is_split and _no_missing(df)),
        GuideStep("Prepare features", "Encoding, Scaling, Transformation, Feature Engineering",
                  is_split and all(pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t) for t in df.dtypes)),
        GuideStep("Train a model", "Building the Model", trained),
        GuideStep("Evaluate it", "Evaluation", trained and metrics is not None and not metrics.empty),
        GuideStep("Predict new data", "Prediction", None),
    ]


def show_guide() -> None:
    # Drawn at the end of the run, so steps finished in this run are already ticked
    steps = guide_steps()
    icons = {True: "✓", False: "○", None: "○"}
    with st.sidebar:
        st.markdown("### Workflow Guide")
        st.markdown("\n".join(f"{i}. {icons[done]} {name}{' (optional)' if done is None else ''}" for i, (name, _, done) in enumerate(steps, start=1)))
        next_step = next(((name, where) for name, where, done in steps if done is False), None)
        if next_step:
            st.info(f"**Suggested next:** {next_step[0].lower()}, in **{next_step[1]}**.")
        else:
            st.success("All the main steps are done. You can still go back to any section.")
        st.caption("✓ done · ○ to do. A guide only: you can use any section at any time.")
        st.divider()
