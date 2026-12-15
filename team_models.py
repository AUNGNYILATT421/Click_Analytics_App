"""
team_models.py
Shared models: save the trained model to the current team (end of the page), and use a teammate's model to predict
new rows without loading the training data (start page).

Loading a model file (a pickle) can run code stored in it. That is why there is no way to upload a model: only files
this server wrote itself (model_building.model_bytes), kept in the private team storage, are ever loaded back.
"""

import io
import logging
from datetime import datetime
from typing import Any, TypedDict

import joblib
import streamlit as st

import team_store
from model_building import model_bundle, model_bytes
from prediction import predict_file, predict_one
from recipe import feature_sources
from team_projects import Team, User
from team_store import StoreError


class TeamModel(TypedDict):
    # One row of the "models" table (supabase_setup.sql): describes a saved model, the file itself is in Storage
    id: str
    team_id: str
    name: str
    project_name: str | None    # the team project that was open when the model was saved
    problem_type: str           # "Classification" or "Regression"
    target: str                 # the column the model predicts
    metric: str | None          # what the model was optimised for, e.g. "Accuracy"
    score: float | None         # its best validation score for that metric (not the test score)
    file_path: str
    size_bytes: int
    trained_by: str
    trained_at: str             # ISO date and time


class OpenedModel(TypedDict):
    # st.session_state['team_model']: the team model in use on the start page
    record: TeamModel
    bundle: dict[str, Any]      # the contents of the file, see model_building.model_bundle


def _describe(model: TeamModel) -> str:
    # The text of one model in the list, e.g. "Churn v1: predicts Churn, validation Accuracy 0.91 (a@b.com, 15 Dec 2026)"
    day = datetime.fromisoformat(model["trained_at"]).strftime("%d %b %Y")
    score = f", validation {model['metric']} {model['score']:,.4g}" if model["score"] is not None else ""
    return f"{model['name']}: predicts {model['target']}{score} ({model['trained_by']}, {day})"


def _open(user: User, team: Team, record: TeamModel) -> OpenedModel | None:
    # Returns the model ready to use, or None after showing why it can't be used
    try:
        bundle = joblib.load(io.BytesIO(team_store.get_store().load_model(team["id"], user["email"], record)))
    except StoreError as e:
        st.error(str(e))
        return None
    except Exception:
        # A damaged file, or one written with package versions this server no longer has
        logging.exception("A team model couldn't be loaded")
        st.error("This model can't be opened. It may have been saved by a different version of the app: train and save it again.")
        return None
    return {"record": record, "bundle": bundle}


def show_use_model(user: User, team: Team | None) -> None:
    # Start page, while no data is loaded: choose one of the team's models and predict new rows with it
    ss = st.session_state
    if team is None or ss.get("df") is not None:        # df is set when a file was loaded earlier in this run
        return
    st.markdown("#### Team models")
    try:
        models: list[TeamModel] = team_store.get_store().models(team["id"], user["email"])
    except StoreError as e:
        st.warning(str(e))
        return
    if not models:
        st.caption("Your team has no saved models yet. Train a model, then save it to the team at the end of the page.")
        return

    by_id = {m["id"]: m for m in models}
    chosen: str | None = st.selectbox("Use a team model", list(by_id), index=None, key="use_team_model",
                                      format_func=lambda i: _describe(by_id[i]), placeholder="Choose a model")
    if st.button("Use model", key="use_team_model_apply", disabled=chosen is None):
        ss["team_model"] = _open(user, team, by_id[chosen])     # one at a time, so models don't fill the memory

    opened: OpenedModel | None = ss.get("team_model")
    if opened is None or opened["record"]["team_id"] != team["id"]:     # the user may have switched teams
        return
    bundle = opened["bundle"]
    # st.text, not markdown: names are typed by teammates, and markdown would turn them into links or images
    st.text(f"Model in use: {opened['record']['name']}")
    # Features built from the target itself can't be computed for new rows (as in prediction.show_prediction)
    sources = feature_sources(bundle["recipe"], list(bundle["input_schema"]))
    from_target = [str(c) for c in bundle["model_columns"] if bundle["target"] in sources.get(str(c), set())]
    inputs = (bundle["model"], bundle["needed_inputs"], bundle["input_schema"], bundle["recipe"], bundle["model_columns"],
              bundle["target"], from_target, bundle["problem_type"])
    one_tab, file_tab = st.tabs(["One row", "Many rows (file)"])
    with one_tab:
        # No "Why this prediction?" chart here: it needs typical values of the training data, which the model file doesn't hold
        predict_one(*inputs, key_prefix=f"team_input_{opened['record']['id']}")
    with file_tab:
        predict_file(*inputs)


def _validation_score() -> float | None:
    # The selected model's score in the leaderboard (model_building.automl_leaderboard)
    board = st.session_state.get("automl_leaderboard")
    if board is None or board.empty:
        return None
    selected = board[board["Model"].str.endswith("(selected)")]
    return float(selected.iloc[0, 1]) if len(selected) else None


def show_save_model(user: User, team: Team | None) -> None:
    # End of the page, while data is loaded: save the trained model to the team
    ss = st.session_state
    ss.pop("team_model", None)      # a team model used on the start page isn't needed any more: free its memory
    trained = ss.get("trained_model") if ss.get("trained_model_bool") else None
    if team is None or trained is None:
        return
    message: str | None = ss.pop("team_model_message", None)
    if message:
        st.success(message)
    if ss.pop("clear_model_name", False):       # a text box can only be emptied before it is drawn
        ss["new_model_name"] = ""
    name = st.text_input("Save the trained model to your team", key="new_model_name", placeholder="Model name", max_chars=80,
                         help="Every member of the team can use it to predict new rows. It includes the recorded preparation "
                              "steps, but not the training rows.")
    if not st.button("Save model", key="save_team_model", disabled=not name.strip()):
        return
    bundle = model_bundle(trained)
    project = ss.get("team_project")
    try:
        with st.spinner("Saving the model..."):
            team_store.get_store().save_model(
                team["id"], user["email"], name, model_bytes(bundle), bundle["problem_type"], str(bundle["target"]),
                metric=ss["trained_settings"][0], score=_validation_score(),
                project_name=project["name"] if project and project["team_id"] == team["id"] else None)
    except StoreError as e:
        st.error(str(e))
        return
    ss["team_model_message"] = "Saved the model for your team. They can use it from the start page, under Team models."
    ss["clear_model_name"] = True
    st.rerun()
