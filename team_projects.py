"""
team_projects.py
Shared projects: open a project of the current team (start page) and save the current work to the team (end of the page).
team_store.py does the storage and checks every permission; project_file.py reads and writes the project file itself.
"""

import io
from collections.abc import Callable
from datetime import datetime
from typing import TypedDict

import streamlit as st

import team_store
from project_file import ProjectError, load_project, project_bytes
from team_store import StoreError


class User(TypedDict):
    # The signed-in person (login.current_user)
    email: str
    name: str


class Team(TypedDict):
    # The team chosen in the sidebar (teams_ui.show_teams); the database row has more columns, these are the ones used
    id: str
    name: str
    role: str               # "owner" or "member": both may open and save projects


class TeamProject(TypedDict):
    # One row of the "projects" table (supabase_setup.sql): describes a saved project, the file itself is in Storage.
    # st.session_state['team_project'] holds the row of the project that is open now
    id: str
    team_id: str
    name: str
    file_path: str
    size_bytes: int
    version: int            # goes up by one on every save; an older number means a teammate saved in between
    created_by: str
    created_at: str
    updated_by: str
    updated_at: str         # ISO date and time


def _describe(project: TeamProject) -> str:
    # The text of one project in the list, e.g. "Churn study (version 3, saved by a@b.com on 15 Dec 2026)"
    day = datetime.fromisoformat(project["updated_at"]).strftime("%d %b %Y")
    return f"{project['name']} (version {project['version']}, saved by {project['updated_by']} on {day})"


def show_open_project(user: User, team: Team | None) -> None:
    # Start page, while no data is loaded: choose one of the team's projects and open it
    if team is None or st.session_state.get("df") is not None:      # df is set when a file was loaded earlier in this run
        return
    st.markdown("#### Team projects")
    try:
        # Read again on every run of the start page, not kept in the session like the team list: every save moves the
        # project's file, so an old row would point to a file that no longer exists
        projects: list[TeamProject] = team_store.get_store().projects(team["id"], user["email"])
    except StoreError as e:
        st.warning(str(e))
        return
    if not projects:
        st.caption("Your team has no saved projects yet. Load some data, then save it to the team at the end of the page.")
        return

    by_id = {p["id"]: p for p in projects}
    chosen: str | None = st.selectbox("Open a team project", list(by_id), index=None, key="open_team_project",
                                      format_func=lambda i: _describe(by_id[i]), placeholder="Choose a project")
    if not st.button("Open project", key="open_team_project_apply", disabled=chosen is None):
        return
    project = by_id[chosen]
    try:
        data = team_store.get_store().load_project(team["id"], user["email"], project)
        df, schema, recipe = load_project(io.BytesIO(data))
    except StoreError as e:
        st.error(str(e))
        return
    except ProjectError as e:
        st.error(f"This project can't be opened: {e}.")
        return
    ss = st.session_state
    ss["df"], ss["input_schema"], ss["recipe"] = df, schema, recipe
    ss["team_project"] = project
    ss["project_message"] = (f"Team project opened: {len(df):,} rows × {df.shape[1]:,} columns and {len(recipe)} recorded steps. "
                             "Split the data and train a model to continue.")
    st.rerun()


def _save(action: Callable[[bytes], TeamProject], message: str) -> None:
    # action: stores the project file it is given and returns the saved project's row
    # A refused save is shown as an error and the page goes on: the work is kept, and the name box below the
    # "Save new version" button is still drawn, so it can be saved under a new name straight away
    ss = st.session_state
    try:
        project = action(project_bytes(ss["df"], ss["input_schema"], ss["recipe"]))
    except StoreError as e:
        st.error(str(e))
        return
    except ProjectError as e:
        st.error(f"This project can't be saved: {e}.")
        return
    ss["team_project"] = project        # now the open project, so the next save builds on the version just saved
    ss["team_project_message"] = message
    ss["clear_project_name"] = True
    st.rerun()


def show_save_project(user: User, team: Team | None) -> None:
    # End of the page, while data is loaded: save a new version of the open project, or save as a new one
    if team is None:
        return
    ss = st.session_state
    st.markdown("#### Save to your team")
    # st.text, not markdown: names are typed by teammates, and markdown would turn them into links or images
    st.text(f"Team: {team['name']}")
    message: str | None = ss.pop("team_project_message", None)
    if message:
        st.success(message)

    # A project of another team can't be updated from here (the user may have switched teams since opening it)
    current: TeamProject | None = ss.get("team_project")
    if current is not None and current["team_id"] != team["id"]:
        current = None

    if current is not None:
        st.text(f"Open project: {current['name']} (version {current['version']})")
        if st.button("Save new version", key="save_team_version", type="primary",
                     help="Replaces the team's copy. It is refused if a teammate saved after you opened it."):
            _save(lambda data: team_store.get_store().overwrite_project(team["id"], user["email"], current, data),
                  f"Saved version {current['version'] + 1} for your team.")

    if ss.pop("clear_project_name", False):     # a text box can only be emptied before it is drawn
        ss["new_project_name"] = ""
    name = st.text_input("Save as a new team project", key="new_project_name", placeholder="Project name", max_chars=80,
                         help="Every member of the team can open it. It contains the data and the recorded steps, not the trained model.")
    if st.button("Save as new project", key="save_team_project", disabled=not name.strip()):
        _save(lambda data: team_store.get_store().save_new_project(team["id"], user["email"], name, data),
              "Saved as a new team project.")
