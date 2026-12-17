# Shared projects, clicked through the real app against the fake team storage: save to the team, open, save a new version.
# The signed-in test user is tester@example.com (conftest.py); a teammate is played by calling the storage directly.
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from conftest import delete_columns, errors, new_app, titanic_like
from project_file import project_bytes
from recipe import build_input_schema
from team_store import TeamStore

ME, FRIEND, OTHER = "tester@example.com", "friend@example.com", "other@example.com"


@pytest.fixture
def team_id(fake_team_storage: TeamStore) -> str:
    team = fake_team_storage.create_team("Data Club", ME)
    fake_team_storage.add_member(team["id"], ME, FRIEND)
    return team["id"]


def project_file(df: pd.DataFrame) -> bytes:
    return project_bytes(df, build_input_schema(df), [])


def save_as_new(at: AppTest, name: str) -> None:
    at.text_input(key="new_project_name").input(name).run()
    at.button(key="save_team_project").click().run()


def open_project(at: AppTest, project_id: str) -> None:
    at.selectbox(key="open_team_project").select(project_id).run()
    at.button(key="open_team_project_apply").click().run()


def has_button(at: AppTest, key: str) -> bool:
    return any(b.key == key for b in at.button)


def test_a_saved_project_opens_again_with_its_data_and_steps(fake_team_storage: TeamStore, team_id: str) -> None:
    at = new_app(titanic_like())
    delete_columns(at, ["PassengerId", "Name"])
    save_as_new(at, "Titanic study")
    assert not errors(at) and at.session_state["team_project"]["version"] == 1
    assert at.text_input(key="new_project_name").value == ""

    again = new_app()
    open_project(again, at.session_state["team_project"]["id"])
    assert not errors(again)
    pd.testing.assert_frame_equal(again.session_state["working_data"].df, at.session_state["working_data"].df)
    assert [s["label"] for s in again.session_state["working_data"].recipe] == [s["label"] for s in at.session_state["working_data"].recipe]
    assert not [s for s in again.selectbox if s.key == "open_team_project"]     # only offered while no data is loaded


def test_saving_again_makes_a_new_version(fake_team_storage: TeamStore, team_id: str) -> None:
    at = new_app(titanic_like())
    save_as_new(at, "Titanic study")
    delete_columns(at, ["Cabin"])
    at.button(key="save_team_version").click().run()
    rows = fake_team_storage.projects(team_id, FRIEND)
    assert [(r["name"], r["version"]) for r in rows] == [("Titanic study", 2)]
    again = new_app()
    open_project(again, rows[0]["id"])
    assert "Cabin" not in again.session_state["working_data"].df.columns


def test_a_teammates_newer_version_is_never_overwritten(fake_team_storage: TeamStore, team_id: str) -> None:
    at = new_app(titanic_like())
    save_as_new(at, "Titanic study")
    theirs = project_file(titanic_like().head(50))
    fake_team_storage.overwrite_project(team_id, FRIEND, at.session_state["team_project"], theirs)

    at.button(key="save_team_version").click().run()
    assert any("saved this project after you opened it" in e.value for e in at.error)
    [row] = fake_team_storage.projects(team_id, ME)
    assert fake_team_storage.load_project(team_id, ME, row) == theirs
    # The refused work is still on the page and can be saved under another name
    assert len(at.session_state["working_data"].df) == 600
    save_as_new(at, "Titanic study (mine)")
    assert not errors(at) and len(fake_team_storage.projects(team_id, ME)) == 2


def test_opening_gets_the_latest_version(fake_team_storage: TeamStore, team_id: str) -> None:
    # The list was drawn before a teammate saved, so the row it was drawn from points to a deleted file
    row = fake_team_storage.save_new_project(team_id, FRIEND, "Shared", project_file(titanic_like()))
    at = new_app()
    fake_team_storage.overwrite_project(team_id, FRIEND, row, project_file(titanic_like().head(50)))
    open_project(at, row["id"])
    assert not errors(at) and len(at.session_state["working_data"].df) == 50 and at.session_state["team_project"]["version"] == 2


def test_a_name_already_used_is_refused(fake_team_storage: TeamStore, team_id: str) -> None:
    fake_team_storage.save_new_project(team_id, FRIEND, "Shared", project_file(titanic_like()))
    at = new_app(titanic_like())
    save_as_new(at, "Shared")
    assert any("already used" in e.value for e in at.error) and "team_project" not in at.session_state


def test_a_removed_member_can_no_longer_save(fake_team_storage: TeamStore) -> None:
    team = fake_team_storage.create_team("Their Team", OTHER)
    fake_team_storage.add_member(team["id"], OTHER, ME)
    at = new_app(titanic_like())
    fake_team_storage.remove_member(team["id"], OTHER, ME)      # while the app is open, so the buttons are still there
    save_as_new(at, "Sneaky")
    assert any("not a member" in e.value for e in at.error)
    assert fake_team_storage.projects(team["id"], OTHER) == []


def test_after_switching_teams_the_open_project_cant_be_updated(fake_team_storage: TeamStore, team_id: str) -> None:
    second = fake_team_storage.create_team("Second Team", ME)
    at = new_app(titanic_like())
    save_as_new(at, "Titanic study")
    assert has_button(at, "save_team_version")
    at.selectbox(key="team_id").select(second["id"]).run()
    assert not has_button(at, "save_team_version") and has_button(at, "save_team_project")


def test_a_damaged_project_is_explained(fake_team_storage: TeamStore, team_id: str) -> None:
    row = fake_team_storage.save_new_project(team_id, FRIEND, "Broken", b"not a zip")
    at = new_app()
    open_project(at, row["id"])
    assert any("can't be opened" in e.value for e in at.error) and at.session_state["working_data"] is None


def test_without_a_team_nothing_about_projects_is_shown() -> None:
    at = new_app(titanic_like())
    assert not has_button(at, "save_team_project") and not errors(at)
