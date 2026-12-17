# The Team part of the sidebar, clicked through the real app (AppTest) against the fake team storage.
# The signed-in test user is tester@example.com (conftest.py).

import pytest
from streamlit.testing.v1 import AppTest

import team_store
from conftest import APP, button, errors, new_app, titanic_like
from team_store import TeamStore

ME, OTHER = "tester@example.com", "other@example.com"


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def sidebar_text(at: AppTest) -> str:
    return " ".join([m.value for m in at.sidebar.markdown] + [t.value for t in at.sidebar.text])


def success(at: AppTest) -> list[str]:
    return [s.value for s in at.sidebar.success]


def type_and_click(at: AppTest, box: str, text: str, button: str) -> None:
    at.text_input(key=box).input(text).run()
    at.button(key=button).click().run()


def test_a_new_user_creates_a_team_and_becomes_its_owner() -> None:
    at = run_app()
    assert any("not in a team yet" in c.value for c in at.sidebar.caption)
    type_and_click(at, "new_team_name", "Data Club", "create_team")
    assert not errors(at)
    assert success(at) == ["Created the team Data Club."]
    assert at.selectbox(key="team_id").options == ["Data Club (owner)"]
    assert at.text_input(key="new_team_name").value == ""          # cleared after success
    assert "tester@example.com (owner)" in sidebar_text(at)


def test_the_owner_adds_and_removes_members(fake_team_storage: TeamStore) -> None:
    fake_team_storage.create_team("Data Club", ME)
    at = run_app()
    type_and_click(at, "new_member_email", "Friend@Example.com", "add_member")
    assert success(at) == ["Added friend@example.com."]
    assert "friend@example.com" in sidebar_text(at)
    at.selectbox(key="remove_member_email").select("friend@example.com").run()
    at.button(key="remove_member").click().run()
    assert success(at) == ["Removed friend@example.com."]
    assert "friend@example.com" not in sidebar_text(at)


def test_a_wrong_email_is_explained_and_kept_for_correction(fake_team_storage: TeamStore) -> None:
    fake_team_storage.create_team("Data Club", ME)
    at = run_app()
    type_and_click(at, "new_member_email", "not-an-email", "add_member")
    assert any("doesn't look like an email" in e.value for e in at.sidebar.error)
    assert at.text_input(key="new_member_email").value == "not-an-email"


def test_a_member_sees_the_team_cannot_manage_it_and_can_leave(fake_team_storage: TeamStore) -> None:
    team = fake_team_storage.create_team("Their Team", OTHER)
    fake_team_storage.add_member(team["id"], OTHER, ME)
    at = run_app()
    assert at.selectbox(key="team_id").options == ["Their Team"]   # no "(owner)"
    assert not [b for b in at.button if b.key in ("add_member", "remove_member", "delete_team", "create_team")]
    assert at.button(key="leave_team").disabled                    # needs the confirmation tick first
    at.checkbox(key=f"confirm_leave_{team['id']}").check().run()
    at.button(key="leave_team").click().run()
    assert success(at) == ["You left Their Team."]
    assert at.button(key="create_team")                            # without a team, creating one is possible again
    assert fake_team_storage.teams_for(ME) == []


def test_the_owner_deletes_the_team_after_confirming(fake_team_storage: TeamStore) -> None:
    team = fake_team_storage.create_team("Data Club", ME)
    at = run_app()
    assert at.button(key="delete_team").disabled
    at.checkbox(key=f"confirm_delete_{team['id']}").check().run()
    at.button(key="delete_team").click().run()
    assert success(at) == ["Deleted the team Data Club."]
    assert fake_team_storage.teams_for(ME) == []


def test_refresh_shows_a_team_someone_else_added_me_to(fake_team_storage: TeamStore) -> None:
    at = run_app()
    team = fake_team_storage.create_team("New Team", OTHER)
    fake_team_storage.add_member(team["id"], OTHER, ME)
    at.run()
    assert not at.selectbox                                         # the list is kept until a refresh
    at.button(key="refresh_teams").click().run()
    assert at.selectbox(key="team_id").options == ["New Team"]


def test_the_app_still_works_when_team_storage_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable() -> None:
        raise team_store.StoreError("Team storage isn't set up on this server yet ([supabase] in the app's secrets).")
    monkeypatch.setattr(team_store, "get_store", unavailable)
    at = run_app()
    assert not errors(at)
    assert any("isn't set up" in w.value for w in at.sidebar.warning)
    assert "Upload File" in [b.label for b in at.button]


def test_reset_app_keeps_the_current_team(fake_team_storage: TeamStore) -> None:
    fake_team_storage.create_team("Alpha", "tester@example.com")
    second = fake_team_storage.create_team("Zulu", "tester@example.com")
    at = new_app(titanic_like())
    at.selectbox(key="team_id").select(second["id"]).run()
    button(at, "Reset App").click().run()
    at.button(key="reset").click().run()
    assert at.session_state["working_data"] is None and at.selectbox(key="team_id").value == second["id"]
