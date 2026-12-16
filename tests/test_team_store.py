# team_store.py against an in-memory fake of Supabase (tests/fake_supabase.py): no internet, the real project is never touched.

import httpx
import pytest

import team_store
from schemas import TeamRow
from team_store import TeamStore, StoreError, NotAllowed, NameTaken, VersionConflict
from fake_supabase import FakeSupabase


@pytest.fixture
def fake() -> FakeSupabase:
    return FakeSupabase()


@pytest.fixture
def store(fake: FakeSupabase) -> TeamStore:
    return TeamStore("https://example.supabase.co", "sb_secret_test", transport=httpx.MockTransport(fake))


OWNER, MEMBER, OUTSIDER = "owner@example.com", "member@example.com", "outsider@example.com"


@pytest.fixture
def team(store: TeamStore) -> TeamRow:
    t = store.create_team("Data Club", "Owner@Example.com")       # emails are compared in lower case
    store.add_member(t["id"], OWNER, MEMBER)
    return t


def test_creator_becomes_owner_and_members_see_the_team(store: TeamStore, team: TeamRow) -> None:
    assert store.role(team["id"], OWNER) == "owner"
    assert [(t["name"], t["role"]) for t in store.teams_for(MEMBER)] == [("Data Club", "member")]
    assert store.teams_for(OUTSIDER) == []
    assert [m["email"] for m in store.members(team["id"], MEMBER)] == [OWNER, MEMBER]   # owner listed first


def test_only_the_owner_manages_members(store: TeamStore, team: TeamRow) -> None:
    with pytest.raises(NotAllowed):
        store.add_member(team["id"], MEMBER, OUTSIDER)
    with pytest.raises(NotAllowed):
        store.remove_member(team["id"], MEMBER, OWNER)
    with pytest.raises(StoreError, match="already a member"):
        store.add_member(team["id"], OWNER, MEMBER)
    with pytest.raises(StoreError, match="email address"):
        store.add_member(team["id"], OWNER, "not-an-email")
    with pytest.raises(StoreError, match="owner can't be removed"):
        store.remove_member(team["id"], OWNER, OWNER)
    store.remove_member(team["id"], OWNER, MEMBER)
    assert store.teams_for(MEMBER) == []


def test_outsiders_cant_see_or_use_a_team(store: TeamStore, team: TeamRow) -> None:
    store.save_new_project(team["id"], OWNER, "Churn", b"zip-bytes")
    for call in (lambda: store.members(team["id"], OUTSIDER), lambda: store.projects(team["id"], OUTSIDER),
                 lambda: store.models(team["id"], OUTSIDER), lambda: store.save_new_project(team["id"], OUTSIDER, "X", b"1")):
        with pytest.raises(NotAllowed):
            call()


def test_project_round_trip_and_duplicate_names(store: TeamStore, fake: FakeSupabase, team: TeamRow) -> None:
    project = store.save_new_project(team["id"], MEMBER, "Churn", b"version one")
    assert store.load_project(team["id"], OWNER, store.projects(team["id"], OWNER)[0]) == b"version one"
    with pytest.raises(NameTaken):
        store.save_new_project(team["id"], OWNER, "Churn", b"other")
    assert list(fake.files) == [project["file_path"]]          # the refused save left no file behind


def test_a_save_based_on_an_old_version_is_refused(store: TeamStore, fake: FakeSupabase, team: TeamRow) -> None:
    opened_by_owner = store.save_new_project(team["id"], OWNER, "Churn", b"v1")
    opened_by_member = dict(opened_by_owner)                    # both opened version 1
    saved = store.overwrite_project(team["id"], OWNER, opened_by_owner, b"owner's v2")
    assert saved["version"] == 2
    assert opened_by_owner["file_path"] not in fake.files       # the replaced file is cleaned up
    with pytest.raises(VersionConflict):
        store.overwrite_project(team["id"], MEMBER, opened_by_member, b"member's v2")
    latest = store.projects(team["id"], MEMBER)[0]
    assert store.load_project(team["id"], MEMBER, latest) == b"owner's v2"   # the owner's work survived
    assert list(fake.files) == [latest["file_path"]]            # and the refused upload was removed


def test_files_of_another_team_cant_be_loaded(store: TeamStore, team: TeamRow) -> None:
    other = store.create_team("Other", OUTSIDER)
    secret = store.save_new_project(other["id"], OUTSIDER, "Private", b"secret")
    with pytest.raises(NotAllowed):
        store.load_project(team["id"], OWNER, secret)


def test_model_round_trip_and_size_limit(store: TeamStore, team: TeamRow, monkeypatch: pytest.MonkeyPatch) -> None:
    store.save_model(team["id"], MEMBER, "Best model", b"pkl", "Classification", "Churn", "Accuracy", 0.91, "Churn")
    model = store.models(team["id"], OWNER)[0]
    assert (model["trained_by"], model["score"]) == (MEMBER, 0.91)
    assert store.load_model(team["id"], OWNER, model) == b"pkl"
    monkeypatch.setattr(team_store, "MAX_FILE_BYTES", 10)
    with pytest.raises(StoreError, match="up to 50 MB"):
        store.save_model(team["id"], MEMBER, "Too big", b"x" * 11, "Regression", "price")


def test_secret_key_goes_only_in_the_apikey_header(store: TeamStore, fake: FakeSupabase, team: TeamRow) -> None:
    assert all(h.get("apikey") == "sb_secret_test" and "authorization" not in h for h in fake.headers_seen)


def test_network_failure_is_reported_in_plain_words() -> None:
    def offline(request: httpx.Request) -> None:
        raise httpx.ConnectError("no network")
    store = TeamStore("https://example.supabase.co", "k", transport=httpx.MockTransport(offline))
    with pytest.raises(StoreError, match="can't be reached"):
        store.teams_for(OWNER)


def test_members_can_leave_but_the_owner_cant(store: TeamStore, team: TeamRow) -> None:
    with pytest.raises(StoreError, match="Delete the team instead"):
        store.leave_team(team["id"], OWNER)
    store.leave_team(team["id"], MEMBER)
    assert store.teams_for(MEMBER) == []
    with pytest.raises(NotAllowed):
        store.leave_team(team["id"], OUTSIDER)


def test_only_the_owner_deletes_a_team_and_everything_in_it_goes(store: TeamStore, fake: FakeSupabase, team: TeamRow) -> None:
    store.save_new_project(team["id"], MEMBER, "Churn", b"zip")
    store.save_model(team["id"], MEMBER, "Best", b"pkl", "Classification", "Churn")
    with pytest.raises(NotAllowed):
        store.delete_team(team["id"], MEMBER)
    store.delete_team(team["id"], OWNER)
    assert store.teams_for(OWNER) == [] and store.teams_for(MEMBER) == []
    assert fake.files == {} and all(fake.tables[t] == [] for t in fake.tables)


def test_a_team_is_kept_if_its_files_cant_be_deleted(store: TeamStore, fake: FakeSupabase, team: TeamRow) -> None:
    store.save_new_project(team["id"], OWNER, "Churn", b"zip")
    original = fake
    def refuse_file_deletes(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE" and "/storage/" in request.url.path:
            return httpx.Response(500)
        return original(request)
    broken = TeamStore("https://example.supabase.co", "k", transport=httpx.MockTransport(refuse_file_deletes))
    with pytest.raises(StoreError, match="Nothing was deleted"):
        broken.delete_team(team["id"], OWNER)
    assert store.role(team["id"], OWNER) == "owner" and len(fake.files) == 1   # team and file still there


def test_a_member_must_leave_before_creating_a_team(store: TeamStore) -> None:
    team = store.create_team("First", "lead@example.com")               # no team yet: allowed
    store.create_team("Second", "lead@example.com")                     # already an owner: allowed
    store.add_member(team["id"], "lead@example.com", "member@example.com")
    with pytest.raises(NotAllowed, match="Leave every team"):
        store.create_team("Mine", "Member@Example.com")
    assert [t["name"] for t in store.teams_for("member@example.com")] == ["First"]
    store.leave_team(team["id"], "member@example.com")
    assert store.create_team("Mine", "member@example.com")["name"] == "Mine"
