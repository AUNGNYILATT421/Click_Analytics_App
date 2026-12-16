# team_store.py
# The only file that talks to Supabase: teams, members, saved projects and saved models.
# The rest of the app calls these functions and never sees URLs, keys or HTTP.
#
# Two Supabase services are used, both over plain HTTPS with the httpx package (already installed for sign-in):
#   - the database API (/rest/v1): the tables created by supabase_setup.sql
#   - the Storage API (/storage/v1): the project (.zip) and model (.pkl) files, in the private bucket "team-files"
# The secret key is sent in the "apikey" header, as Supabase's documentation asks. It is read from
# .streamlit/secrets.toml ([supabase] url, key) and never leaves the server.
#
# Every function takes the email of the person asking and checks their membership first.
# The interface hides buttons people may not use, but the check here is what actually enforces it.

import re
import uuid
from datetime import datetime, timezone
from typing import Any
import httpx
import streamlit as st
from schemas import ProblemType, Team, TeamMember, TeamModel, TeamProject, TeamRole, TeamRow

BUCKET = "team-files"
MAX_FILE_BYTES = 50 * 1024 * 1024        # Supabase's Free plan refuses files over 50 MB
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class StoreError(Exception):
    """A problem to show the user in plain words."""

class NotAllowed(StoreError):
    pass

class NameTaken(StoreError):
    pass

class VersionConflict(StoreError):
    pass


def _email(value: str | None) -> str:
    return str(value or "").strip().lower()


def may_create_team(teams: list[Team]) -> bool:
    # teams: the person's teams with their "role" in each (TeamStore.teams_for).
    # Only someone without a team, or who already owns one, may create a team; a member has to leave first
    return not teams or any(t["role"] == "owner" for t in teams)


def _team_file(team_id: str, item: TeamProject | TeamModel) -> str:
    # Every file of a team lives under "<team id>/". Checking it means a project or model of another team
    # can't be loaded through this team, even if the record passed in were wrong.
    path = item["file_path"]
    if not path.startswith(f"{team_id}/"):
        raise NotAllowed("That file doesn't belong to this team.")
    return path


class TeamStore:
    def __init__(self, url: str, key: str, transport: httpx.BaseTransport | None = None) -> None:
        # transport lets the tests replace Supabase with an in-memory fake
        self.http = httpx.Client(base_url=url.rstrip("/"), headers={"apikey": key}, timeout=30, transport=transport)

    # Low-level requests ----------------------------------------------------------------------------------------

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self.http.request(method, path, **kwargs)
        except httpx.HTTPError:
            raise StoreError("The team storage can't be reached right now. Check the internet connection and try again.")
        return response

    def _rows(self, method: str, table: str, params: dict[str, str] | None = None,
              json: dict[str, object] | None = None) -> list[Any]:
        # params: the filter, e.g. {"email": "eq.a@b.com"}; json: the values to write. Returns the rows found or changed,
        # each with the shape of its table (schemas.py); the public functions below say which one
        headers = {"Prefer": "return=representation"} if method in ("POST", "PATCH", "DELETE") else {}
        response = self._request(method, f"/rest/v1/{table}", params=params, json=json, headers=headers)
        if response.status_code == 409:
            raise NameTaken("That name is already used in this team.")
        if response.status_code >= 400:
            raise StoreError(f"The team storage refused the request (error {response.status_code}).")
        return response.json() if response.content else []

    def _upload(self, path: str, data: bytes, content_type: str) -> None:
        if len(data) > MAX_FILE_BYTES:
            raise StoreError(f"The file is {len(data) / 1e6:.0f} MB; team storage accepts files up to 50 MB.")
        response = self._request("POST", f"/storage/v1/object/{BUCKET}/{path}", content=data,
                                 headers={"Content-Type": content_type, "x-upsert": "false"}, timeout=120)
        if response.status_code >= 400:
            raise StoreError(f"The file couldn't be stored (error {response.status_code}).")

    def _download(self, path: str) -> bytes:
        response = self._request("GET", f"/storage/v1/object/{BUCKET}/{path}", timeout=120)
        if response.status_code >= 400:
            raise StoreError("The file couldn't be found in team storage.")
        return response.content

    def _delete_files(self, paths: list[str], must_succeed: bool = False) -> None:
        # Clean-up after a refused save may fail quietly (a stray file is harmless);
        # deleting a team must succeed, because afterwards nothing would point to the files any more
        if paths:
            response = self._request("DELETE", f"/storage/v1/object/{BUCKET}", json={"prefixes": list(paths)})
            if must_succeed and response.status_code >= 400:
                raise StoreError(f"The team's files couldn't be deleted (error {response.status_code}). Nothing was deleted; try again.")

    # Teams and members ------------------------------------------------------------------------------------------

    def role(self, team_id: str, email: str) -> TeamRole | None:
        # "owner", "member", or None if this person isn't in the team
        rows = self._rows("GET", "team_members", {"team_id": f"eq.{team_id}", "email": f"eq.{_email(email)}"})
        return rows[0]["role"] if rows else None

    def _require_member(self, team_id: str, email: str) -> TeamRole:
        role = self.role(team_id, email)
        if role is None:
            raise NotAllowed("You're not a member of this team.")
        return role

    def _require_owner(self, team_id: str, email: str) -> None:
        if self._require_member(team_id, email) != "owner":
            raise NotAllowed("Only the team's owner can do that.")

    def create_team(self, name: str, owner_email: str) -> TeamRow:
        name = str(name or "").strip()
        if not 1 <= len(name) <= 60:
            raise StoreError("A team name needs 1 to 60 characters.")
        if not may_create_team(self.teams_for(owner_email)):
            raise NotAllowed("Team members can't create a team. Leave every team you're a member of first.")
        # One database function creates the team and its owner together, so a team can never be left without an owner
        response = self._request("POST", "/rest/v1/rpc/create_team", json={"team_name": name, "owner": _email(owner_email)})
        if response.status_code >= 400:
            raise StoreError(f"The team couldn't be created (error {response.status_code}).")
        return response.json()

    def teams_for(self, email: str) -> list[Team]:
        # The teams this person belongs to, each with their role in it, sorted by name
        memberships = self._rows("GET", "team_members", {"email": f"eq.{_email(email)}"})
        if not memberships:
            return []
        roles = {m["team_id"]: m["role"] for m in memberships}
        teams = self._rows("GET", "teams", {"id": f"in.({','.join(roles)})"})
        return sorted(({**t, "role": roles[t["id"]]} for t in teams), key=lambda t: t["name"].lower())

    def members(self, team_id: str, email: str) -> list[TeamMember]:
        self._require_member(team_id, email)
        rows = self._rows("GET", "team_members", {"team_id": f"eq.{team_id}"})
        return sorted(rows, key=lambda m: (m["role"] != "owner", m["email"]))

    def add_member(self, team_id: str, owner_email: str, new_email: str) -> TeamMember:
        self._require_owner(team_id, owner_email)
        new_email = _email(new_email)
        if not EMAIL.match(new_email):
            raise StoreError("That doesn't look like an email address.")
        try:
            return self._rows("POST", "team_members", json={"team_id": team_id, "email": new_email, "role": "member",
                                                            "added_by": _email(owner_email)})[0]
        except NameTaken:
            raise StoreError(f"{new_email} is already a member of this team.")

    def remove_member(self, team_id: str, owner_email: str, email: str) -> None:
        self._require_owner(team_id, owner_email)
        email = _email(email)
        if self.role(team_id, email) == "owner":
            raise StoreError("The owner can't be removed from their own team.")
        self._rows("DELETE", "team_members", {"team_id": f"eq.{team_id}", "email": f"eq.{email}"})

    def leave_team(self, team_id: str, email: str) -> None:
        if self._require_member(team_id, email) == "owner":
            raise StoreError("The owner can't leave their own team. Delete the team instead.")
        self._rows("DELETE", "team_members", {"team_id": f"eq.{team_id}", "email": f"eq.{_email(email)}"})

    def delete_team(self, team_id: str, owner_email: str) -> None:
        # Files first, then the team. Deleting the team row also deletes its members, projects and models
        # (on delete cascade), but Storage files aren't rows: if the team went first and the file deletion failed,
        # the files would stay in storage with nothing pointing to them, using space nobody could free.
        self._require_owner(team_id, owner_email)
        paths = [row["file_path"] for table in ("projects", "models")
                 for row in self._rows("GET", table, {"team_id": f"eq.{team_id}"})]
        for start in range(0, len(paths), 100):          # Storage deletes up to a batch at a time
            self._delete_files(paths[start:start + 100], must_succeed=True)
        self._rows("DELETE", "teams", {"id": f"eq.{team_id}"})

    # Projects ---------------------------------------------------------------------------------------------------

    def projects(self, team_id: str, email: str) -> list[TeamProject]:
        self._require_member(team_id, email)
        rows = self._rows("GET", "projects", {"team_id": f"eq.{team_id}"})
        return sorted(rows, key=lambda p: p["updated_at"], reverse=True)

    def save_new_project(self, team_id: str, email: str, name: str, data: bytes) -> TeamProject:
        self._require_member(team_id, email)
        name = str(name or "").strip()
        if not 1 <= len(name) <= 80:
            raise StoreError("A project name needs 1 to 80 characters.")
        project_id = str(uuid.uuid4())
        path = f"{team_id}/projects/{project_id}/v1.zip"
        self._upload(path, data, "application/zip")
        try:
            return self._rows("POST", "projects", json={"id": project_id, "team_id": team_id, "name": name, "file_path": path,
                                                        "size_bytes": len(data), "created_by": _email(email),
                                                        "updated_by": _email(email)})[0]
        except StoreError:
            self._delete_files([path])        # don't leave a file behind that no project points to
            raise

    def overwrite_project(self, team_id: str, email: str, project: TeamProject, data: bytes) -> TeamProject:
        # Saves a new version, but only if nobody else saved this project since it was opened (project["version"]).
        # The new file goes to a new path first; the old file is deleted only after the database accepted the save,
        # so a failure half-way never destroys the version that was there.
        self._require_member(team_id, email)
        old_path = _team_file(team_id, project)
        new_version = project["version"] + 1
        # A unique file name per save: two people saving from the same version must never write to the same file
        path = f"{team_id}/projects/{project['id']}/v{new_version}-{uuid.uuid4().hex[:8]}.zip"
        self._upload(path, data, "application/zip")
        updated = self._rows("PATCH", "projects",
                             {"id": f"eq.{project['id']}", "team_id": f"eq.{team_id}", "version": f"eq.{project['version']}"},
                             json={"file_path": path, "size_bytes": len(data), "version": new_version,
                                   "updated_by": _email(email),
                                   "updated_at": datetime.now(timezone.utc).isoformat()})
        if not updated:
            self._delete_files([path])
            raise VersionConflict("Someone in your team saved this project after you opened it. "
                                  "Save yours under a new name, or open their version first.")
        self._delete_files([old_path])
        return updated[0]

    def load_project(self, team_id: str, email: str, project: TeamProject) -> bytes:
        self._require_member(team_id, email)
        return self._download(_team_file(team_id, project))

    # Models -----------------------------------------------------------------------------------------------------

    def models(self, team_id: str, email: str) -> list[TeamModel]:
        self._require_member(team_id, email)
        rows = self._rows("GET", "models", {"team_id": f"eq.{team_id}"})
        return sorted(rows, key=lambda m: m["trained_at"], reverse=True)

    def save_model(self, team_id: str, email: str, name: str, data: bytes, problem_type: ProblemType, target: str,
                   metric: str | None = None, score: float | None = None, project_name: str | None = None) -> TeamModel:
        # data must be a model bundle the server itself created (model_building.model_bytes), never an uploaded file:
        # loading a .pkl can run code, so only files this server wrote may ever be loaded back
        self._require_member(team_id, email)
        name = str(name or "").strip()
        if not 1 <= len(name) <= 80:
            raise StoreError("A model name needs 1 to 80 characters.")
        model_id = str(uuid.uuid4())
        path = f"{team_id}/models/{model_id}.pkl"
        self._upload(path, data, "application/octet-stream")
        try:
            return self._rows("POST", "models", json={"id": model_id, "team_id": team_id, "name": name, "file_path": path,
                                                      "size_bytes": len(data), "problem_type": problem_type, "target": target,
                                                      "metric": metric, "score": score, "project_name": project_name,
                                                      "trained_by": _email(email)})[0]
        except StoreError:
            self._delete_files([path])
            raise

    def load_model(self, team_id: str, email: str, model: TeamModel) -> bytes:
        self._require_member(team_id, email)
        return self._download(_team_file(team_id, model))


@st.cache_resource
def get_store() -> TeamStore:
    # One connection for the whole server, shared by all sessions (httpx reuses it across requests and threads)
    settings = st.secrets.get("supabase", {})
    if not settings.get("url") or not settings.get("key"):
        raise StoreError("Team storage isn't set up on this server yet ([supabase] in the app's secrets).")
    return TeamStore(settings["url"], settings["key"])
