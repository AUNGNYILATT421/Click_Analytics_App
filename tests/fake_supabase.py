# An in-memory stand-in for Supabase, used by the tests so they never need the internet or touch the real project.
# It understands just the requests team_store sends: table reads/writes with eq./in. filters,
# the create_team database function, and file upload/download/delete in Storage.

import json
import uuid
from datetime import datetime, timezone
from typing import Any
from urllib.parse import unquote

import httpx

import team_store

UNIQUE = {"team_members": ("team_id", "email"), "projects": ("team_id", "name")}


class FakeSupabase:
    def __init__(self) -> None:
        self.tables = {"teams": [], "team_members": [], "projects": [], "models": []}
        self.files = {}
        self.headers_seen = []

    def _match(self, row: dict[str, Any], params: dict[str, str]) -> bool:
        for col, cond in params.items():
            if col == "select":
                continue
            op, _, value = cond.partition(".")
            if op == "eq" and str(row.get(col)) != value:
                return False
            if op == "in" and str(row.get(col)) not in value.strip("()").split(","):
                return False
        return True

    def _insert(self, table: str, row: dict[str, Any]) -> dict[str, Any] | None:
        # Returns the new row, or None if its name or email is already used (a real database answers 409)
        now = datetime.now(timezone.utc).isoformat()
        row = {"id": str(uuid.uuid4()), **row}
        row.setdefault("created_at", now)
        if table == "projects":
            row.setdefault("version", 1)
            row.setdefault("updated_at", now)
        if table == "models":
            row.setdefault("trained_at", now)
        keys = UNIQUE.get(table)
        if keys and any(all(r[k] == row[k] for k in keys) for r in self.tables[table]):
            return None
        self.tables[table].append(row)
        return row

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.headers_seen.append(dict(request.headers))
        path = unquote(request.url.path)
        params = dict(request.url.params)
        body = json.loads(request.content) if request.content and "json" in request.headers.get("content-type", "") else None

        if path == "/rest/v1/rpc/create_team":
            team = self._insert("teams", {"name": body["team_name"], "owner_email": body["owner"]})
            self._insert("team_members", {"team_id": team["id"], "email": body["owner"], "role": "owner", "added_by": body["owner"]})
            return httpx.Response(200, json=team)

        if path.startswith("/rest/v1/"):
            table = path.removeprefix("/rest/v1/")
            rows = self.tables[table]
            if request.method == "GET":
                return httpx.Response(200, json=[r for r in rows if self._match(r, params)])
            if request.method == "POST":
                row = self._insert(table, body)
                return httpx.Response(409, json={"code": "23505"}) if row is None else httpx.Response(201, json=[row])
            if request.method == "PATCH":
                hit = [r for r in rows if self._match(r, params)]
                for r in hit:
                    r.update(body)
                return httpx.Response(200, json=hit)
            if request.method == "DELETE":
                hit = [r for r in rows if self._match(r, params)]
                self.tables[table] = [r for r in rows if r not in hit]
                if table == "teams":            # on delete cascade, as in supabase_setup.sql
                    gone = {r["id"] for r in hit}
                    for child in ("team_members", "projects", "models"):
                        self.tables[child] = [r for r in self.tables[child] if r["team_id"] not in gone]
                return httpx.Response(200, json=hit)

        prefix = f"/storage/v1/object/{team_store.BUCKET}"
        if path == prefix and request.method == "DELETE":
            for p in body["prefixes"]:
                self.files.pop(p, None)
            return httpx.Response(200, json=[])
        if path.startswith(prefix + "/"):
            file_path = path.removeprefix(prefix + "/")
            if request.method == "POST":
                if file_path in self.files:
                    return httpx.Response(409, json={})
                self.files[file_path] = request.content
                return httpx.Response(200, json={"Key": file_path})
            if request.method == "GET":
                return httpx.Response(200, content=self.files[file_path]) if file_path in self.files else httpx.Response(404)
        return httpx.Response(404)


def fake_store(fake: FakeSupabase | None = None) -> tuple[team_store.TeamStore, FakeSupabase]:
    fake = fake or FakeSupabase()
    return team_store.TeamStore("https://example.supabase.co", "sb_secret_test", transport=httpx.MockTransport(fake)), fake
