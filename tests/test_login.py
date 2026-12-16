# Sign-in: the app is usable only after signing in with Google, and the tests' shortcut can't leak into the real app.

import sys

import pytest
from streamlit.testing.v1 import AppTest

from conftest import APP, errors
import login

FAKE_AUTH = {"auth": {"redirect_uri": "http://localhost:8501/oauth2callback", "cookie_secret": "x" * 64,
                      "client_id": "id.apps.googleusercontent.com", "client_secret": "secret",
                      "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration"}}


def signed_out_app(monkeypatch: pytest.MonkeyPatch, secrets: dict[str, dict[str, str]]) -> AppTest:
    monkeypatch.delenv(login.TEST_USER_VARIABLE, raising=False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets = secrets
    at.run()
    return at


def labels(at: AppTest) -> list[str]:
    return [b.label for b in at.button]


def test_signed_in_user_sees_the_app_and_their_account() -> None:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not errors(at)
    assert "Upload File" in labels(at)
    assert "Sign out" in labels(at)
    assert any("tester@example.com" in t.value for t in at.sidebar.text)


def test_signed_out_visitor_sees_only_the_sign_in_page(monkeypatch: pytest.MonkeyPatch) -> None:
    at = signed_out_app(monkeypatch, FAKE_AUTH)
    assert not errors(at)
    assert labels(at) == ["Sign in with Google"]          # none of the app's own buttons are there
    assert not at.sidebar.markdown and not at.sidebar.text   # and no account box or guide


def test_missing_login_settings_lock_everyone_out(monkeypatch: pytest.MonkeyPatch) -> None:
    at = signed_out_app(monkeypatch, {"unrelated": {"value": "1"}})
    assert not errors(at)
    assert any("Sign-in isn't set up" in e.value for e in at.error)
    assert labels(at) == []


def test_test_user_shortcut_works_only_inside_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(login.TEST_USER_VARIABLE, "someone@example.com")
    assert login._test_user() == "someone@example.com"
    monkeypatch.delitem(sys.modules, "pytest")             # as in the deployed app, where pytest isn't loaded
    assert login._test_user() is None
