# login.py
# Everyone must sign in with Google before using the app. Team features need to know who each person is.
#
# How it works: Streamlit's built-in st.login() sends the user to Google, Google checks their identity and sends them back,
# and Streamlit keeps a signed cookie so they stay signed in. The app then reads st.user (name, email).
# The Google keys live in .streamlit/secrets.toml under [auth]; that file is never committed.

import os
import sys
import streamlit as st
from schemas import User

# Only the automated tests may skip Google: they run without a browser, so they can't sign in.
# Both conditions are required, so the shortcut can't switch on in the deployed app by accident:
# the environment variable alone isn't enough unless the code is also running inside pytest.
TEST_USER_VARIABLE = "CLICK_ANALYTICS_TEST_USER"


def _test_user() -> str | None:
    email = os.environ.get(TEST_USER_VARIABLE)
    return email if email and "pytest" in sys.modules else None


def current_user() -> User | None:
    # The signed-in person as {"email", "name"}, or None if nobody is signed in
    email = _test_user()
    if email:
        return {"email": email, "name": "Test User"}
    # .get() rather than st.user.is_logged_in: without an [auth] section Streamlit doesn't set the field at all
    if not st.user.get("is_logged_in", False):
        return None
    # Teams will be matched by email, so only an address Google has confirmed belongs to this person is accepted
    if st.user.get("email_verified") is False:
        return None
    return {"email": str(st.user.get("email", "")).lower(), "name": st.user.get("name") or st.user.get("email")}


def _login_configured() -> bool:
    try:
        auth = st.secrets.get("auth", {})
    except Exception:          # no secrets file at all
        return False
    return all(auth.get(k) for k in ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url"))


def require_login() -> User:
    # Shows the sign-in page and stops the script if nobody is signed in; otherwise returns the user.
    # Nothing of the app below this call runs (or is even sent to the browser) for someone who isn't signed in.
    user = current_user()
    if user:
        return user

    col1, col2, col3 = st.columns([1, 0.45, 1])
    col2.image("./assets/logo.png", use_container_width=True)
    st.markdown("<h1 style='text-align: center; margin-top: 0;'>Click Analytics</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center;'>Prepare data, train machine learning models, and predict new data without writing code.</p>",
                unsafe_allow_html=True)
    st.divider()

    if not _login_configured():
        # Fail closed: if the login keys are missing, nobody gets in (rather than everybody)
        st.error("Sign-in isn't set up on this server yet, so the app can't be used. "
                 "The administrator needs to add the Google login settings to the app's secrets.")
        st.stop()

    if st.user.get("is_logged_in", False) and st.user.get("email_verified") is False:
        st.warning("Your Google account's email address isn't verified, so it can't be used here. "
                   "Verify it with Google, or sign in with another account.")
        st.button("Sign out", on_click=st.logout)
        st.stop()

    st.write("Sign in with your Google account to continue. "
             "Your name and email address are used only to show who you are and to share work with your team: "
             "the members of your teams can see your email address.")
    left, middle, right = st.columns([1, 1.2, 1])
    middle.button("Sign in with Google", type="primary", use_container_width=True, on_click=st.login)
    st.stop()


def show_account(user: User) -> None:
    # Who is signed in, at the top of the sidebar, with a way to sign out
    with st.sidebar:
        st.markdown(f"Signed in as **{user['name']}**")
        st.text(user["email"])        # plain text: markdown would turn the address into a coloured mailto link
        # st.logout removes the cookie and starts a new session, so the previous user's data is cleared from memory
        st.button("Sign out", key="sign_out", use_container_width=True, on_click=st.logout)
        st.divider()
