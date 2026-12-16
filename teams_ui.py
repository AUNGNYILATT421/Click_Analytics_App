# teams_ui.py
# The "Team" part of the sidebar: choose your current team, create a team, and manage it
# (the owner adds and removes members or deletes the team; a member can leave).
# All the work is done by team_store.py, which also checks every permission; this file only shows it.

from collections.abc import Callable
from typing import Any
import streamlit as st
import team_store
from schemas import Team, TeamMember, User
from team_store import StoreError, TeamStore, may_create_team


# Streamlit reruns this whole script on every click. Asking Supabase for the team list on every rerun would add
# about half a second to every click in the app, so the lists are kept in session_state and reloaded only after
# a team change or when the user presses Refresh. A stale list can't give anyone extra rights:
# team_store checks membership again on every action.

def _teams(store: TeamStore, email: str) -> list[Team]:
    if st.session_state.get("teams") is None:
        st.session_state["teams"] = store.teams_for(email)
        st.session_state["team_members"] = {}
    return st.session_state["teams"]


def _members(store: TeamStore, team_id: str, email: str) -> list[TeamMember]:
    cache = st.session_state.setdefault("team_members", {})
    if team_id not in cache:
        cache[team_id] = store.members(team_id, email)
    return cache[team_id]


def _done(message: str, select: str | None = None) -> None:
    # After any change: remember the message, reload the lists on the next run, and rerun to show the new state
    st.session_state["team_message"] = message
    st.session_state["teams"] = None
    if select:
        st.session_state["select_team"] = select
    st.rerun()


def _act(action: Callable[[], Any], message: str, select: Callable[[Any], str] | None = None, clear: str | None = None) -> None:
    # select: turns the action's result into the id of the team to switch to; clear: the session key that empties a text box
    # Runs one team action; a refused action is shown as an error instead of crashing the page,
    # and the text the user typed is kept so they can correct it (it is cleared only after success)
    try:
        result = action()
    except StoreError as e:
        st.error(str(e))
        return
    if clear:
        st.session_state[clear] = True
    _done(message, select(result) if select else None)


def current_team() -> Team | None:
    # The team chosen in the sidebar (with the user's "role" in it), or None. Used by the next steps.
    teams = st.session_state.get("teams") or []
    return next((t for t in teams if t["id"] == st.session_state.get("team_id")), None)


def _manage(store: TeamStore, email: str, team: Team) -> None:
    owner = team["role"] == "owner"
    members = _members(store, team["id"], email)
    st.markdown(f"**Members of {team['name']}**")
    # st.text, not markdown: markdown turns every email address into a coloured mailto link that looks like a button
    st.text("\n".join(f"{m['email']}{' (owner)' if m['role'] == 'owner' else ''}" for m in members))

    if owner:
        # Clearing a text box must happen before the box is drawn, so the request to clear is carried to the next run
        if st.session_state.pop("clear_member_email", False):
            st.session_state["new_member_email"] = ""
        new_email = st.text_input("Add a member by email", key="new_member_email", placeholder="name@example.com",
                                  help="They will see this team after signing in with this Google address.")
        if st.button("Add member", key="add_member", use_container_width=True, disabled=not new_email.strip()):
            _act(lambda: store.add_member(team["id"], email, new_email), f"Added {new_email.strip().lower()}.",
                 clear="clear_member_email")

        others = [m["email"] for m in members if m["role"] != "owner"]
        if others:
            leaving = st.selectbox("Remove a member", others, index=None, key="remove_member_email", placeholder="Choose a member")
            if st.button("Remove member", key="remove_member", use_container_width=True, disabled=leaving is None):
                _act(lambda: store.remove_member(team["id"], email, leaving), f"Removed {leaving}.")

        # Deleting is permanent and affects everyone, so it needs a deliberate extra tick first
        sure = st.checkbox("Delete this team with all its projects and models, for every member", key=f"confirm_delete_{team['id']}")
        if st.button("Delete team", key="delete_team", use_container_width=True, disabled=not sure):
            _act(lambda: store.delete_team(team["id"], email), f"Deleted the team {team['name']}.")
    else:
        sure = st.checkbox("Leave this team (an owner can add you again)", key=f"confirm_leave_{team['id']}")
        if st.button("Leave team", key="leave_team", use_container_width=True, disabled=not sure):
            _act(lambda: store.leave_team(team["id"], email), f"You left {team['name']}.")
    st.divider()


def _create(store: TeamStore, email: str) -> None:
    if st.session_state.pop("clear_team_name", False):
        st.session_state["new_team_name"] = ""
    name = st.text_input("Create a new team", key="new_team_name", placeholder="Team name", max_chars=60,
                         help="You become its owner: you add and remove its members.")
    if st.button("Create team", key="create_team", use_container_width=True, disabled=not name.strip()):
        _act(lambda: store.create_team(name, email), f"Created the team {name.strip()}.",
             select=lambda team: team["id"], clear="clear_team_name")


def show_teams(user: User) -> Team | None:
    email = user["email"]
    with st.sidebar:
        st.markdown("**Team**")
        try:
            store = team_store.get_store()
            teams = _teams(store, email)
        except StoreError as e:
            # Without team storage the rest of the app still works; only saving and opening team work is unavailable
            st.warning(str(e))
            st.divider()
            return None

        # The message always has a place, even when there is none: if elements above "Manage teams" came and went,
        # Streamlit would see the panel as a new one and close it while the owner is typing in it
        place = st.empty()
        message = st.session_state.pop("team_message", None)
        if message:
            place.success(message)

        ids = [t["id"] for t in teams]
        if ids:
            # A newly created team becomes the current one; otherwise keep the choice if it still exists
            wanted = st.session_state.pop("select_team", None) or st.session_state.get("team_id")
            st.session_state["team_id"] = wanted if wanted in ids else ids[0]
            labels = {t["id"]: t["name"] + (" (owner)" if t["role"] == "owner" else "") for t in teams}
            st.selectbox("Current team", ids, format_func=labels.get, key="team_id")
        else:
            st.session_state.pop("team_id", None)
            st.caption("You're not in a team yet. Create one below, or ask a team's owner to add your email address.")

        team = current_team()
        with st.expander("Manage teams", expanded=not ids):
            try:
                if team:
                    _manage(store, email, team)
                if may_create_team(teams):
                    _create(store, email)
                else:
                    st.caption("To create your own team, first leave every team you're a member of.")
            except StoreError as e:
                st.warning(str(e))
            if st.button("Refresh", key="refresh_teams", use_container_width=True,
                         help="Show changes made by others, such as a team you were just added to."):
                st.session_state["teams"] = None
                st.rerun()
        st.divider()
    return team
