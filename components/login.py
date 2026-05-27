import os
import re
import urllib.parse
import logging
from typing import Optional
from datetime import datetime

import streamlit as st
import requests
import google_auth_oauthlib.flow
import google.auth.transport.requests
import google.oauth2.id_token
from utils.db import users_collection

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment — all secrets come from env vars / Streamlit secrets, never
# from source code.  See .env.example for the required variable names.
# ---------------------------------------------------------------------------
GOOGLE_CLIENT_ID: str = os.environ["GOOGLE_CLIENT_ID"]
GOOGLE_CLIENT_SECRET: str = os.environ["GOOGLE_CLIENT_SECRET"]
# In production set REDIRECT_URI to your HTTPS deployment URL.
# For local dev it defaults to http://localhost:8501.
REDIRECT_URI: str = os.getenv("REDIRECT_URI", "http://localhost:8501")

# OAUTHLIB_INSECURE_TRANSPORT must ONLY be set for local HTTP dev.
# It is intentionally NOT set here. If you need it locally, export it in
# your shell before running: export OAUTHLIB_INSECURE_TRANSPORT=1
if REDIRECT_URI.startswith("http://"):
    os.environ.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")
    logger.warning(
        "OAUTHLIB_INSECURE_TRANSPORT enabled because REDIRECT_URI is HTTP. "
        "Never deploy to production with an http:// REDIRECT_URI."
    )

EMAIL_REGEX = re.compile(r"^[\w\.-]+@[\w\.-]+\.\w+$")

OAUTH_SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
]

STATE_KEY = "oauth_state"


def build_flow(state: Optional[str] = None) -> google_auth_oauthlib.flow.Flow:
    flow = google_auth_oauthlib.flow.Flow.from_client_config(
        {
            "web": {
                "client_id": GOOGLE_CLIENT_ID,
                "client_secret": GOOGLE_CLIENT_SECRET,
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        },
        scopes=OAUTH_SCOPES,
        state=state,
    )
    flow.redirect_uri = REDIRECT_URI
    return flow


def google_login() -> None:
    flow = build_flow()
    auth_url, state = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="select_account",
    )
    st.session_state[STATE_KEY] = state
    st.info(f"Please [login with Google]({auth_url}) and then return here.")
    logger.info("Redirecting user to Google OAuth consent screen.")


def google_callback() -> Optional[str]:
    stored_state = st.session_state.get(STATE_KEY)
    qp = st.query_params

    if "code" not in qp:
        return None

    # CSRF state check
    received_state = qp.get("state")
    if stored_state and received_state != stored_state:
        st.error("OAuth state mismatch — please retry sign-in.")
        logger.error("State mismatch. Expected %s, got %s", stored_state, received_state)
        return None

    callback_url = f"{REDIRECT_URI}?{urllib.parse.urlencode(dict(qp), doseq=True)}"
    flow = build_flow(stored_state)

    try:
        flow.fetch_token(authorization_response=callback_url)
    except Exception as exc:
        st.error(f"OAuth token exchange failed: {exc}")
        logger.exception("Token exchange failed")
        return None

    creds = flow.credentials
    token_request = google.auth.transport.requests.Request(session=requests.Session())

    try:
        id_info = google.oauth2.id_token.verify_oauth2_token(
            id_token=creds.id_token,
            request=token_request,
            audience=GOOGLE_CLIENT_ID,
        )
    except Exception as exc:
        st.error(f"ID token verification failed: {exc}")
        logger.exception("ID token verification failed")
        return None

    st.query_params.clear()
    st.session_state.pop(STATE_KEY, None)
    return id_info.get("email")


def login_page() -> None:
    st.title("Keyword Analysis Tool")
    st.header("🔐 Login with Google Account")
    st.write("Click the button below to sign in with your Google account.")

    if st.button("Sign in with Google", key="google_signin_btn"):
        google_login()

    email = google_callback()
    if email and not EMAIL_REGEX.match(email):
        st.error("Invalid email address returned by Google.")
        logger.error("Invalid email address: %s", email)
        return
    if email:
        st.session_state["logged_in"] = True
        st.session_state["user_email"] = email
        st.success(f"Logged in as {email} — redirecting…")
        logger.info("User %s logged in successfully.", email)
        users_collection.update_one(
            {"email": email},
            {"$setOnInsert": {"email": email, "created_at": datetime.utcnow()}},
            upsert=True,
        )
