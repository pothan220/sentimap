import os
import logging
import time

import streamlit as st

st.set_page_config(page_title="Keyword Analysis App", layout="wide")

from streamlit_cookies_manager import EncryptedCookieManager
from components.login import login_page
from components.main_page import main_page
from components.history_page import history_page

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

COOKIE_PASSWORD = os.environ["COOKIE_SECRET"]   # Required — fail fast if missing


# ---------------------------------------------------------------------------
# Cookie initialisation
# ---------------------------------------------------------------------------
try:
    cookies = EncryptedCookieManager(prefix="keyword_app_", password=COOKIE_PASSWORD)
    if not cookies.ready():
        st.stop()
except Exception as e:
    st.error("Failed to initialise session cookies.")
    logger.error("Cookie init error: %s", e)
    st.stop()

# Session-state defaults
for key, default in [("logged_in", False), ("user_email", ""), ("trigger_rerun", False)]:
    if key not in st.session_state:
        st.session_state[key] = default


def save_cookies_with_retry(cookies, max_retries: int = 3, delay: float = 1.0) -> bool:
    for attempt in range(max_retries):
        try:
            cookies.save()
            return True
        except Exception as e:
            logger.warning("Cookie save attempt %d failed: %s", attempt + 1, e)
            time.sleep(delay)
    return False


def get_current_page() -> str:
    try:
        return st.query_params.get("page", "Generate Graph")
    except Exception:
        return "Generate Graph"


def set_current_page(page_name: str) -> None:
    try:
        st.query_params["page"] = page_name
    except Exception as e:
        logger.warning("Could not set query param: %s", e)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if st.session_state["trigger_rerun"]:
        st.session_state["trigger_rerun"] = False
        st.rerun()

    # Restore session from cookie
    try:
        if cookies.get("logged_in") == "True":
            st.session_state["logged_in"] = True
            st.session_state["user_email"] = cookies.get("user_email", "")
    except Exception as e:
        logger.error("Cookie read error: %s", e)

    # Login gate
    if not st.session_state["logged_in"]:
        login_page()
        if st.session_state["logged_in"] and "@" in st.session_state["user_email"]:
            cookies["logged_in"] = "True"
            cookies["user_email"] = st.session_state["user_email"]
            if not save_cookies_with_retry(cookies):
                st.warning("Session will not persist after refresh (cookies not saved).")
            st.rerun()
        return

    user_email = st.session_state["user_email"]

    with st.sidebar:
        st.markdown(f"**Logged in as:** {user_email}")
        if st.button("Logout"):
            try:
                st.session_state.clear()
                cookies["logged_in"] = "False"
                cookies["user_email"] = ""
                save_cookies_with_retry(cookies)
                st.query_params.clear()
                st.markdown(
                    """
                    <style>
                    #overlay {
                        position: fixed; top: 0; left: 0;
                        width: 100%; height: 100%;
                        background-color: rgba(0,0,0,0.85);
                        color: white; font-size: 22px;
                        display: flex; align-items: center;
                        justify-content: center; z-index: 9999;
                    }
                    </style>
                    <div id="overlay">Logged out — returning to login page…</div>
                    """,
                    unsafe_allow_html=True,
                )
                logger.info("User %s logged out.", user_email)
                time.sleep(1.5)
                st.rerun()
            except Exception as e:
                logger.error("Logout failed: %s", e)
                st.error("Logout failed. Please try again.")

    options = ["Generate Graph", "History"]
    current_page = get_current_page()
    if current_page not in options:
        current_page = "Generate Graph"

    with st.sidebar:
        selected_page = st.selectbox("Navigate", options, index=options.index(current_page))

    if selected_page != current_page:
        set_current_page(selected_page)
        st.session_state["trigger_rerun"] = True
        st.rerun()

    try:
        if selected_page == "Generate Graph":
            main_page(user_email)
        elif selected_page == "History":
            history_page(user_email)
    except Exception as e:
        logger.error("Page rendering failed: %s", e)
        st.error("An error occurred while loading the page. Please try again.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error("App crashed: %s", e)
        st.error("An unexpected error occurred. Please refresh the page.")
