import streamlit as st
import streamlit.components.v1 as components
from math import ceil
from utils.db import get_user_submissions, get_file, delete_submission


def history_page(user_email: str):
    st.header("📜 Submission History")
    st.caption("Showing your 5 most recent analyses.")

    all_subs = get_user_submissions(user_email, limit=5)
    if not all_subs:
        st.info("No submissions yet.")
        return

    per_page = 1
    total = len(all_subs)
    total_pages = ceil(total / per_page)

    page_num = st.selectbox(
        "Select submission",
        options=list(range(1, total_pages + 1)),
        format_func=lambda x: f"Submission {x} of {total_pages}",
    ) - 1

    start = page_num * per_page
    subs = all_subs[start : start + per_page]

    st.markdown("---")

    for s in subs:
        ts = s["timestamp"].strftime("%Y-%m-%d %H:%M:%S UTC")
        st.subheader(f"{s['doc_name']}  —  {ts}")

        gb = get_file(s["graph_file_id"])
        if gb:
            try:
                html = gb.decode("utf-8", errors="ignore")
                components.html(html, height=500, scrolling=True)
            except Exception as e:
                st.error(f"Could not render graph: {e}")
        else:
            st.error("⚠️ Failed to load saved graph.")

        lb = get_file(s["legend_file_id"])
        if lb:
            cols = st.columns([1, 2, 1])
            with cols[1]:
                st.image(lb, caption="Cluster Legend", width=300)
        else:
            st.warning("Legend image unavailable.")

        cols = st.columns(3)
        with cols[1]:
            if st.button("Delete Submission", key=f"delete_{s['_id']}"):
                try:
                    # Pass user_email so ownership is verified in db layer
                    delete_submission(str(s["_id"]), user_email)
                    st.toast("Submission deleted.")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Failed to delete submission: {e}")

        st.markdown("---")
