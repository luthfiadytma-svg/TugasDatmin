"""Online Retail II — jalankan dari root dengan python -m streamlit run online_retail_streamlit_deployment/app.py."""

import streamlit as st
from retail import data, ui

st.set_page_config(
    page_title="Online Retail II | Analitik ritel",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="auto",
)


def main():
    page = ui.navigation()
    try:
        if page == "sales":
            from retail import sales

            sales.render()
        elif page == "rules":
            from retail import basket

            basket.render()
        elif page == "clients":
            from retail import clients

            clients.render()
        else:
            from retail import methods

            methods.render()
    except data.DataIssue as exc:
        st.error(str(exc))
        st.info(
            "Gunakan kembali berkas asli dari ZIP pada folder yang sama dengan app.py. Bagian lain tetap dapat dibuka lewat menu."
        )
    except ImportError as exc:
        st.error(
            f"Dependensi tidak tersedia ({exc.name}). Pasang paket dari requirements.txt, lalu mulai ulang aplikasi."
        )
    ui.footer()


if __name__ == "__main__":
    main()
