import streamlit as st
import requests

st.set_page_config(page_title="Sovereign Pipeline Engine", layout="wide")
st.title("Stage D - Local Pipeline End-to-End Test")

st.sidebar.header("System Security Barrier")
access_token = st.sidebar.text_input("Passphrase", type="password")

if access_token != "admin123":
    st.warning("Provide system passphrase to reveal deployment canvas.")
else:
    st.success("Pipeline Control Active")

    uploaded_file = st.file_uploader("Upload Document (PDF)", type=["pdf"])
    user_query = st.text_input("Question", value="What is the total balance due?")

    if st.button("Run Complete Local Pipeline"):
        if not uploaded_file:
            st.error("Please attach a PDF before running the pipeline.")
        else:
            with st.spinner("Executing: Upload -> PyMuPDF Parse -> Mock Inference..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                    data = {"question": user_query}
                    res = requests.post(
                        "http://127.0.0.1:8000/upload_and_query", files=files, data=data, timeout=30
                    ).json()

                    if res.get("status") == "success":
                        confidence = res.get("confidence", 0.0)
                        col1, col2 = st.columns(2)

                        with col1:
                            if res.get("evidence_page") is not None:
                                st.metric(label="Extracted Answer", value=res["model_response"])
                            else:
                                st.warning(res["model_response"])

                            st.metric(label="Confidence Score", value=f"{confidence:.3f}")

                            if confidence >= 0.5:
                                st.success("High confidence match")
                            elif confidence >= 0.15:
                                st.info("Low-to-moderate confidence match")
                            else:
                                st.error("Below confidence threshold — no reliable match")

                            if res.get("evidence_page") is not None:
                                st.subheader("Spatial Evidence")
                                st.write(f"**Page:** {res['evidence_page']} of {res['total_pages']}")
                                st.write(f"**Bounding Box:** {res['evidence_coordinates']}")

                        with col2:
                            st.subheader("Pipeline Trace")
                            for step in res["engine_trace"]:
                                st.info(step)
                    else:
                        st.error(res.get("message", "Unknown error."))

                except requests.exceptions.ConnectionError:
                    st.error("Backend unreachable. Is app_backend.py running on port 8000?")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")
