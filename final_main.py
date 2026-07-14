import streamlit as st
import requests
import os

# Set page config
st.set_page_config(page_title="RAG PDF QA", page_icon="📄")

# Backend URL
BACKEND_URL = "http://127.0.0.1:5000"

st.title("📄 PDF Question Answering (RAG-based)")

# Initialize session state
if 'pdf_uploaded' not in st.session_state:
    st.session_state.pdf_uploaded = False

# File uploader
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

# Process the uploaded PDF
if uploaded_file:
    if st.button("Process PDF"):
        with st.spinner("Processing PDF..."):
            try:
                # Send file to backend
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                response = requests.post(f"{BACKEND_URL}/upload", files=files, timeout=120)
                
                if response.status_code == 200:
                    st.success("✅ PDF uploaded and processed successfully!")
                    st.session_state.pdf_uploaded = True
                    result = response.json()
                    st.info(f"Processing details: {result.get('details', '')}")
                else:
                    st.error(f"❌ Error: {response.json().get('error', 'Unknown error')}")
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to backend. Please ensure the backend is running.")
            except requests.exceptions.Timeout:
                st.error("⏰ Request timed out. The PDF may be too large.")
            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")

# Question answering section
st.subheader("Ask a question about the PDF")
user_question = st.text_input("Enter your question:")

if st.button("Submit Question"):
    if not st.session_state.pdf_uploaded:
        st.warning("⚠️ Please upload and process a PDF first.")
    elif not user_question.strip():
        st.warning("⚠️ Please enter a question.")
    else:
        with st.spinner("⏳ Processing your question..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/ask",
                    json={"question": user_question},
                    timeout=60
                )
                
                if response.status_code == 200:
                    result = response.json()
                    st.success("Answer:")
                    st.write(result["answer"])
                    
                    # Display sources
                    if "sources" in result and result["sources"]:
                        st.subheader("📚 Sources:")
                        for i, source in enumerate(result["sources"], 1):
                            with st.expander(f"Source {i}"):
                                st.write(f"**Page:** {source.get('page', 'Unknown')}")
                                st.write(f"**Text:** {source.get('text', '')}")
                else:
                    st.error(f"❌ Error: {response.json().get('error', 'Unknown error')}")
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to backend.")
            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")

# Sidebar with status
st.sidebar.subheader("System Status")
try:
    response = requests.get(f"{BACKEND_URL}/status", timeout=5)
    if response.status_code == 200:
        st.sidebar.success("✅ Backend Connected")
    else:
        st.sidebar.error("❌ Backend Error")
except:
    st.sidebar.error("❌ Backend Offline")
    st.sidebar.info("Start backend: `python backend_debug.py`")

# Display current state
st.sidebar.write(f"PDF Uploaded: {'✅ Yes' if st.session_state.pdf_uploaded else '❌ No'}")