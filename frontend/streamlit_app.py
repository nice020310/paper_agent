import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Multimedia-Forensics-Agent",
    layout="wide",
)

st.title("Multimedia-Forensics-Agent")
st.caption("AI Agent for watermarking, steganography, image forensics papers, and experiment assistance.")

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Choose a module",
        [
            "Home",
            "Paper Upload & QA",
            "Paper Analysis",
            "Multi-paper Comparison",
            "Image Metrics",
            "Markdown Reports",
        ],
    )
    st.divider()
    st.write("Backend")
    st.code(BACKEND_URL)


def check_backend() -> bool:
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=3)
        response.raise_for_status()
        data = response.json()
        st.success(f"Backend connected: {data['app_name']} ({data['status']})")
        return True
    except requests.RequestException as exc:
        st.error("Backend is not connected. Start FastAPI first.")
        st.code("python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000")
        st.caption(f"Detail: {exc}")
        return False


if page == "Home":
    st.subheader("Project Goal")
    st.write(
        "Build a resume-ready AI Agent project for multimedia forensics research: "
        "PDF RAG QA, structured paper analysis, multi-paper comparison, image quality metrics, "
        "and Markdown report generation."
    )

    st.subheader("Tech Stack")
    cols = st.columns(4)
    cols[0].metric("Backend", "FastAPI")
    cols[1].metric("Frontend", "Streamlit")
    cols[2].metric("PDF", "PyMuPDF")
    cols[3].metric("Image", "OpenCV / skimage")

    st.subheader("Current Step")
    st.info("Step 2: PDF upload and page-level text extraction.")
    check_backend()

elif page == "Paper Upload & QA":
    st.subheader("Paper Upload & Text Extraction")
    # TODO 1: 检查后端是否连接
    backend_ok = check_backend()
    if not backend_ok:
        st.stop()  # 用 st.stop() 替代 return
    # TODO 2: 创建 PDF 上传组件
    uploaded_pdf = st.file_uploader("Upload a paper PDF", type=["pdf"])
    # TODO 3: 如果用户已经上传文件，并且点击按钮
    if uploaded_pdf is not None:
        if st.button("Upload and extract text", disabled=not backend_ok):
            # TODO 4: 组织 requests.post 需要的 files 参数
            files = {
                "file": (
                    uploaded_pdf.name,
                    uploaded_pdf.getvalue(),
                    "application/pdf",
                )
            }
            # TODO 5: 用 requests.post 发送到后端
            try:
                response = requests.post(f"{BACKEND_URL}/api/papers/upload", files=files, timeout=60)
                # TODO 6: 判断请求是否成功
                response.raise_for_status()
                 # TODO 7: 把 response.json() 保存成 result
                result = response.json()
                # 打印完整的 JSON 查看字段
                with st.expander("Raw backend JSON"):
                    st.write(result)
            except requests.RequestException as exc:
                st.error("PDF upload or extraction failed.")
                st.caption(f"Detail: {exc}")
            else:
                st.success("PDF uploaded and parsed successfully.")
                st.session_state["current_file_id"] = result["file_id"]
                st.session_state["current_filename"] = result["filename"] 
                # 显示文件信息
                st.write(
                    {
                        "file_id": result["file_id"],
                        "filename": result["filename"],
                        "page_count": result["page_count"],
                    }
                )
                
                # 显示前几页文本预览
                st.subheader("Pages Preview")
                for page in result["pages_preview"]:
                    st.markdown(f"### Page {page['page_number']}")
                    st.text_area(
                        label=f"page-{page['page_number']}",
                        value=page["text"],
                        height=180,
                    )

    st.divider()
    st.subheader("Ask Questions About Current Paper")

    # TODO 2: 判断当前是否已经有 current_file_id
    if "current_file_id" not in st.session_state:
        st.info("Please upload a PDF first.")
    else:
        st.write(f"Current paper: {st.session_state['current_filename']}")

        # TODO 3: 创建问题输入框
        # 保留一个清晰的输入框，设置友好提示和默认空值
        question = st.text_input("Enter your question about the paper", value="")
        # TODO 4: 创建 top_k 数字输入
        top_k = st.number_input("Number of sources to return", min_value=1, max_value=10, value=3, step=1)

        # TODO 5: 点击按钮后，请求 /api/papers/ask
        if st.button("Ask paper"):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                # TODO 6: 组织 requests.post 需要的 json 参数
                payload = {
                    "file_id": st.session_state["current_file_id"],
                    "question": question,
                    "top_k": int(top_k),
                }

                # TODO 6: requests.post 到 f"{BACKEND_URL}/api/papers/ask"
                try:
                    response = requests.post(f"{BACKEND_URL}/api/papers/ask", json=payload, timeout=60)
                    # TODO 7: response.raise_for_status()
                    response.raise_for_status()
                    # TODO 8: result = response.json()
                    result = response.json()
                    # TODO 9: 显示 answer   
                    st.write(f"Answer: {result['answer']}")        
                    # TODO 10: 显示 sources
                    st.markdown("### Sources")
                    for index, source in enumerate(result["sources"], start=1):
                        # source 现在是一个字典，包含 page_number 和 text
                        page_number = source.get("page_number", "N/A")
                        text = source.get("text", "")
                        with st.expander(f"Source {index} (Page {page_number})"):
                            st.write(text)
                except requests.RequestException as exc:
                    st.error("Question asking failed.")
                    st.caption(f"Detail: {exc}")
        
elif page == "Paper Analysis":
    st.subheader("Structured Paper Analysis")
    backend_ok = check_backend()
    if not backend_ok:
        st.stop()

    if "current_file_id" not in st.session_state:
        st.info("Please upload a PDF in the Paper Upload & QA page first.")
    else:
        st.write(f"Current paper: {st.session_state['current_filename']}")

        if st.button("Analyze current paper"):
            payload = {
                "file_id": st.session_state["current_file_id"],
            }

            try:
                response = requests.post(
                    f"{BACKEND_URL}/api/papers/analyze",
                    json=payload,
                    timeout=60,
                )
                response.raise_for_status()
                result = response.json()
            except requests.RequestException as exc:
                st.error("Paper analysis failed.")
                st.caption(f"Detail: {exc}")
            else:
                st.success("Paper analysis generated.")
                st.write(
                    {
                        "filename": result["filename"],
                        "page_count": result["page_count"],
                        "chunk_count": result["chunk_count"],
                    }
                )

                analysis = result["analysis"]
                for field, value in analysis.items():
                    title = field.replace("_", " ").title()
                    with st.expander(title, expanded=(field == "title")):
                        st.write(value)

elif page == "Multi-paper Comparison":
    st.subheader("Multi-paper Comparison")
    st.info("Coming after single-paper analysis: Markdown comparison table for multiple papers.")
    check_backend()

elif page == "Image Metrics":
    st.subheader("Image Metrics")
    st.info("Coming in Step 3: upload two images and calculate MSE, PSNR, and SSIM.")
    check_backend()

elif page == "Markdown Reports":
    st.subheader("Markdown Reports")
    st.info("Coming in Step 4: generate Markdown reports for paper analysis and image quality metrics.")
    check_backend()



