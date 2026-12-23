
import time
import streamlit as st

from api_client import APIClient, APIClientError
from styles import apply_styles
from operations import render_operations
from evaluation_lab import render_evaluation_lab


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_styles()

client = APIClient()

MAX_FILE_SIZE = 10 * 1024 * 1024


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "upload_version" not in st.session_state:
    st.session_state.upload_version = 0


# ==========================================
# APPLICATION HEADER
# ==========================================

st.markdown(
    """
    <div class="app-title">
        DocuMind <span class="brand-accent">AI</span>
    </div>
    <div class="app-subtitle">
        Enterprise Document Intelligence Platform
    </div>
    """,
    unsafe_allow_html=True,
)



# ==========================================
# APPLICATION NAVIGATION
# ==========================================

with st.sidebar:

    st.caption("DocuMind AI Navigation")

    selected_page = st.radio(
        "Application",
        [
            "Document Intelligence",
            "Operations Centre",
            "Evaluation Lab",
        ],
        key="application_navigation",
        label_visibility="collapsed",
    )

    st.divider()


if selected_page == "Operations Centre":

    render_operations(client)

    st.stop()



if selected_page == "Evaluation Lab":

    render_evaluation_lab()

    st.stop()


# ==========================================
# BACKEND CONNECTION
# ==========================================

try:

    health = client.health_check()

    st.markdown(
        '<span class="status-online">'
        '● Backend connected'
        '</span>',
        unsafe_allow_html=True,
    )

except APIClientError as error:

    st.error(str(error))

    if st.button("Reconnect"):
        st.rerun()

    st.stop()


# ==========================================
# RETRIEVE DOCUMENTS
# ==========================================

try:

    data = client.list_documents()

    documents = data["documents"]

except APIClientError as error:

    st.error(str(error))
    st.stop()


# ==========================================
# SIDEBAR WORKSPACE
# ==========================================

with st.sidebar:

    st.title("Workspace")

    st.caption("Document Intelligence")

    st.divider()

    # --------------------------------------
    # PDF UPLOAD
    # --------------------------------------

    st.subheader("Upload document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        key=f"pdf_upload_{st.session_state.upload_version}",
        help="Maximum file size: 10 MB",
    )

    if st.button(
        "Upload & Index",
        type="primary",
        width="stretch",
        disabled=uploaded_file is None,
    ):

        if uploaded_file.size > MAX_FILE_SIZE:

            st.error("File exceeds the 10 MB limit.")

        else:

            try:

                with st.spinner(
                    "Extracting text and generating embeddings..."
                ):

                    result = client.upload_document(
                        filename=uploaded_file.name,
                        content=uploaded_file.getvalue(),
                    )

                if result["status"] == "already_indexed":

                    st.session_state.upload_notice = (
                        "This document is already indexed."
                    )

                else:

                    st.session_state.upload_notice = (
                        f'{result["filename"]} indexed successfully. '
                        f'{result["chunks"]} chunks created.'
                    )

                st.session_state.upload_version += 1

                st.rerun()

            except APIClientError as error:

                st.error(str(error))

    if "upload_notice" in st.session_state:

        st.success(
            st.session_state.pop("upload_notice")
        )

    st.divider()

    # --------------------------------------
    # DOCUMENT SELECTION
    # --------------------------------------

    st.subheader("Knowledge base")

    document_options = {
        "all": "All documents"
    }

    for document in documents:

        document_options[document["document_id"]] = (
            f'{document["filename"]} '
            f'({document["pages"]} pages, '
            f'{document["document_id"][:8]})'
        )

    selected_document = st.selectbox(
        "Search scope",
        options=list(document_options.keys()),
        format_func=lambda value: document_options[value],
    )

    document_id = (
        None
        if selected_document == "all"
        else selected_document
    )

    if document_id is not None:

        selected_info = next(
            document
            for document in documents
            if document["document_id"] == document_id
        )

        st.caption(
            f'{selected_info["pages"]} pages · '
            f'{selected_info["chunks"]} chunks'
        )

    else:

        st.caption(
            "Search across all indexed documents."
        )

    with st.expander("Indexed documents"):

        if not documents:

            st.info("No documents indexed yet.")

        for document in documents:

            st.text(document["filename"])

            st.caption(
                f'{document["pages"]} pages · '
                f'{document["chunks"]} chunks'
            )

    st.divider()

    # --------------------------------------
    # RETRIEVAL SETTINGS
    # --------------------------------------

    st.subheader("Retrieval settings")

    top_k = st.slider(
        "Top K",
        min_value=1,
        max_value=10,
        value=10,
        help=(
            "Maximum number of relevant document "
            "chunks retrieved for each question."
        ),
    )

    show_sources = st.toggle(
        "Show source citations",
        value=True,
    )

    st.divider()

    # --------------------------------------
    # CONVERSATION MANAGEMENT
    # --------------------------------------

    if st.button(
        "Clear conversation",
        width="stretch",
    ):

        st.session_state.messages = []

        st.rerun()

    if st.button(
        "Refresh workspace",
        width="stretch",
    ):

        st.rerun()

    st.divider()

    st.caption("Technology stack")

    st.caption(
        "FastAPI · PostgreSQL · pgvector"
    )

    st.caption(
        "Hugging Face MiniLM · Gemini"
    )

    st.caption("DocuMind AI v0.1.0")


# ==========================================
# LIVE DOCUMENT METRICS
# ==========================================

total_pages = sum(
    document["pages"]
    for document in documents
)

total_chunks = sum(
    document["chunks"]
    for document in documents
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Indexed Documents",
    len(documents),
)

col2.metric(
    "Processed Pages",
    total_pages,
)

col3.metric(
    "Knowledge Chunks",
    total_chunks,
)

st.divider()


# ==========================================
# SOURCE CITATION RENDERER
# ==========================================

def render_sources(sources):

    if not sources or not show_sources:
        return

    with st.expander(
        f"Supporting sources ({len(sources)})"
    ):

        for source in sources:

            with st.container(border=True):

                st.write(
                    f'[{source["citation_id"]}]'
                )

                st.text(source["source"])

                st.caption(
                    f'Page {source["page"]} · '
                    f'Chunk {source["chunk_id"]}'
                )

                score = float(source["score"])

                st.caption(
                    f"Weighted RRF score: {score:.6f}"
                )

                st.caption(
                    "Ranking score, not answer confidence."
                )


# ==========================================
# CHAT MESSAGE RENDERER
# ==========================================

def render_message(message):

    with st.chat_message(message["role"]):

        if message.get("scope"):

            st.caption(
                f'Search scope: {message["scope"]}'
            )

        status = message.get("status")

        if status == "error":

            st.error(message["content"])

        elif status in (
            "insufficient_context",
            "unverified_answer",
        ):

            st.warning(message["content"])

        else:

            st.markdown(message["content"])

        if message["role"] == "assistant":

            render_sources(
                message.get("sources", [])
            )

            if "latency" in message:

                st.caption(
                    f'Response time: '
                    f'{message["latency"]:.2f}s'
                )


# ==========================================
# AI RESEARCH ASSISTANT
# ==========================================

st.subheader("Research Assistant")

st.caption(
    f"Current search scope: "
    f"{document_options[selected_document]}"
)

if not documents:

    st.info(
        "Upload a PDF using the workspace "
        "to begin asking questions."
    )

elif not st.session_state.messages:

    st.info(
        "Ask questions about your documents, "
        "compare findings, explore concepts "
        "and retrieve supporting evidence."
    )


# ==========================================
# DISPLAY CONVERSATION HISTORY
# ==========================================

for message in st.session_state.messages:

    render_message(message)


# ==========================================
# PROCESS USER QUESTION
# ==========================================

question = st.chat_input(
    "Ask a question about your documents...",
    max_chars=2000,
    disabled=not documents,
)

if question:

    question = question.strip()

    if not question:

        st.warning("Please enter a valid question.")

    else:

        user_message = {
            "role": "user",
            "content": question,
            "scope": document_options[selected_document],
        }

        st.session_state.messages.append(
            user_message
        )

        render_message(user_message)

        start_time = time.perf_counter()

        try:

            with st.spinner(
                "Retrieving evidence and generating answer..."
            ):

                result = client.ask_question(
                    question=question,
                    top_k=top_k,
                    document_id=document_id,
                )

            latency = (
                time.perf_counter() - start_time
            )

            assistant_message = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "status": result["status"],
                "latency": latency,
            }

        except APIClientError as error:

            assistant_message = {
                "role": "assistant",
                "content": str(error),
                "sources": [],
                "status": "error",
            }

        st.session_state.messages.append(
            assistant_message
        )

        render_message(assistant_message)
