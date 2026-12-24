import streamlit as st
import os
import json
from datetime import datetime
from langchain_core.messages import HumanMessage, AIMessage
from rag_backend import process_uploaded_file, get_rag_chain, reset_vector_db, DB_DIR

# ==========================================
# 1. PAGE CONFIGURATION SETUP (CENTERED LAYOUT)
# ==========================================
st.set_page_config(
    page_title="🎓 CAMPUSMIND 🧠", 
    page_icon="🎓", 
    layout="centered"
)

# ==========================================
# 2. CENTERED LIGHT-LAVENDER CSS OVERRIDES
# ==========================================
st.markdown("""
    <style>
    /* 1. Reset & Global Background */
    header {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    .stApp {
        background-color: #F5F3FB !important;
    }
    
    /* 2. Constrain and Center Content Width */
    .block-container {
        max-width: 820px !important;
        padding-top: 25px !important;
        padding-bottom: 90px !important;
        margin: 0 auto !important;
    }
    
    /* Force high-contrast dark violet text */
    p, span, label, div, small, h1, h2, h3, h4, h5, h6 {
        color: #1E1A38 !important;
    }

    /* 3. Branded Header Banner */
    .portal-header {
        background: linear-gradient(135deg, #6C5CE7 0%, #4B3EB8 100%) !important;
        padding: 24px;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 10px 25px rgba(108, 92, 231, 0.25);
    }
    .portal-header h2 {
        color: #FFFFFF !important;
        font-weight: 700 !important;
        margin: 0;
        font-size: 26px;
    }
    .portal-header p {
        color: #EAE6FF !important;
        margin: 6px 0 0 0;
        font-size: 14px;
    }

    /* 4. Selection Mode Cards */
    .mode-box-card {
        background: #FFFFFF !important;
        padding: 30px 15px;
        border-radius: 16px;
        text-align: center;
        border: 2px solid #DDD7F5 !important;
        box-shadow: 0 8px 24px rgba(108, 92, 231, 0.08);
        margin-bottom: 12px;
    }
    .mode-box-card h3 {
        color: #2D245A !important;
        margin: 15px 0 8px 0;
        font-size: 20px;
        font-weight: 700;
    }
    .mode-box-card p {
        color: #5B527A !important;
        margin: 0;
        font-size: 13px;
    }

    /* 5. Streamlit Buttons */
    .stButton > button {
        background-color: #EDE8FC !important;
        color: #2D245A !important;
        font-weight: 600 !important;
        border: 1.5px solid #CBC3ED !important;
        border-radius: 10px !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6C5CE7 0%, #5846E0 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(108, 92, 231, 0.35) !important;
    }
    .stButton > button[kind="primary"] * {
        color: #FFFFFF !important;
    }

    /* 6. Centered Chat Messages */
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #E2DDF5 !important;
        border-radius: 14px !important;
        margin-bottom: 14px;
        box-shadow: 0 3px 10px rgba(108, 92, 231, 0.05);
        max-width: 820px !important;
    }

    /* 7. Centered Bottom Chat Input Box */
    [data-testid="stBottom"] {
        background-color: transparent !important;
    }
    [data-testid="stBottom"] > div {
        background-color: #F5F3FB !important;
        max-width: 820px !important;
        margin: 0 auto !important;
    }
    [data-testid="stChatInput"] {
        background-color: #FFFFFF !important;
        border: 2px solid #CBC3ED !important;
        border-radius: 14px !important;
    }
    
    /* 8. Admin Card Box & Expanders */
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #DDD7F5 !important;
        border-radius: 12px !important;
        margin-bottom: 10px !important;
    }
    [data-testid="stExpander"] summary {
        color: #2D245A !important;
        font-weight: 600 !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #FFFFFF !important;
        border: 2px dashed #CBC3ED !important;
        border-radius: 12px !important;
    }
    </style>
""", unsafe_allow_html=True)

# Secure configuration constants
ADMIN_PASSWORD = "123"
METADATA_FILE = "uploaded_docs_metadata.json"
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# ==========================================
# 3. LIFO STACK METADATA HANDLERS
# ==========================================
def load_stack_metadata():
    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, "r") as f:
                raw_stack = json.load(f)
                normalized_stack = []
                for item in raw_stack:
                    name = item.get("display_name") or item.get("name", "Untitled")
                    fname = item.get("filename") or item.get("name", "document.pdf")
                    normalized_stack.append({
                        "display_name": name,
                        "filename": fname,
                        "size": item.get("size", "0 KB"),
                        "date": item.get("date", "N/A")
                    })
                return normalized_stack
        except Exception:
            return []
    return []

def save_stack_metadata(metadata_list):
    with open(METADATA_FILE, "w") as f:
        json.dump(metadata_list, f, indent=4)

def push_to_stack(display_name, filename, file_size):
    stack = load_stack_metadata()
    new_item = {
        "display_name": display_name,
        "filename": filename,
        "size": f"{file_size / 1024:.1f} KB",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    stack.insert(0, new_item)
    save_stack_metadata(stack)

def pop_from_stack(filename):
    stack = load_stack_metadata()
    stack = [item for item in stack if item.get('filename') != filename]
    save_stack_metadata(stack)
    
    file_path = os.path.join(DATA_DIR, filename)
    if os.path.exists(file_path):
        os.remove(file_path)
    rebuild_vector_db()

def rename_in_stack(filename, new_display_name):
    stack = load_stack_metadata()
    for item in stack:
        if item.get('filename') == filename:
            item['display_name'] = new_display_name
            break
    save_stack_metadata(stack)

def rebuild_vector_db():
    reset_vector_db()
    stack = load_stack_metadata()
    if not stack:
        return
        
    for item in reversed(stack):
        file_path = os.path.join(DATA_DIR, item.get("filename", ""))
        if os.path.exists(file_path):
            process_uploaded_file(file_path, filename=item.get("display_name", "Untitled"))

# Session state initialization
if "current_view" not in st.session_state:
    st.session_state.current_view = "selection_screen" 
if "is_admin" not in st.session_state:
    st.session_state.is_admin = False

# ==========================================
# 4. MAIN BANNER DISPLAY
# ==========================================
st.markdown("""
    <div class="portal-header">
        <h2>🎓 CAMPUSMIND 🧠</h2>
        <p>Instant Factual Answers Sourced Directly From Official Campus Documentation</p>
    </div>
""", unsafe_allow_html=True)

# ==========================================
# SCENARIO A: PORTAL SELECTION SCREEN
# ==========================================
if st.session_state.current_view == "selection_screen":
    st.markdown("<h3 style='text-align: center; margin-bottom: 25px;'>Please Select Portal Mode to Continue</h3>", unsafe_allow_html=True)
    col_box1, col_box2 = st.columns(2, gap="medium")
    
    with col_box1:
        st.markdown("""
            <div class="mode-box-card">
                <span style="font-size: 70px;">👨🏻‍🎓</span>
                <h3>STUDENT MODE</h3>
                <p>Ask queries to the CAMPUSMIND AI assistant</p>
            </div>
        """, unsafe_allow_html=True)
        if st.button(" Enter Student Chat Portal", use_container_width=True, type="primary"):
            st.session_state.current_view = "student_mode"
            st.rerun()
            
    with col_box2:
        st.markdown("""
            <div class="mode-box-card">
                <span style="font-size: 70px;">⚙️</span>
                <h3>ADMIN MODE</h3>
                <p>Upload, edit, index, and manage document stack</p>
            </div>
        """, unsafe_allow_html=True)
        if st.button(" Enter Admin Desk Console", use_container_width=True, type="primary"):
            st.session_state.current_view = "admin_mode"
            st.rerun()

# ==========================================
# SCENARIO B: STUDENT INTERACTIVE PORTAL
# ==========================================
elif st.session_state.current_view == "student_mode":
    if st.button("⬅ Switch Mode / Go Back"):
        st.session_state.current_view = "selection_screen"
        st.rerun()
        
    st.markdown("<br>", unsafe_allow_html=True)
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render ongoing conversation
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_query := st.chat_input("Ask about deadlines, timetables, syllabus, or procedures..."):
        with st.chat_message("user"):
            st.markdown(user_query)
        
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            with st.spinner("Searching campus documents..."):
                try:
                    rag_chain = get_rag_chain()
                    if rag_chain is None:
                        answer = "No document records indexed yet. Please ask management to upload documents in Admin Mode."
                    else:
                        history = []
                        for m in st.session_state.messages:
                            if m["role"] == "user":
                                history.append(HumanMessage(content=m["content"]))
                            elif m["role"] == "assistant":
                                history.append(AIMessage(content=m["content"]))

                        answer = rag_chain.invoke({
                            "input": str(user_query),
                            "chat_history": history
                        })
                    
                    response_placeholder.markdown(answer)
                    st.session_state.messages.append({"role": "user", "content": user_query})
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    response_placeholder.error(f"System Exception: {str(e)}")

# ==========================================
# SCENARIO C: ADMINISTRATIVE DESK CONSOLE
# ==========================================
elif st.session_state.current_view == "admin_mode":
    if st.button("⬅ Switch Mode / Go Back"):
        st.session_state.current_view = "selection_screen"
        st.rerun()
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    if not st.session_state.is_admin:
        st.markdown("<h3 style='color: #2D245A;'>🔒 Management Security Checkpoint</h3>", unsafe_allow_html=True)
        admin_pass = st.text_input("Enter Management Password:", type="password", placeholder="Type password token to unlock")
        if st.button("Unlock Management Tools", type="primary", use_container_width=True):
            if admin_pass == ADMIN_PASSWORD:
                st.session_state.is_admin = True
                st.rerun()
            else:
                st.error("Incorrect Password Entry. Access Denied.")
    else:
        st.markdown("<h3 style='color:#4B3EB8; margin-top:0;'> Logged in as Management</h3>", unsafe_allow_html=True)
        
        # Upload Section
        st.markdown("<h4 style='color:#2D245A;'>  Upload Document or Image</h4>", unsafe_allow_html=True)
        custom_title = st.text_input("Custom Display Name / Title:", placeholder="e.g., Student Section Directory")
        uploaded_file = st.file_uploader(
            "Select a Document or Image", 
            type=["pdf", "docx", "doc", "txt", "png", "jpg", "jpeg", "webp"]
        )
        
        if uploaded_file is not None:
            if st.button("🚀 Process & Push to Stack", use_container_width=True, type="primary"):
                with st.spinner(f"Ingesting '{uploaded_file.name}' into vector space..."):
                    try:
                        timestamp_prefix = datetime.now().strftime("%Y%m%d%H%M%S_")
                        unique_filename = f"{timestamp_prefix}{uploaded_file.name}"
                        saved_path = os.path.join(DATA_DIR, unique_filename)
                        
                        file_bytes = uploaded_file.getvalue()
                        with open(saved_path, "wb") as f:
                            f.write(file_bytes)
                            
                        final_name = custom_title.strip() if custom_title.strip() else uploaded_file.name
                        push_to_stack(final_name, unique_filename, len(file_bytes))
                        process_uploaded_file(uploaded_file, filename=final_name)
                        
                        st.success(f"'{final_name}' stored and indexed successfully!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error processing document: {str(e)}")

        st.markdown("<hr style='border: 1px solid #DDD7F5; margin: 25px 0;'>", unsafe_allow_html=True)

        # Document Stack Section
        st.markdown("<h4 style='color:#2D245A;'> Document Stack (LIFO: Top is Newest)</h4>", unsafe_allow_html=True)
        stack = load_stack_metadata()
        
        if not stack:
            st.info("No documents currently stored in the repository.")
        else:
            for idx, doc in enumerate(stack):
                title = doc.get('display_name', 'Untitled')
                file_id = doc.get('filename', f'file_{idx}')
                size = doc.get('size', '0 KB')
                
                with st.expander(f"📄 [{idx+1}] {title} ({size})", expanded=(idx==0)):
                    st.caption(f"📅 Added on: {doc.get('date', 'N/A')} | 📁  File: `{file_id}`")
                    
                    new_name = st.text_input(f"Rename title:", value=title, key=f"edit_{file_id}_{idx}")
                    
                    col_btn1, col_btn2 = st.columns(2)
                    with col_btn1:
                        if st.button("💾 Save Name", key=f"save_{file_id}_{idx}", use_container_width=True):
                            rename_in_stack(file_id, new_name)
                            st.success("Updated display name!")
                            st.rerun()
                            
                    with col_btn2:
                        if st.button("🗑️ Delete (Pop)", key=f"del_{file_id}_{idx}", type="secondary", use_container_width=True):
                            pop_from_stack(file_id)
                            st.warning(f"Removed '{title}' from stack & index.")
                            st.rerun() 