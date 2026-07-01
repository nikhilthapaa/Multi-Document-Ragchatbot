import os
import sqlite3
import asyncio
import streamlit as st
import json
from llama_parse import LlamaParse
from groq import Groq
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor

# Load environment variables (.env)
load_dotenv()

# Initialize Groq Client
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# --- DATABASE SETUP (SQLite) ---
def init_db():
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users 
                 (username TEXT PRIMARY KEY, password TEXT)''')
    c.execute("INSERT OR IGNORE INTO users VALUES ('admin', 'admin123')")
    conn.commit()
    conn.close()

def check_login(username, password):
    conn = sqlite3.connect("users.db")
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
    user = c.fetchone()
    conn.close()
    return user is not None

def register_user(username, password):
    try:
        conn = sqlite3.connect("users.db")
        c = conn.cursor()
        c.execute("INSERT INTO users VALUES (?, ?)", (username, password))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False

# --- LLAMA PARSE ASYNC SAFELY INSIDE CLEAN THREAD ---
async def _parse_pdf_core(uploaded_file, temp_filename):
    """Core async worker that interacts with LlamaParse servers"""
    parser = LlamaParse(
        api_key=os.getenv("LLAMA_Parse_API_KEY"),
        result_type="markdown",
        verbose=True
    )
    result = await parser.aparse(temp_filename)
    
    if isinstance(result, tuple):
        documents = result[0]
    else:
        documents = result

    parsed_text = ""
    for doc in documents:
        if hasattr(doc, "text"):
            parsed_text += doc.text + "\n\n"
        elif isinstance(doc, dict) and "text" in doc:
            parsed_text += doc["text"] + "\n\n"
        else:
            parsed_text += str(doc) + "\n\n"
            
    return parsed_text

def parse_pdf_with_llama(uploaded_file):
    temp_filename = f"temp_{uploaded_file.name}"
    with open(temp_filename, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    try:
        with ThreadPoolExecutor() as executor:
            future = executor.submit(asyncio.run, _parse_pdf_core(uploaded_file, temp_filename))
            parsed_text = future.result()
        return parsed_text
    except Exception as e:
        raise Exception(f"LlamaParse Pipeline Execution Failure: {str(e)}")
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)

def extract_text_from_file(uploaded_file):
    file_name = uploaded_file.name
    
    if file_name.endswith('.pdf'):
        api_key = os.getenv("LLAMA_Parse_API_KEY")
        if not api_key:
            st.error("🔑 LLAMA_Parse_API_KEY is missing in your .env configuration file.")
            return ""
        return parse_pdf_with_llama(uploaded_file)
        
    elif file_name.endswith('.json'):
        data = json.load(uploaded_file)
        return json.dumps(data, indent=2)
        
    elif file_name.endswith('.md') or file_name.endswith('.txt'):
        return uploaded_file.read().decode("utf-8")
        
    return ""

def chunk_text(text, chunk_size=500, chunk_overlap=100):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - chunk_overlap
    return chunks

# --- SEARCH & RETRIEVAL ---
def mock_retrieve_chunks(query, chunks, top_k=2):
    query_words = set(query.lower().split())
    ranked_chunks = []
    for chunk in chunks:
        score = sum(1 for word in query_words if word in chunk.lower())
        ranked_chunks.append((score, chunk))
    ranked_chunks.sort(key=lambda x: x[0], reverse=True)
    return [chunk for score, chunk in ranked_chunks[:top_k]]

def ask_groq(context, question, history_context=""):
    prompt = f"""
    You are a professional assistant. Answer the question based on the provided context only.
    Take look at the chat history if needed for conversation context.
    
    Chat History Context:
    {history_context}
    
    Current Document Context: 
    {context}
    
    Question: {question}
    Answer:
    """
    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",  
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error connecting to LLM Pipeline: {str(e)}"

# --- MAIN STREAMLIT APP ---
init_db()
st.set_page_config(page_title="LlamaParse RAG Portal", layout="wide")

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "chunks" not in st.session_state:
    st.session_state.chunks = []
# Initialize Chat History State Array
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- SECURITY GATEWAY UI ---
if not st.session_state.logged_in:
    st.title("🔑 Secure SQLite Authentication Portal")
    auth_mode = st.radio("Access Method", ["Login", "Register New User"])
    
    username = st.text_input("Database Username Reference")
    password = st.text_input("Password String", type="password")
    
    if auth_mode == "Login":
        if st.button("Authenticate"):
            if check_login(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.rerun()
            else:
                st.error("Invalid database record match. Check parameters.")
    else:
        if st.button("Commit to SQLite"):
            if register_user(username, password):
                st.success("Record injected successfully! Switch to Login window.")
            else:
                st.error("Username already exists in SQLite instance.")

# --- DASHBOARD MAIN INTERFACE ---
else:
    st.sidebar.title(f"👤 Session: {st.session_state.username}")
    if st.sidebar.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()
        
    if st.sidebar.button("Terminate Session (Logout)"):
        st.session_state.logged_in = False
        st.session_state.chunks = []
        st.session_state.chat_history = []
        st.rerun()

    st.title("🦙 LlamaParse + Groq Multiformat RAG Platform")
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📁 Multi-Format Data Gateway")
        uploaded_file = st.file_uploader("Drop JSON, Markdown, Text or PDF files", type=["json", "md", "txt", "pdf"])
        
        if uploaded_file is not None:
            if st.button("Initiate Ingestion Parsing"):
                with st.spinner("Processing document extraction tokens via isolated worker thread..."):
                    try:
                        raw_text = extract_text_from_file(uploaded_file)
                        
                        if not raw_text.strip():
                            st.warning("Warning: Document evaluated empty or parsing error occurred.")
                        else:
                            if uploaded_file.name.endswith('.pdf'):
                                st.info("⚡ System successfully executed deep structure LlamaParse API mapping.")
                            else:
                                st.info("📑 Direct processing chunk mapping triggered natively.")
                                
                            chunks = chunk_text(raw_text)
                            st.session_state.chunks = chunks
                            st.success(f"Generated {len(chunks)} text chunks successfully!")
                    except Exception as extraction_err:
                        st.error(f"Execution Error: {str(extraction_err)}")

        # --- CHUNK INSPECTION ---
        if st.session_state.chunks:
            with st.expander("🔍 Text Split Inspector (System Chunks)", expanded=False):
                for idx, chunk in enumerate(st.session_state.chunks):
                    st.markdown(f"**Data Chunk Segment #{idx + 1}:**")
                    st.code(chunk, language="markdown")
                    st.write("---")

    with col2:
        st.header("💬 AI Query Pipeline")
        if not st.session_state.chunks:
            st.warning("Please upload and parse content in Column 1 to unlock QA processing engine.")
        else:
            # Custom styled Container to hold ongoing Chat Log History UI layout blocks
            chat_container = st.container()
            
            # Form submission engine handles entry cleanly
            with st.form(key="chat_form", clear_on_submit=True):
                query = st.text_input("Ask any query matching structural data blocks:")
                submit_button = st.form_submit_button(label="Send Message")
                
            if submit_button and query:
                # 1. Pipeline Context Retrieval matching query
                retrieved = mock_retrieve_chunks(query, st.session_state.chunks)
                context = "\n".join(retrieved)
                
                # 2. Compile trailing conversation log history for LLM awareness context
                formatted_history = ""
                for msg in st.session_state.chat_history:
                    formatted_history += f"User: {msg['question']}\nAssistant: {msg['answer']}\n"
                
                # 3. LLM Completion Generation call
                with st.spinner("Streaming response mapping from Groq..."):
                    answer = ask_groq(context, query, formatted_history)
                
                # 4. Inject structure back into persistent Session logs
                st.session_state.chat_history.append({
                    "question": query,
                    "answer": answer,
                    "retrieved": retrieved
                })

            # --- DISPLAY RENDERED HISTORY INSIDE CONTAINER ---
            with chat_container:
                for idx, chat in enumerate(st.session_state.chat_history):
                    # User input display box style layout block
                    st.markdown(f"👤 **You:** {chat['question']}")
                    
                    # Assistant AI context box output layout block
                    st.markdown(f"🤖 **AI:** {chat['answer']}")
                    
                    # Expandable details section for full structural pipeline retrieval review transparency
                    with st.expander(f"🎯 Context Nodes Retrieved for Pair #{idx + 1}", expanded=False):
                        for i, r_chunk in enumerate(chat['retrieved']):
                            st.caption(f"**Retrieved Vector Reference #{i+1}:**")
                            st.text(r_chunk)
                    st.write("---")