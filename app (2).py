import os

import streamlit as st
from docx import Document
from groq import Groq
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS (dark, gradient, glassy cards)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

    .stApp {
        background: radial-gradient(circle at 15% 10%, #1e1b4b 0%, #0f172a 45%, #020617 100%);
        color: #e2e8f0;
    }

    .hero {
        text-align: center;
        padding: 1.8rem 1rem 1.2rem 1rem;
    }
    .hero h1 {
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        background: linear-gradient(90deg, #38bdf8, #a78bfa, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero p { color: #94a3b8; font-size: 1.05rem; }

    .card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        backdrop-filter: blur(10px);
        margin-bottom: 1rem;
    }
    .card h3 { margin-top: 0; color: #f1f5f9; }

    .result-box {
        background: rgba(15, 23, 42, 0.75);
        border-left: 4px solid #a78bfa;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-top: 1rem;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #6366f1, #ec4899);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.6rem;
        font-weight: 600;
        transition: all 0.25s ease;
        width: 100%;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(168, 85, 247, 0.45);
        color: white;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px 10px 0 0;
        padding: 10px 18px;
    }
    .stTabs [aria-selected="true"] { background: rgba(167, 139, 250, 0.25); }

    section[data-testid="stSidebar"] {
        background: rgba(2, 6, 23, 0.85);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
MAX_CHARS = 12000  # keep prompts within a safe size

MODELS = {
    "Llama 3.3 70B (best quality)": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (fastest)": "llama-3.1-8b-instant",
}


def extract_text(uploaded_file) -> str:
    """Extract text from PDF, DOCX or TXT uploads."""
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith(".docx"):
        doc = Document(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs)
    return uploaded_file.read().decode("utf-8", errors="ignore")


def get_api_key(user_input: str) -> str:
    """Priority: sidebar input -> Streamlit secrets -> environment variable."""
    if user_input:
        return user_input
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


def ask_groq(api_key: str, model: str, system: str, user: str, temperature: float) -> str:
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=2048,
    )
    return response.choices[0].message.content


SYSTEM_PROMPT = (
    "You are an expert career coach, professional resume writer and ATS "
    "(Applicant Tracking System) specialist. Be specific, honest, practical "
    "and well-structured. Use Markdown formatting. Never invent experience "
    "the candidate does not have."
)


def build_prompt(task: str, resume: str, jd: str) -> str:
    jd_block = jd if jd.strip() else "(No job description provided - give general feedback.)"
    context = f"RESUME:\n{resume[:MAX_CHARS]}\n\nJOB DESCRIPTION:\n{jd_block[:MAX_CHARS]}\n\n"

    prompts = {
        "analyze": (
            "Analyze this resume against the job description.\n"
            "Return:\n"
            "1. **ATS Match Score** out of 100 with a one-line justification\n"
            "2. **Strengths** (3-5 points)\n"
            "3. **Weaknesses / Gaps** (3-5 points)\n"
            "4. **Missing Keywords** the job description wants\n"
            "5. **Top 5 Action Items** to improve the resume"
        ),
        "rewrite": (
            "Rewrite and improve this resume so it is tailored to the job "
            "description. Use strong action verbs, quantify achievements where "
            "the resume already hints at numbers, and keep it ATS-friendly. "
            "Output sections: Professional Summary, Skills, Experience, "
            "Education, Projects. Do not fabricate facts."
        ),
        "cover": (
            "Write a compelling, personalized cover letter (about 250-350 words) "
            "for this candidate and job. Professional but warm tone, with a "
            "strong opening, 2 achievement-focused paragraphs, and a confident close."
        ),
        "interview": (
            "Prepare the candidate for the interview. Provide:\n"
            "1. 6 likely **technical/role-specific** questions\n"
            "2. 4 **behavioral** questions\n"
            "3. For each question, a short tip or sample answer outline "
            "based on the candidate's actual resume\n"
            "4. 3 smart questions the candidate can ask the interviewer"
        ),
    }
    return prompts[task] + "\n\n" + context


def run_task(task: str, label: str, api_key: str, model: str, temp: float, resume: str, jd: str):
    if not api_key:
        st.error("🔑 Please add your Groq API key in the sidebar (or in Streamlit secrets).")
        return
    if not resume.strip():
        st.warning("📄 Please upload or paste your resume first.")
        return
    with st.spinner(f"✨ Generating {label}..."):
        try:
            result = ask_groq(api_key, model, SYSTEM_PROMPT, build_prompt(task, resume, jd), temp)
            st.session_state[task] = result
        except Exception as e:  # noqa: BLE001
            st.error(f"Something went wrong: {e}")


def show_result(task: str, filename: str):
    if task in st.session_state:
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown(st.session_state[task])
        st.markdown("</div>", unsafe_allow_html=True)
        st.download_button(
            "⬇️ Download as .txt",
            st.session_state[task],
            file_name=filename,
            mime="text/plain",
            key=f"dl_{task}",
        )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    key_input = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get a free key at console.groq.com. Not needed if set in Streamlit secrets.",
    )
    model_label = st.selectbox("AI Model", list(MODELS.keys()))
    temperature = st.slider("Creativity", 0.0, 1.0, 0.4, 0.05)
    st.markdown("---")
    st.markdown(
        "### 💡 How it works\n"
        "1. Upload your resume\n"
        "2. Paste the job description\n"
        "3. Pick a tool and click generate"
    )
    st.caption("Powered by Groq ⚡ + Streamlit")

api_key = get_api_key(key_input)
model = MODELS[model_label]

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>📄 AI Resume Assistant</h1>
        <p>Analyze, rewrite and perfect your resume in seconds - powered by Groq's lightning-fast LLMs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown('<div class="card"><h3>1️⃣ Your Resume</h3></div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
    resume_text = ""
    if uploaded:
        try:
            resume_text = extract_text(uploaded)
            st.success(f"✅ Loaded **{uploaded.name}** ({len(resume_text):,} characters)")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read file: {e}")
    resume_text = st.text_area(
        "...or paste your resume text",
        value=resume_text,
        height=220,
        placeholder="Paste your resume here...",
    )

with col2:
    st.markdown('<div class="card"><h3>2️⃣ Job Description</h3></div>', unsafe_allow_html=True)
    jd_text = st.text_area(
        "Paste the job posting (optional but recommended)",
        height=340,
        placeholder="Paste the job description here...",
    )

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
st.markdown("### 🚀 Choose a tool")
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 ATS Analysis", "✍️ Rewrite Resume", "💌 Cover Letter", "🎤 Interview Prep"]
)

with tab1:
    st.write("Get an ATS score, strengths, gaps and missing keywords.")
    if st.button("Analyze my resume", key="b1"):
        run_task("analyze", "analysis", api_key, model, temperature, resume_text, jd_text)
    show_result("analyze", "resume_analysis.txt")

with tab2:
    st.write("Get an improved, job-tailored version of your resume.")
    if st.button("Rewrite my resume", key="b2"):
        run_task("rewrite", "improved resume", api_key, model, temperature, resume_text, jd_text)
    show_result("rewrite", "improved_resume.txt")

with tab3:
    st.write("Generate a personalized cover letter for this job.")
    if st.button("Write my cover letter", key="b3"):
        run_task("cover", "cover letter", api_key, model, temperature, resume_text, jd_text)
    show_result("cover", "cover_letter.txt")

with tab4:
    st.write("Practice with likely questions and answer tips based on your resume.")
    if st.button("Prepare me for the interview", key="b4"):
        run_task("interview", "interview prep", api_key, model, temperature, resume_text, jd_text)
    show_result("interview", "interview_prep.txt")

st.markdown(
    "<p style='text-align:center;color:#64748b;margin-top:3rem;'>Built with ❤️ using Streamlit & Groq</p>",
    unsafe_allow_html=True,
)
