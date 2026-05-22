# ── Dark theme palette
BG      = "#0f1117"   # background utama
BG2     = "#1a1d2e"   # card / surface
BG3     = "#22263a"   # card hover / border kontras
BORDER  = "#2d3148"
TEXT    = "#e8eaf0"
MUTED   = "#8892aa"
ACCENT  = "#4f6ef7"   # biru utama
SUCCESS = "#22c55e"
DANGER  = "#ef4444"

GLOBAL_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    color: {TEXT};
}}

/* ── Background */
.stApp {{ background: {BG}; }}
.main .block-container {{ padding-top: 1.5rem; }}

/* ── Semua teks default jadi terang */
p, span, label, div, h1, h2, h3, h4, h5, h6,
.stMarkdown, .stText {{ color: {TEXT} !important; }}

/* ── Sidebar */
[data-testid="stSidebar"] {{ background: #13151f !important; }}
[data-testid="stSidebar"] * {{ color: #c5c8d4 !important; }}
[data-testid="stSidebar"] hr {{ border-color: {BORDER} !important; }}

/* Menargetkan tombol panah di berbagai versi Streamlit */
[data-testid="collapsedControl"], 
[data-testid="stSidebarCollapsedControl"] {{
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    color: #c5c8d4 !important; /* Pastikan warnanya tidak sama dengan background */
}}

/* ── Navbar / page links di sidebar */
[data-testid="stSidebarNav"] a {{
    color: #9099b8 !important;
    border-radius: 8px;
    padding: 0.4rem 0.75rem;
    display: block;
    text-decoration: none;
    font-size: 0.88rem;
    font-weight: 500;
    transition: all 0.15s;
}}

[data-testid="stSidebarNav"] a:hover {{
    background: {BG3} !important;
    color: {TEXT} !important;
}}
[data-testid="stSidebarNav"] a[aria-current="page"] {{
    background: {ACCENT}22 !important;
    color: #a5b4fc !important;
    font-weight: 600;
    border-left: 3px solid {ACCENT};
}}

/* ── Metric */
[data-testid="stMetric"] {{
    background: {BG2};
    border-radius: 10px;
    padding: 1rem 1.1rem;
    border: 1px solid {BORDER};
}}
[data-testid="stMetricValue"] {{
    font-size: 1.4rem !important;
    font-weight: 700 !important;
    color: {TEXT} !important;
}}
[data-testid="stMetricLabel"] {{
    font-size: 0.78rem !important;
    color: {MUTED} !important;
    font-weight: 500 !important;
}}

/* ── Buttons */
.stButton > button {{
    background: {ACCENT};
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.5rem;
    font-size: 0.88rem;
    font-weight: 600;
    width: 100%;
    transition: background 0.2s;
}}
.stButton > button:hover {{ background: #3d5ce0; }}

/* ── Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    background: {BG2};
    border-radius: 8px;
    padding: 4px;
    gap: 2px;
    border: 1px solid {BORDER};
}}
[data-testid="stTabs"] [data-baseweb="tab"] {{
    font-size: 0.85rem;
    font-weight: 500;
    color: {MUTED} !important;
    background: transparent;
    border-radius: 6px;
    padding: 0.4rem 1rem;
    border: none !important;
}}
[data-testid="stTabs"] [aria-selected="true"] {{
    background: {ACCENT} !important;
    color: white !important;
    font-weight: 600 !important;
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
    display: none !important;
}}

/* ── Selectbox / input */
[data-testid="stSelectbox"] > div > div,
[data-testid="stSlider"] > div {{
    background: {BG2} !important;
    border-color: {BORDER} !important;
    color: {TEXT} !important;
}}
div[data-baseweb="select"] > div {{
    background: {BG2} !important;
    border-color: {BORDER} !important;
    color: {TEXT} !important;
}}

/* ── Dataframe */
[data-testid="stDataFrame"] {{
    border-radius: 10px;
    border: 1px solid {BORDER};
    overflow: hidden; /* Memastikan sudut membulat diterapkan dengan baik */
}}

/* Memastikan teks di dalam dataframe terlihat */
[data-testid="stDataFrame"] * {{
    color: {TEXT} !important; 
}}

/* Warna background untuk header tabel (jika diperlukan) */
th {{
    background-color: {BG3} !important;
}}
/* ── Expander */
[data-testid="stExpander"] {{
    background: {BG2} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px !important;
}}
[data-testid="stExpander"] summary {{
    color: {TEXT} !important;
}}

/* ── Alert boxes */
[data-testid="stAlert"] {{
    border-radius: 10px !important;
}}

/* ── File uploader */
[data-testid="stFileUploader"] {{
    background: {BG2};
    border: 1px dashed {BORDER};
    border-radius: 10px;
}}

/* ── HR */
hr {{ border-color: {BORDER}; margin: 1.25rem 0; }}

/* ── Form Container (Tambahkan di sini) ── */
[data-testid="stForm"] {{
    background-color: {BG2} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px !important;
    padding: 1.5rem !important;
}}

/* ── Hide chrome */
#MainMenu, footer {{ visibility: hidden; }}
header {{ background: transparent !important; }}
</style>
"""

SIDEBAR_NAV = """
<div style="padding: 1.25rem 1rem 0.5rem;">
    <div style="font-size:1.2rem; font-weight:700; color:#ffffff; margin-bottom:0.15rem;">
        MindScan
    </div>
    <div style="font-size:0.72rem; color:#6878a8; letter-spacing:0.06em;
                text-transform:uppercase; margin-bottom:1.5rem;">
        Teen Mental Health
    </div>
    <hr style="border-color:#2d3148; margin-bottom:1rem;">
</div>
"""

def page_header(icon, title, subtitle):
    return f"""
<div style="padding: 1.5rem 0 1rem;">
    <h1 style="font-size:1.75rem; font-weight:700; color:#e8eaf0 !important;
               margin:0 0 0.35rem; line-height:1.2;">{icon} {title}</h1>
    <p style="color:#8892aa !important; font-size:0.92rem; margin:0;">{subtitle}</p>
</div>
"""

def card(content, bg=BG2, border=BORDER):
    return f"""
<div style="background:{bg}; border:1px solid {border}; border-radius:10px;
            padding:1.1rem 1.25rem; margin-bottom:0.75rem; color:#e8eaf0;">
    {content}
</div>"""
