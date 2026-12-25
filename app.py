import pandas as pd
import streamlit as st
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from src.classifier import predict_ticket, train_classifier
from src.db import clear_all_tickets, fetch_recent_tickets, init_db, log_ticket
from src.rag_engine import RAGEngine

st.set_page_config(
    page_title="Deskflow — Ticket Triage",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #0B0F17;
        --panel: #111827;
        --panel-2: #161F30;
        --border: #243044;
        --text: #E5E7EB;
        --muted: #94A3B8;
        --accent: #60A5FA;
        --ok: #34D399;
        --warn: #FBBF24;
        --hi: #F87171;
    }

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: var(--bg) !important;
        color: var(--text) !important;
    }
    .block-container {
        max-width: 1120px;
        padding-top: 1.75rem;
        padding-bottom: 3rem;
    }
    .draft-box {
    white-space: pre-line;
    }
    .block-container {
    padding-top: 3.75rem !important;
}
.df-header {
    overflow: visible;
    min-height: 56px;
}
.df-title {
    line-height: 1.3 !important;
    overflow: visible !important;
}
    /* Sidebar matches dark canvas */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {
        background-color: var(--panel) !important;
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] * {
        color: var(--text) !important;
    }

    /* Header */
    .df-header {
        display: flex;
        align-items: center;
        gap: 12px;
        padding-bottom: 1rem;
        border-bottom: 1px solid var(--border);
        margin-bottom: 1.25rem;
    }
    .df-title {
        font-size: 1.4rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        margin: 0;
        color: #F9FAFB;
    }
    .df-sub {
        font-size: 0.88rem;
        color: var(--muted);
        margin: 2px 0 0 0;
    }

    /* Inputs */
    [data-testid="stTextArea"] textarea {
        background-color: var(--panel) !important;
        color: #F9FAFB !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
    }
    [data-testid="stTextArea"] textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 1px var(--accent) !important;
    }
    [data-baseweb="select"] > div {
        background-color: var(--panel) !important;
        border-color: var(--border) !important;
        color: var(--text) !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: var(--panel-2) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 7px !important;
        font-weight: 500 !important;
    }
    .stButton > button:hover {
        border-color: #475569 !important;
        background-color: #1E293B !important;
    }
    .stButton > button[kind="primary"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border-color: #3B82F6 !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8 !important;
    }

    /* Metrics */
    [data-testid="stMetric"] {
        background-color: var(--panel) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        padding: 0.75rem 1rem !important;
    }
    [data-testid="stMetricLabel"] * {
        color: var(--muted) !important;
        font-size: 0.76rem !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    [data-testid="stMetricValue"] * {
        color: #F9FAFB !important;
        font-weight: 650 !important;
    }

    /* Pills */
    .meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 0.4rem 0 1rem 0;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 500;
        background-color: var(--panel);
        border: 1px solid var(--border);
        color: #F3F4F6;
    }
    .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
    .dot-ok { background: var(--ok); }
    .dot-warn { background: var(--warn); }
    .dot-hi { background: var(--hi); }
    .dot-mid { background: var(--warn); }
    .dot-lo { background: var(--muted); }

    /* Draft card */
    .draft-box {
        background-color: var(--panel);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent);
        border-radius: 8px;
        padding: 1rem 1.2rem;
        color: #F3F4F6;
        font-size: 0.93rem;
        line-height: 1.6;
        white-space: pre-wrap;
    }
    .draft-box.escalated {
        border-left-color: var(--warn);
        background-color: #1A160B;
    }

    /* Tabs & Expander */
    [data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--border) !important;
    }
    button[data-baseweb="tab"] {
        color: var(--muted) !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #F9FAFB !important;
    }
    [data-testid="stExpander"] {
        background-color: var(--panel) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
    }

    .df-header {
        background: radial-gradient(circle at 0% 0%, rgba(56, 189, 248, 0.14), transparent 48%);
        overflow: visible;
        min-height: 56px;
    }
    .pill-cat { border-width: 1px; border-style: solid; }
    .draft-box {
        background: linear-gradient(180deg, #121A2B 0%, #0F1624 100%) !important;
        border-top: 3px solid var(--cat-color, #60A5FA) !important;
        white-space: pre-line !important;
    }
    .draft-box.escalated {
        border-top-color: #FBBF24 !important;
        background: linear-gradient(180deg, #1C170C 0%, #121622 100%) !important;
    }
    
    /* Refined deep slate palette */
    .stApp { background-color: #0B1120 !important; color: #F8FAFC !important; }
    section[data-testid="stSidebar"] { background-color: #131C2E !important; border-right: 1px solid #1E293B !important; }
    .block-container { max-width: 1120px; padding-top: 3.75rem !important; padding-bottom: 3rem; }
    textarea, .stTextArea textarea { background-color: #1E293B !important; color: #F8FAFC !important; border: 1px solid #334155 !important; }
    .stButton > button { background-color: #1E293B !important; color: #F8FAFC !important; border: 1px solid #334155 !important; }
    .stButton > button:hover { border-color: #475569 !important; background-color: #243247 !important; }
    .stButton > button[kind="primary"] { background-color: #3B82F6 !important; border-color: #3B82F6 !important; color: #F8FAFC !important; }
    .stButton > button[kind="primary"]:hover { background-color: #2563EB !important; border-color: #2563EB !important; }
    .df-muted, .stCaption { color: #94A3B8 !important; }
    .badge-meta { background: #1E293B; color: #CBD5E1; border: 1px solid #334155; }
    .badge-high { background: rgba(239, 68, 68, 0.15); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.35); }
    .badge-high::before { background: #EF4444; }
    .badge-resolved { background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .badge-resolved::before { background: #10B981; }
    .badge-medium { background: rgba(245, 158, 11, 0.15); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .draft-box, .log-card { background: #162032 !important; border: 1px solid #1E293B !important; border-radius: 10px; }

    </style>
    """,
    unsafe_allow_html=True,
)


CATEGORY_ACCENTS = {
    "Billing": ("#38BDF8", "rgba(56, 189, 248, 0.14)"),
    "Refund": ("#A78BFA", "rgba(167, 139, 250, 0.14)"),
    "Account": ("#F59E0B", "rgba(245, 158, 11, 0.14)"),
    "Technical": ("#34D399", "rgba(52, 211, 153, 0.14)"),
}

if "ticket_input" not in st.session_state:
    st.session_state.ticket_input = ""

CUSTOMER_TEMPLATES = {
    "billing_sop.txt": (
        "Hi there,\n\n"
        "We're sorry your payment had an issue. Failed UPI or card deductions usually reverse "
        "automatically within 3-5 business days. Please share your Transaction ID and payment "
        "date, and if it hasn't reversed after 5 business days, we'll escalate it to our "
        "Finance team as high priority."
    ),
    "refund_sop.txt": (
        "Hi there,\n\n"
        "We've received your refund request. Unused subscriptions within 14 days of purchase "
        "qualify for review, and approved refunds return to your original payment method "
        "within 5-7 business days."
    ),
    "account_sop.txt": (
        "Hi there,\n\n"
        "To help with your account access or 2FA issue, please confirm your registered email "
        "address so we can send a security verification/reset link. Repeated lockouts may "
        "require a quick safety check."
    ),
    "technical_sop.txt": (
        "Hi there,\n\n"
        "Sorry you're hitting an error. Please share your app version, device/OS, and the "
        "steps right before it happened so our team can investigate and share a workaround."
    ),
}

def build_customer_reply(source: str | None, sop_text: str) -> str:
    if source and source in CUSTOMER_TEMPLATES:
        return CUSTOMER_TEMPLATES[source]
    return (
        "Hi there,\n\n"
        "Thanks for reaching out. Here is the relevant guidance from our support team:\n"
        f"{sop_text}"
    )

if "last_result" not in st.session_state:
    st.session_state.last_result = None


def clear_form():
    st.session_state.ticket_input = ""
    st.session_state.last_result = None


def set_sample(text: str):
    st.session_state.ticket_input = text
    st.session_state.last_result = None


@st.cache_resource
def load_models():
    init_db()
    clf = train_classifier()
    rag = RAGEngine()
    return clf, rag


clf, rag = load_models()

with st.sidebar:
    st.markdown("### Routing rules")
    threshold = st.slider(
        "Escalation threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Below this score, the ticket is sent to a human agent.",
    )
    top_k = st.slider("SOP matches (top-k)", min_value=1, max_value=4, value=2)

    st.divider()
    st.markdown("### Pipeline")
    st.markdown(
        "1. TF-IDF + Logistic Regression  \n"
        "2. Keyword priority check  \n"
        "3. FAISS cosine retrieval  \n"
        "4. Threshold escalation gate  \n"
        "5. SQLite log"
    )

st.markdown(
    """
    <div class="df-header">
        <svg width="28" height="28" viewBox="0 0 28 28" fill="none" aria-hidden="true">
            <rect x="2" y="2" width="24" height="24" rx="6" fill="#1E293B" stroke="#60A5FA" stroke-width="1.4"/>
            <path d="M8 10.5H20M8 14.5H16M8 18.5H13" stroke="#60A5FA" stroke-width="1.8" stroke-linecap="round"/>
        </svg>
        <div>
            <p class="df-title">Deskflow</p>
            <p class="df-sub">Support ticket triage, SOP grounding, and escalation log</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_triage, tab_log = st.tabs(["Triage", "Log & metrics"])

with tab_triage:
    st.caption("Sample inputs")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.button("Billing", use_container_width=True, on_click=set_sample, args=("My UPI payment failed twice but money was deducted.",))
    c2.button("Refund", use_container_width=True, on_click=set_sample, args=("I want a refund for my unused subscription purchased 3 days ago.",))
    c3.button("Account", use_container_width=True, on_click=set_sample, args=("My account is locked and I lost access to my 2FA device.",))
    c4.button("Technical", use_container_width=True, on_click=set_sample, args=("The app crashes on startup with error code ERR-502.",))
    c5.button("Off-topic", use_container_width=True, on_click=set_sample, args=("Can you recommend a good movie to watch tonight?",))

    st.text_area(
        "Ticket message",
        key="ticket_input",
        placeholder="Paste a customer message here...",
        height=120,
    )

    act1, act2, _ = st.columns([1.4, 0.8, 5.8])
    run_btn = act1.button("Run triage", type="primary", use_container_width=True)
    act2.button("Clear", use_container_width=True, on_click=clear_form)

    if run_btn:
        text = st.session_state.ticket_input.strip()
        if not text:
            st.warning("Enter a ticket message first.")
        else:
            pred = predict_ticket(text, clf)
            retrieved = rag.retrieve(text, top_k=top_k)

            if not retrieved:
                top_score = 0.0
                status = "NEEDS_HUMAN_REVIEW"
                reply = "No matching SOP found. Routed to human queue."
            else:
                top_score = retrieved[0]["score"]
                if top_score < threshold:
                    status = "NEEDS_HUMAN_REVIEW"
                    reply = (
                        f"Score {top_score:.3f} is below threshold {threshold:.2f}. "
                        "Routed to human review without drafting a response."
                    )
                else:
                    best = retrieved[0]
                    status = "AUTO_DRAFTED"
                    reply = build_customer_reply(best["source"], best["text"])

            top_source = retrieved[0]["source"] if retrieved else None
            row_id = log_ticket(
                ticket_text=text,
                category=pred["category"],
                priority=pred["priority"],
                classifier_confidence=pred["confidence"],
                rag_score=top_score,
                status=status,
                top_source=top_source,
                draft_reply=reply,
            )

            st.session_state.last_result = {
                "row_id": row_id,
                "pred": pred,
                "top_score": top_score,
                "status": status,
                "reply": reply,
                "sources": retrieved,
            }

    res = st.session_state.last_result
    if res:
        pred = res["pred"]
        is_auto = res["status"] == "AUTO_DRAFTED"
        prio = pred["priority"]
        prio_dot = "dot-hi" if prio == "HIGH" else ("dot-mid" if prio == "MEDIUM" else "dot-lo")
        status_dot = "dot-ok" if is_auto else "dot-warn"

        st.divider()
        st.markdown(
            f"""
            <div class="meta-strip">
                <span class="pill">Ticket #{res['row_id']}</span>
                <span class="pill">{pred['category']}</span>
                <span class="pill"><span class="dot {prio_dot}"></span>{prio}</span>
                <span class="pill"><span class="dot {status_dot}"></span>{res['status'].replace('_', ' ').title()}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Classifier confidence", f"{pred['confidence'] * 100:.1f}%")
        m2.metric("Top SOP match", f"{res['top_score']:.3f}")
        m3.metric("Threshold", f"{threshold:.2f}")

        st.caption("Drafted response")
        box_class = "draft-box" if is_auto else "draft-box escalated"
        st.markdown(f'<div class="{box_class}">{res["reply"]}</div>', unsafe_allow_html=True)

        with st.expander("Retrieved SOP chunks"):
            if not res["sources"]:
                st.write("None.")
            for s in res["sources"]:
                st.markdown(f"**{s['source']}** — `{s['score']:.3f}`")
                st.write(s["text"])

with tab_log:
    rows = fetch_recent_tickets(limit=200)
    if not rows:
        st.info("No tickets logged yet.")
    else:
        df = pd.DataFrame(rows)
        total = len(df)
        auto_n = int((df["status"] == "AUTO_DRAFTED").sum())
        esc_n = total - auto_n

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Logged", total)
        k2.metric("Auto-drafted", auto_n)
        k3.metric("Escalated", esc_n)
        k4.metric("Mean SOP score", f"{df['rag_score'].mean():.2f}")

        f1, f2, f3, f4 = st.columns([2, 2, 1.3, 1.3])
        cat_sel = f1.multiselect("Category", sorted(df["category"].unique()))
        st_sel = f2.multiselect("Status", sorted(df["status"].unique()))

        view_df = df.copy()
        if cat_sel:
            view_df = view_df[view_df["category"].isin(cat_sel)]
        if st_sel:
            view_df = view_df[view_df["status"].isin(st_sel)]

        f3.download_button(
            "Export CSV",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="tickets.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if f4.button("Clear log", use_container_width=True):
            clear_all_tickets()
            st.session_state.last_result = None
            st.rerun()

        ch1, ch2 = st.columns(2)
        with ch1:
            st.caption("By category")
            st.bar_chart(view_df["category"].value_counts(), color="#38BDF8")
        with ch2:
            st.caption("By status")
            st.bar_chart(view_df["status"].value_counts(), color="#A78BFA")

        st.dataframe(view_df, use_container_width=True, hide_index=True)  