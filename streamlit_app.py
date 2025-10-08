import streamlit as st
import pandas as pd
import altair as alt
from ticket_backend import (
    get_google_sheets_client,
    load_and_process_data,
    load_embedding_model,
    create_faiss_index,
    handle_ticket_inquiry,
    save_new_ticket,
    save_ticket_to_csv,
    check_for_repeated_issues_and_alert,
    TRAINING_DATA_SHEET_NAME,
    NEW_TICKETS_SHEET_NAME
)
import datetime

# --- Page Configuration ---
st.set_page_config(
    page_title="Aether Support AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for New Blue/Black Dark Theme ---
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #010409;
        border-right: 1px solid #30363d;
    }
    [data-testid="stSidebar"] .stButton button {
        background-color: transparent;
        color: #c9d1d9;
        border: 1px solid #238636;
        border-radius: 8px;
        width: 100%;
        text-align: left;
        padding: 12px 20px;
        font-size: 16px;
        transition: all 0.2s ease-in-out;
        margin-bottom: 8px;
    }
    [data-testid="stSidebar"] .stButton button:hover {
        background-color: #238636;
        color: white;
        border-color: #2ea043;
    }
    [data-testid="stSidebar"] .stButton button:focus {
        box-shadow: 0 0 0 3px #23863666;
        background-color: #238636;
        color: white;
    }
    [data-testid="stSidebar"] h1 {
        color: #ffffff;
        text-align: center;
    }
    [data-testid="stSidebar"] .stInfo {
        background-color: #161b22;
        border-radius: 8px;
    }

    /* KPI Card styling */
    .kpi-card {
        background-color: #161b22;
        padding: 2rem;
        border-radius: 10px;
        border: 1px solid #30363d;
        text-align: center;
        transition: transform 0.2s ease-in-out, box-shadow 0.2s ease-in-out;
    }
    .kpi-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
    }
    .kpi-title { font-size: 1.1rem; color: #8b949e; font-weight: 600; margin-bottom: 10px;}
    .kpi-value { font-size: 2.8rem; color: #c9d1d9; font-weight: 700; }
    .kpi-delta { font-size: 1rem; color: #2ea043; }

    /* General Content Card */
    .content-card {
        background-color: #161b22;
        padding: 2.5rem;
        border-radius: 10px;
        border: 1px solid #30363d;
    }

    /* Main titles and text */
    h1, h2, h3, p, .stMarkdown {
        color: #c9d1d9;
    }
    .stTextInput > div > div > input, .stTextArea > div > div > textarea {
        background-color: #0d1117;
        color: #c9d1d9;
        border: 1px solid #30363d;
        border-radius: 6px;
    }
    
</style>
""", unsafe_allow_html=True)

# --- State Management ---
if 'page' not in st.session_state: st.session_state.page = 'Submit a Ticket'
if 'chat_history' not in st.session_state: st.session_state.chat_history = []

def change_page(page_name):
    st.session_state.page = page_name

# --- Data and Model Loading (Cached) ---
@st.cache_resource(show_spinner="Connecting to Knowledge Base and AI Models...")
def load_all_resources():
    client = get_google_sheets_client()
    if not client:
        st.error("Failed to connect to Google Sheets. Please check credentials.json.")
        return None
    model = load_embedding_model()
    if not model:
        st.error("Failed to load the embedding model.")
        return None
    training_df = load_and_process_data(client, TRAINING_DATA_SHEET_NAME)
    index = create_faiss_index(model, training_df['description']) if not training_df.empty else None
    return {"client": client, "training_df": training_df, "model": model, "index": index}

data_resources = load_all_resources()

# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown("<h1 style='font-size: 24px;'>Aether Support AI</h1>", unsafe_allow_html=True)
    st.markdown("---")
    st.button("📊 Dashboard", on_click=change_page, args=('Dashboard',), use_container_width=True)
    st.button("📝 Submit a Ticket", on_click=change_page, args=('Submit a Ticket',), use_container_width=True)
    st.button("🎫 Ticket Management", on_click=change_page, args=('Ticket Management',), use_container_width=True)
    st.button("📈 Analytics", on_click=change_page, args=('Analytics',), use_container_width=True)
    st.button("💬 AI Chat", on_click=change_page, args=('AI Chat',), use_container_width=True)
    st.markdown("---")
    st.header("Settings")
    st.button("⚙️ Integrations", on_click=change_page, args=('Integrations',), use_container_width=True)
    st.info("Automated email alerts for repeated issues are active.")

# --- Page Routing ---
if data_resources:
    if st.session_state.page == 'Dashboard':
        st.title("Live Support Dashboard")
        st.markdown("### Key Performance Indicators (Real-Time)")

        tickets_df = load_and_process_data(data_resources["client"], NEW_TICKETS_SHEET_NAME)

        if tickets_df.empty:
            st.info("No ticket data available to display stats.")
        else:
            total_tickets = len(tickets_df)
            
            if 'timestamp' in tickets_df.columns:
                tickets_df['timestamp_dt'] = pd.to_datetime(tickets_df['timestamp'], errors='coerce')
                today = datetime.date.today()
                tickets_today = tickets_df[tickets_df['timestamp_dt'].dt.date == today]
                solved_today = len(tickets_today)
            else: solved_today = "N/A"

            if 'resolution' in tickets_df.columns:
                resolved_count = tickets_df[tickets_df['resolution'].str.len() > 20].shape[0]
                resolution_rate = f"{(resolved_count / total_tickets) * 100:.1f}%" if total_tickets > 0 else "0%"
            else: resolution_rate = "N/A"

            if 'status' in tickets_df.columns:
                pending_queries = tickets_df[tickets_df['status'] == 'Pending AI'].shape[0]
            else: pending_queries = "N/A"

            col1, col2, col3, col4 = st.columns(4)
            with col1: st.markdown(f'<div class="kpi-card"><div class="kpi-title">Total Tickets</div><div class="kpi-value">{total_tickets}</div><div class="kpi-delta">&nbsp;</div></div>', unsafe_allow_html=True)
            with col2: st.markdown(f'<div class="kpi-card"><div class="kpi-title">Handled Today</div><div class="kpi-value">{solved_today}</div><div class="kpi-delta">&nbsp;</div></div>', unsafe_allow_html=True)
            with col3: st.markdown(f'<div class="kpi-card"><div class="kpi-title">Resolution Rate</div><div class="kpi-value">{resolution_rate}</div><div class="kpi-delta">&nbsp;</div></div>', unsafe_allow_html=True)
            with col4: st.markdown(f'<div class="kpi-card"><div class="kpi-title">Pending Queries</div><div class="kpi-value">{pending_queries}</div><div class="kpi-delta" style="color: #e53e3e;">Live</div></div>', unsafe_allow_html=True)

    elif st.session_state.page == 'Submit a Ticket':
        st.title("AI-Powered Ticket Resolution")
        st.markdown("Describe your issue below. Our AI will analyze it against our knowledge base to provide an instant solution or escalate it appropriately.")
        
        with st.container():
            st.markdown('<div class="content-card">', unsafe_allow_html=True)
            with st.form("ticket_form"):
                customer_name = st.text_input("Your Name", placeholder="e.g., Jane Doe")
                customer_email = st.text_input("Your Email", placeholder="e.g., jane.doe@example.com")
                issue_summary = st.text_area("Issue Summary", placeholder="Please provide a detailed description...", height=200)
                submitted = st.form_submit_button("Get AI Solution", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        if submitted:
            if not all([customer_name, customer_email, issue_summary]):
                st.error("Please fill out all fields.")
            else:
                with st.spinner("AI is analyzing your ticket..."):
                    ai_solution, category, sentiment, priority = handle_ticket_inquiry(issue_summary, data_resources["model"], data_resources["index"], data_resources["training_df"])
                    ticket_data = {
                        "Customer Name": customer_name, "Customer Email": customer_email, 
                        "Issue Summary": issue_summary, "Resolution": ai_solution, 
                        "Problem Category": category, "Sentiment": sentiment, "Priority": priority
                    }
                    success, message, complete_ticket_data = save_new_ticket(data_resources["client"], ticket_data)
                    
                    if success:
                        st.success(message)
                        save_ticket_to_csv(complete_ticket_data)
                        check_for_repeated_issues_and_alert(issue_summary, data_resources["model"])
                    else:
                        st.error(message)

                st.markdown("---")
                st.markdown('<div class="content-card">', unsafe_allow_html=True)
                st.subheader("AI Generated Solution")
                st.info(f"**Category:** {category} | **Sentiment:** {sentiment} | **Priority:** {priority}")
                st.markdown(ai_solution)
                st.markdown('</div>', unsafe_allow_html=True)

    elif st.session_state.page == 'Ticket Management':
        st.title("Ticket Management")
        st.markdown("View all tickets submitted to the system.")
        tickets_df = load_and_process_data(data_resources["client"], NEW_TICKETS_SHEET_NAME)
        if not tickets_df.empty:
            st.dataframe(tickets_df, use_container_width=True)
        else:
            st.info("No new tickets have been submitted yet.")

    elif st.session_state.page == 'Analytics':
        st.title("Real-Time Ticket Analytics")
        st.markdown("### Visual Reports from Live Data")
        tickets_df = load_and_process_data(data_resources["client"], NEW_TICKETS_SHEET_NAME)
        if tickets_df.empty:
            st.info("No ticket data available to display analytics.")
        else:
            st.subheader("Tickets by Category")
            if 'problem_category' in tickets_df.columns:
                category_counts = tickets_df['problem_category'].value_counts().reset_index()
                category_counts.columns = ['Category', 'Tickets']
                pie_chart = alt.Chart(category_counts).mark_arc(innerRadius=70).encode(
                    theta=alt.Theta(field="Tickets", type="quantitative"),
                    color=alt.Color(field="Category", type="nominal", title="Category")
                ).properties(title="Live Tickets by Category")
                st.altair_chart(pie_chart, use_container_width=True)
            else: st.warning("Problem Category data not available.")

            st.markdown("---")
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Tickets by Priority")
                if 'priority' in tickets_df.columns:
                    priority_counts = tickets_df['priority'].value_counts().reset_index()
                    priority_counts.columns = ['Priority', 'Tickets']
                    priority_chart = alt.Chart(priority_counts).mark_bar().encode(
                        x=alt.X('Priority', sort=['Low', 'Medium', 'High'], title="Priority"),
                        y=alt.Y('Tickets', title="Number of Tickets"),
                        color=alt.Color('Priority', scale=alt.Scale(
                            domain=['Low', 'Medium', 'High'],
                            range=['#2ea043', '#f0a500', '#e02424']
                        ))
                    ).properties(title="Live Tickets by Priority")
                    st.altair_chart(priority_chart, use_container_width=True)
                else: st.warning("Priority data not available.")
            with col2:
                st.subheader("Tickets by Sentiment")
                if 'sentiment' in tickets_df.columns:
                    sentiment_counts = tickets_df['sentiment'].value_counts().reset_index()
                    sentiment_counts.columns = ['Sentiment', 'Tickets']
                    sentiment_chart = alt.Chart(sentiment_counts).mark_bar().encode(
                        x=alt.X('Sentiment', sort=None, title="Sentiment"),
                        y=alt.Y('Tickets', title="Number of Tickets"),
                        color=alt.Color('Sentiment', scale=alt.Scale(
                            domain=['Positive', 'Negative', 'Neutral'],
                            range=['#2ea043', '#e02424', '#8b949e']
                        ))
                    ).properties(title="Live Tickets by Sentiment")
                    st.altair_chart(sentiment_chart, use_container_width=True)
                else: st.warning("Sentiment data not available.")

    elif st.session_state.page == 'AI Chat':
        st.title("AI Chat Assistant")
        st.markdown("Have a direct conversation with the support AI.")
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]): st.markdown(message["content"])
        if prompt := st.chat_input("Ask a question..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"): st.markdown(prompt)
            with st.spinner("AI is thinking..."):
                response, _, _, _ = handle_ticket_inquiry(prompt, data_resources["model"], data_resources["index"], data_resources["training_df"])
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                with st.chat_message("assistant"): st.markdown(response)

    elif st.session_state.page == 'Integrations':
        st.title("AI Configuration & Integrations")
        st.markdown('<div class="content-card"><h3>AI Configuration</h3><ul><li><b>Language Model:</b> Ollama (`phi3`)</li><li><b>Embedding Model:</b> Hugging Face (`all-MiniLM-L6-v2`)</li><li><b>Search Agent:</b> Wikipedia API</li></ul></div>', unsafe_allow_html=True)
        st.markdown('<div class="content-card" style="margin-top: 2rem;"><h3>Data Integrations</h3><ul><li><b>Google Sheets:</b> Primary database.</li><li><b>Email (SMTP):</b> Automated alerting.</li><li><b>Local CSV Log:</b> Redundant data log.</li></ul></div>', unsafe_allow_html=True)
else:
    st.error("Failed to load critical resources. Please check the terminal for errors.")

