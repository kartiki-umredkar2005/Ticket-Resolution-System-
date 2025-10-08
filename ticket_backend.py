import os
import re
import uuid
import smtplib
import pandas as pd
import gspread
import faiss
import requests
import json
from oauth2client.service_account import ServiceAccountCredentials
from sentence_transformers import SentenceTransformer
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv
import wikipediaapi

# --- Environment Variable Loading ---
load_dotenv()

# --- Constants ---
TRAINING_DATA_SHEET_NAME = "customer_support_tickets"
NEW_TICKETS_SHEET_NAME = "NewSupportTickets"
LOCAL_CSV_LOG_FILE = "user_ticket_logs.csv"
MODEL_NAME = 'all-MiniLM-L6-v2'
SIMILARITY_THRESHOLD = 0.9
REPEAT_TICKET_COUNT = 3
RECENT_TICKET_WINDOW = 10

# --- Google Sheets Connection ---
def get_google_sheets_client():
    """Establishes a connection to Google Sheets API using credentials."""
    try:
        scope = ["https://spreadsheets.google.com/feeds", 'https://www.googleapis.com/auth/spreadsheets',
                 "https://www.googleapis.com/auth/drive.file", "https://www.googleapis.com/auth/drive"]
        creds = ServiceAccountCredentials.from_json_keyfile_name("credentials.json", scope)
        client = gspread.authorize(creds)
        return client
    except Exception as e:
        print(f"Error connecting to Google Sheets: {e}")
        return None

# --- Data Loading and Processing ---
def load_and_process_data(client, sheet_name):
    """Loads data from a Google Sheet and returns it as a pandas DataFrame with standardized column names."""
    try:
        sheet = client.open(sheet_name).sheet1
        data = sheet.get_all_records(head=1)
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        if not df.empty:
            df = df.astype(str)
            df.columns = [str(col).lower().replace(' ', '_') for col in df.columns]
        return df
    except gspread.exceptions.SpreadsheetNotFound:
        print(f"Error: Spreadsheet '{sheet_name}' not found.")
        return pd.DataFrame()
    except Exception as e:
        print(f"An error occurred while loading data from '{sheet_name}': {e}")
        return pd.DataFrame()

# --- AI and Embedding Model Functions ---
def load_embedding_model():
    """Loads the SentenceTransformer model from Hugging Face."""
    try:
        model = SentenceTransformer(MODEL_NAME)
        return model
    except Exception as e:
        print(f"Error loading embedding model: {e}")
        return None

def create_faiss_index(model, texts):
    """Creates a FAISS index for fast similarity search."""
    try:
        embeddings = model.encode(texts.tolist(), convert_to_tensor=True)
        embeddings_np = embeddings.cpu().numpy()
        index = faiss.IndexFlatL2(embeddings_np.shape[1])
        faiss.normalize_L2(embeddings_np)
        index.add(embeddings_np)
        return index
    except Exception as e:
        print(f"Error creating FAISS index: {e}")
        return None

def search_knowledge_base(query, model, index, df, top_k=3):
    """Searches the knowledge base for similar past tickets."""
    query_embedding = model.encode([query], convert_to_tensor=True).cpu().numpy()
    faiss.normalize_L2(query_embedding)
    distances, indices = index.search(query_embedding, top_k)
    results = df.iloc[indices[0]].copy()
    results['similarity'] = 1 - (distances[0]**2) / 2
    return results

def wikipedia_search(query, lang='en'):
    """Performs a search on Wikipedia to get external context."""
    try:
        wiki_wiki = wikipediaapi.Wikipedia('AI Support Agent (internship.project/1.0)', lang)
        page = wiki_wiki.page(query)
        if page.exists():
            return page.summary[0:500]
    except Exception as e:
        print(f"Error searching Wikipedia: {e}")
    return "No relevant external information found."

# --- Core AI Logic (RAG) ---
def call_ollama(prompt):
    """Sends a prompt to the local Ollama model and gets a response."""
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "phi3", "prompt": prompt, "stream": False, "format": "json"}
        )
        response.raise_for_status()
        return json.loads(response.text)["response"]
    except requests.exceptions.RequestException as e:
        print(f"Error calling Ollama: {e}")
        return "Error: Could not connect to the local AI model. Please ensure Ollama is running and accessible."

def extract_json_from_string(text):
    """Finds and parses a JSON object from a string, even with surrounding text."""
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        json_str = match.group(0)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            return None
    return None

def handle_ticket_inquiry(query, model, index, df):
    """Main function to handle a user query using the RAG pipeline."""
    context = "No internal knowledge found."
    if index and not df.empty:
        retrieved_docs = search_knowledge_base(query, model, index, df)
        context_lines = []
        for _, row in retrieved_docs.iterrows():
            issue = row.get('description', 'N/A')
            resolution = row.get('resolution', row.get('solution', 'No resolution found.'))
            context_lines.append(f"- Past Issue: {issue}\n- Resolution: {resolution}")
        context = "\n".join(context_lines)

    external_context = wikipedia_search(query)

    prompt = f"""
    You are an expert AI support agent. Your task is to analyze a customer's problem and provide a structured, helpful response based ONLY on the context provided.
    **Internal Knowledge Base (Past Similar Tickets):**
    {context}
    **External Knowledge (from Wikipedia):**
    {external_context}
    **Customer's Current Problem:**
    "{query}"
    ---
    **CRITICAL INSTRUCTIONS:**
    You MUST respond with a single, valid JSON object and nothing else.
    The JSON object MUST contain all four of the following keys: "category", "sentiment", "priority", and "solution".
    The "solution" key's value MUST be a helpful, step-by-step resolution for the customer. Do not leave it empty.

    **EXAMPLE OUTPUT FORMAT (JSON ONLY):**
    {{
      "category": "Billing Issue",
      "sentiment": "Negative",
      "priority": "High",
      "solution": "We are sorry to hear you were charged twice. Please follow these steps to resolve the issue: 1. Check your bank statement to confirm the duplicate charge. 2. Forward a screenshot of the statement to our support email. 3. A refund will be processed within 3-5 business days."
    }}
    """
    ai_response_text = call_ollama(prompt)
    response_data = extract_json_from_string(ai_response_text)

    if response_data:
        solution_raw = response_data.get("solution", "I am unable to provide a specific solution from the AI's response.")
        
        if isinstance(solution_raw, dict):
            sorted_steps = sorted(solution_raw.items(), key=lambda item: int(re.search(r'\d+', item[0]).group()) if re.search(r'\d+', item[0]) else 99)
            solution = "\n".join([f"{i+1}. {step_text}" for i, (step_key, step_text) in enumerate(sorted_steps)])
        else:
            solution = str(solution_raw)

        category = response_data.get("category", "Uncategorized")
        sentiment = response_data.get("sentiment", "Neutral")
        priority = response_data.get("priority", "Medium")
    else:
        solution = f"The AI model provided a response, but it was not in the expected JSON format. Raw response: {ai_response_text}"
        category = "Uncategorized"
        sentiment = "Neutral"
        priority = "Medium"

    return solution, category, sentiment, priority

# --- Data Saving Functions ---
def save_new_ticket(client, ticket_data):
    """Saves a new ticket to the Google Sheet with an updated status."""
    try:
        sheet = client.open(NEW_TICKETS_SHEET_NAME).sheet1
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ticket_id = str(uuid.uuid4())[:8]
        status = "AI Responded"
        
        complete_ticket_data = {
            "Ticket ID": ticket_id, "Customer Name": ticket_data["Customer Name"],
            "Customer Email": ticket_data["Customer Email"], "Issue Summary": ticket_data["Issue Summary"],
            "Status": status, "Resolution": ticket_data["Resolution"], "Timestamp": timestamp,
            "Problem Category": ticket_data["Problem Category"], "Sentiment": ticket_data["Sentiment"],
            "Priority": ticket_data["Priority"]
        }
        
        headers = sheet.row_values(1)
        row_to_insert = [str(complete_ticket_data.get(h, "")) for h in headers]

        sheet.append_row(row_to_insert)
        return True, "Ticket successfully logged in Google Sheets.", complete_ticket_data
    except Exception as e:
        print(f"Error saving to Google Sheets: {e}")
        return False, f"Error: Could not save ticket to Google Sheets. {e}", ticket_data

def save_ticket_to_csv(ticket_data):
    """Saves a new ticket to a local CSV file for redundancy."""
    try:
        df = pd.DataFrame([ticket_data])
        file_exists = os.path.isfile(LOCAL_CSV_LOG_FILE)
        df.to_csv(LOCAL_CSV_LOG_FILE, mode='a', header=not file_exists, index=False)
        return True
    except Exception as e:
        print(f"Error saving to CSV: {e}")
        return False

# --- Automated Alert System ---
def send_alert_email(issue_summary):
    sender_email = os.getenv("SENDER_EMAIL")
    sender_password = os.getenv("SENDER_PASSWORD")
    recipient_email = os.getenv("RECIPIENT_EMAIL")

    if not all([sender_email, sender_password, recipient_email]):
        print("Email credentials not found in .env file. Skipping alert.")
        return

    subject = "ALERT: Repeated Customer Issue Detected"
    body = f"""Hello Support Team,
The AI system has detected a recurring issue being reported by multiple users.
Please investigate this potential trending problem.
**Detected Issue Summary:**
"{issue_summary}"
This is an automated alert.
- Aether Support AI"""
    
    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = recipient_email
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(sender_email, sender_password)
            server.send_message(msg)
            print("Alert email sent successfully.")
    except Exception as e:
        print(f"Failed to send alert email: {e}")

def check_for_repeated_issues_and_alert(current_issue, model):
    """Checks for repeated issues and sends an alert if a threshold is met."""
    client = get_google_sheets_client()
    if not client: return
    
    recent_tickets_df = load_and_process_data(client, NEW_TICKETS_SHEET_NAME)
    if recent_tickets_df.empty or 'issue_summary' not in recent_tickets_df.columns or len(recent_tickets_df) < REPEAT_TICKET_COUNT:
        return
        
    recent_issues = recent_tickets_df.tail(RECENT_TICKET_WINDOW)['issue_summary']
    if recent_issues.empty: return

    all_issues_for_check = pd.concat([recent_issues, pd.Series([current_issue])])
    temp_index = create_faiss_index(model, all_issues_for_check)
    if not temp_index: return

    search_df = pd.DataFrame({'description': all_issues_for_check})
    results = search_knowledge_base(current_issue, model, temp_index, search_df)
    
    similar_tickets = results[results['similarity'] >= SIMILARITY_THRESHOLD]
    
    if len(similar_tickets) >= REPEAT_TICKET_COUNT:
        print(f"Repeated issue detected! Sending alert for: {current_issue}")
        send_alert_email(current_issue)

