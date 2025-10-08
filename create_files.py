import os

# Force the base path to D drive
base_path = r"D:\ticket_resolution"

# Make sure the folder exists
os.makedirs(base_path, exist_ok=True)

files_content = {
    "milestone3.py": '''"""
Milestone 3 Backend (RAG + FAISS Index + Agent)
"""

def main():
    print("Milestone 3 backend placeholder. Will implement FAISS + RAG here.")

if __name__ == "__main__":
    main()
''',

    "milestone3_app.py": '''"""
Milestone 3 Streamlit Frontend
"""

import streamlit as st

def main():
    st.title("🎫 Ticket Resolution System - Milestone 3")
    st.write("This is the Streamlit UI placeholder. Will connect with milestone3.py backend.")

if __name__ == "__main__":
    main()
'''
}

# Create files directly in D drive
for filename, content in files_content.items():
    file_path = os.path.join(base_path, filename)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"✅ Created: {file_path}")
