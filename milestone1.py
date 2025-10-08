# clear_logs.py
import pandas as pd
from pathlib import Path

logs_path = Path("user_ticket_logs.csv")
if logs_path.exists():
    logs_path.unlink()
    print("Old ticket logs cleared.")
else:
    print("No ticket logs found.")


