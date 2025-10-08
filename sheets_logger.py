import os
import gspread
from google.oauth2 import service_account

class SheetsLogger:
    def __init__(self, spreadsheet_id: str, worksheet_name: str, header: list[str]):
        creds = service_account.Credentials.from_service_account_file(
            os.getenv("GCP_SERVICE_ACCOUNT_JSON"),
            scopes=["https://www.googleapis.com/auth/spreadsheets"]
        )
        client = gspread.authorize(creds)
        self.sheet = client.open_by_key(spreadsheet_id)
        try:
            self.worksheet = self.sheet.worksheet(worksheet_name)
        except gspread.WorksheetNotFound:
            self.worksheet = self.sheet.add_worksheet(worksheet_name, rows="1000", cols="20")
        # Ensure header row
        existing = self.worksheet.row_values(1)
        if existing != header:
            self.worksheet.update([header], range_name="A1")

    def append(self, row: list[str]):
        self.worksheet.append_row(row, value_input_option="USER_ENTERED")
