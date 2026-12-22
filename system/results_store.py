import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "results" / "garbage_results.xlsx"
DEFAULT_CREDENTIALS = ROOT / "credentials" / "service_account.json"

load_dotenv(ROOT / ".env")

PREDICTIONS_SHEET = "predictions"
TRAINING_SHEET = "training_log"

PREDICTION_COLUMNS = [
    "pred_id",
    "predicted_at",
    "file_name",
    "file_hash",
    "pred_label",
    "confidence",
    "status",
    "top2_label",
    "top2_conf",
    "model_run_id",
    "source",
    "file_link",
    "reviewed_label",
]

TRAINING_COLUMNS = [
    "run_id",
    "trained_at",
    "base_model",
    "img_size",
    "epochs_head",
    "epochs_finetune",
    "head_lr",
    "finetune_lr",
    "n_train",
    "n_val",
    "n_test",
    "test_accuracy",
    "macro_f1",
    "f1_cardboard",
    "f1_glass",
    "f1_metal",
    "f1_paper",
    "f1_plastic",
    "f1_trash",
    "threshold",
    "auto_label_coverage",
    "auto_label_accuracy",
    "tensorflow_version",
    "notes",
]

SHEETS = {PREDICTIONS_SHEET: PREDICTION_COLUMNS, TRAINING_SHEET: TRAINING_COLUMNS}


class StoreUnavailableError(Exception):
    pass


class StoreLockedError(StoreUnavailableError):
    pass


class ResultStore:

    name = "store"

    def _append(self, sheet: str, columns: list[str], rows: list[dict]) -> None:
        raise NotImplementedError

    def _column_values(self, sheet: str, column: str) -> set:
        raise NotImplementedError

    def append_predictions(self, rows: list[dict]) -> None:
        self._append(PREDICTIONS_SHEET, PREDICTION_COLUMNS, rows)

    def known_hashes(self) -> set[str]:
        return self._column_values(PREDICTIONS_SHEET, "file_hash")

    def append_training_run(self, row: dict) -> None:
        self._append(TRAINING_SHEET, TRAINING_COLUMNS, [row])

    def known_run_ids(self) -> set[str]:
        return self._column_values(TRAINING_SHEET, "run_id")


HEADER_FONT = Font(bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="4C72B0")


class ExcelResultStore(ResultStore):
    def __init__(self, path: Path = DEFAULT_PATH):
        self.path = Path(path)
        self.name = str(self.path.relative_to(ROOT)) if self.path.is_relative_to(ROOT) else self.path.name
        if not self.path.exists():
            self._create()

    def _create(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        wb = Workbook()
        wb.remove(wb.active)
        for name, columns in SHEETS.items():
            ws = wb.create_sheet(name)
            ws.append(columns)
            for cell in ws[1]:
                cell.font = HEADER_FONT
                cell.fill = HEADER_FILL
            ws.freeze_panes = "A2"
            for i, col in enumerate(columns, start=1):
                ws.column_dimensions[ws.cell(1, i).column_letter].width = max(12, len(col) + 2)
        self._save(wb)

    def _locked(self, e: PermissionError) -> StoreLockedError:
        return StoreLockedError(f"{self.path.name} sedang dibuka di Excel. Tutup dulu file-nya.")

    def _load(self, read_only: bool = False) -> Workbook:
        try:
            return load_workbook(self.path, read_only=read_only)
        except PermissionError as e:
            raise self._locked(e) from e

    def _save(self, wb: Workbook) -> None:
        try:
            wb.save(self.path)
        except PermissionError as e:
            raise self._locked(e) from e

    def _append(self, sheet: str, columns: list[str], rows: list[dict]) -> None:
        if not rows:
            return
        wb = self._load()
        ws = wb[sheet]
        for row in rows:
            ws.append([row.get(col) for col in columns])
        self._save(wb)

    def _column_values(self, sheet: str, column: str) -> set:
        wb = self._load(read_only=True)
        rows = wb[sheet].iter_rows(values_only=True)
        header = next(rows)
        idx = header.index(column)
        values = {r[idx] for r in rows if r[idx] is not None}
        wb.close()
        return values

    def read_rows(self, sheet: str) -> list[dict]:
        wb = self._load(read_only=True)
        rows = wb[sheet].iter_rows(values_only=True)
        header = next(rows)
        data = [dict(zip(header, r)) for r in rows if any(v is not None for v in r)]
        wb.close()
        return data


class GoogleSheetsResultStore(ResultStore):
    def __init__(self, spreadsheet_id: str, credentials_path: Path = DEFAULT_CREDENTIALS):
        import gspread

        self._gspread = gspread
        if not Path(credentials_path).exists():
            raise SystemExit(f"File kredensial tidak ditemukan: {credentials_path}")
        try:
            client = gspread.service_account(filename=str(credentials_path))
            self.spreadsheet = client.open_by_key(spreadsheet_id)
        except (gspread.exceptions.SpreadsheetNotFound, PermissionError):
            email = json.loads(Path(credentials_path).read_text()).get("client_email")
            raise SystemExit(
                f"Spreadsheet {spreadsheet_id} tidak ditemukan / belum di-share.\n"
                f"Share spreadsheet-nya ke {email} sebagai Editor."
            )
        except Exception as e:
            raise StoreUnavailableError(f"Gagal terhubung ke Google Sheets: {e}") from e
        self.name = f"Google Sheets '{self.spreadsheet.title}'"
        self._worksheets = {}
        self._ensure_sheets()

    def _ensure_sheets(self) -> None:
        existing = {ws.title: ws for ws in self.spreadsheet.worksheets()}
        spare = [ws for title, ws in existing.items() if title not in SHEETS and not any(ws.get_values("A1:B2"))]
        for name, columns in SHEETS.items():
            ws = existing.get(name)
            if ws is None:
                if spare:
                    ws = spare.pop(0)
                    ws.update_title(name)
                    ws.resize(rows=1000, cols=len(columns))
                else:
                    ws = self.spreadsheet.add_worksheet(title=name, rows=1000, cols=len(columns))
            if ws.row_values(1) != columns:
                ws.update(values=[columns], range_name="A1")
                ws.freeze(rows=1)
            self._worksheets[name] = ws

    def _call(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            raise StoreUnavailableError(f"Google Sheets tidak bisa diakses: {e}") from e

    def _append(self, sheet: str, columns: list[str], rows: list[dict]) -> None:
        if not rows:
            return
        values = [["" if row.get(col) is None else row.get(col) for col in columns] for row in rows]
        self._call(
            self._worksheets[sheet].append_rows,
            values,
            value_input_option="RAW",
            insert_data_option="INSERT_ROWS",
            table_range="A1",
        )

    def _column_values(self, sheet: str, column: str) -> set:
        idx = SHEETS[sheet].index(column) + 1
        values = self._call(self._worksheets[sheet].col_values, idx)
        return {v for v in values[1:] if v != ""}


def get_store() -> ResultStore:
    backend = os.getenv("RESULT_STORE", "excel").strip().lower()
    if backend == "gsheets":
        spreadsheet_id = os.getenv("SPREADSHEET_ID", "").strip()
        if not spreadsheet_id:
            raise SystemExit("RESULT_STORE=gsheets tapi SPREADSHEET_ID di .env masih kosong.")
        credentials = Path(os.getenv("GOOGLE_CREDENTIALS", str(DEFAULT_CREDENTIALS)))
        if not credentials.is_absolute():
            credentials = ROOT / credentials
        return GoogleSheetsResultStore(spreadsheet_id, credentials)
    return ExcelResultStore()
