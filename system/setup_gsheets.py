import json
import os

from results_store import (
    DEFAULT_PATH,
    PREDICTIONS_SHEET,
    ROOT,
    TRAINING_SHEET,
    ExcelResultStore,
    GoogleSheetsResultStore,
    get_store,
)


def main() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        raise SystemExit("File .env belum ada. Salin .env.example menjadi .env lalu isi SPREADSHEET_ID.")
    if os.getenv("RESULT_STORE", "").strip().lower() != "gsheets":
        raise SystemExit("Set RESULT_STORE=gsheets di .env dulu.")

    credentials = ROOT / os.getenv("GOOGLE_CREDENTIALS", "credentials/service_account.json")
    if credentials.exists():
        email = json.loads(credentials.read_text()).get("client_email")
        print(f"Service account : {email}")
        print("  (spreadsheet harus di-share ke email ini sebagai Editor)\n")

    store = get_store()
    assert isinstance(store, GoogleSheetsResultStore)
    print(f"Terhubung ke    : {store.name}")
    print(f"Sheet siap      : {', '.join(ws.title for ws in store.spreadsheet.worksheets())}")
    print(f"URL             : {store.spreadsheet.url}\n")

    if not DEFAULT_PATH.exists():
        print("Tidak ada data Excel lokal untuk dipindahkan.")
        return

    excel = ExcelResultStore()
    known_hashes = store.known_hashes()
    new_preds = [r for r in excel.read_rows(PREDICTIONS_SHEET) if r.get("file_hash") not in known_hashes]
    store.append_predictions(new_preds)

    known_runs = store.known_run_ids()
    new_runs = [r for r in excel.read_rows(TRAINING_SHEET) if str(r.get("run_id")) not in known_runs]
    for row in new_runs:
        store.append_training_run(row)

    print(f"Migrasi dari {excel.name}:")
    print(f"  predictions  : {len(new_preds)} baris dipindahkan")
    print(f"  training_log : {len(new_runs)} baris dipindahkan")
    print("\nSelesai. Watcher / predict.py sekarang otomatis menulis ke Google Sheets.")


if __name__ == "__main__":
    main()
