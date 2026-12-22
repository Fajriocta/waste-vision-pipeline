function onOpen(): void {
  SpreadsheetApp.getUi()
    .createMenu("Dashboard")
    .addItem("Rebuild dashboard", "rebuildDashboard")
    .addItem("Pasang dropdown reviewed_label", "setupReviewDropdown")
    .addToUi();
}

function rebuildDashboard(): void {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const sheet = buildDashboard(ss);
  ss.setActiveSheet(sheet);
  ss.toast("Dashboard selesai dibangun. Angka ter-update otomatis saat ada prediksi baru.", "Dashboard", 5);
}

function setupReviewDropdown(): void {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const p = mapColumns<PredictionField>(ss, PREDICTIONS_SHEET, PREDICTION_FIELDS);
  const sheet = ss.getSheetByName(PREDICTIONS_SHEET)!;
  const col = p._letters.reviewed_label;
  const rule = SpreadsheetApp.newDataValidation().requireValueInList(LABELS, true).setAllowInvalid(false).build();
  sheet.getRange(`${col}2:${col}${sheet.getMaxRows()}`).setDataValidation(rule);
  ss.toast(`Dropdown dipasang di kolom ${col} (reviewed_label).`, "Dashboard", 5);
}
