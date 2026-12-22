type Sheet = GoogleAppsScript.Spreadsheet.Sheet;

const PCT = "0.0%";

function buildDashboard(ss: GoogleAppsScript.Spreadsheet.Spreadsheet): Sheet {
  const p = mapColumns<PredictionField>(ss, PREDICTIONS_SHEET, PREDICTION_FIELDS);
  const t = mapColumns<TrainingField>(ss, TRAINING_SHEET, TRAINING_FIELDS);

  const old = ss.getSheetByName(DASHBOARD_SHEET);
  if (old) ss.deleteSheet(old);
  const sheet = ss.insertSheet(DASHBOARD_SHEET, 0);
  sheet.setHiddenGridlines(true);
  sheet.setColumnWidths(1, 6, 130);

  sheet.getRange("A1").setValue("Garbage Classification — Auto-label Dashboard").setFontSize(16).setFontWeight("bold");
  sheet
    .getRange("A2")
    .setFormula(
      `=IFERROR("Prediksi terakhir: "&INDEX(SORT(FILTER(${p.predicted_at},${p.predicted_at}<>""),1,FALSE),1),"Belum ada data")`,
    )
    .setFontColor("#666666");

  writeKpis(sheet, p);
  writeActiveModel(sheet, t);
  const labelTable = writeLabelTable(sheet, p, 11);
  const confTable = writeConfidenceBins(sheet, p, 21);
  writeConfusedPairs(sheet, p, 35);
  writeRecentPredictions(sheet, p, 49);
  const trend = writeDailyTrend(sheet, p, 63);

  addColumnChart(sheet, labelTable.counts, "Jumlah foto per label", 4, false);
  addColumnChart(sheet, labelTable.status, "Status per label (auto vs review)", 20, true);
  addColumnChart(sheet, confTable, "Distribusi confidence", 36, false);
  addLineChart(sheet, trend, "Jumlah foto per hari", 52);

  sheet.setFrozenRows(2);
  return sheet;
}

function sectionTitle(sheet: Sheet, row: number, title: string): void {
  sheet.getRange(row, 1).setValue(title).setFontWeight("bold").setFontSize(12);
}

function header(sheet: Sheet, row: number, labels: string[]): void {
  sheet.getRange(row, 1, 1, labels.length).setValues([labels]).setFontWeight("bold");
}

function writeKpis(sheet: Sheet, p: ColumnRanges<PredictionField>): void {
  header(sheet, 4, ["Total foto", "Auto-labeled", "Needs review", "Avg confidence", "Sudah direview", "Akurasi review"]);
  sheet
    .getRange(5, 1, 1, 6)
    .setFormulas([
      [
        `=COUNTA(${p.pred_id})`,
        `=IFERROR(COUNTIF(${p.status},"${STATUS_AUTO}")/A5,0)`,
        `=COUNTIF(${p.status},"${STATUS_REVIEW}")`,
        `=IFERROR(AVERAGE(${p.confidence}),0)`,
        `=COUNTIF(${p.reviewed_label},"?*")`,
        `=IFERROR(SUMPRODUCT((${p.reviewed_label}<>"")*(${p.reviewed_label}=${p.pred_label}))/E5,"-")`,
      ],
    ])
    .setFontSize(14);
  sheet.getRange("B5").setNumberFormat(PCT);
  sheet.getRange("D5").setNumberFormat(PCT);
  sheet.getRange("F5").setNumberFormat(PCT);
}

function writeActiveModel(sheet: Sheet, t: ColumnRanges<TrainingField>): void {
  sectionTitle(sheet, 7, "Model aktif (run terbaru di training_log)");
  const fields: TrainingField[] = ["run_id", "trained_at", "test_accuracy", "macro_f1", "threshold", "auto_label_coverage"];
  header(sheet, 8, fields);
  const table = `SORT(FILTER('${TRAINING_SHEET}'!A2:${t._lastLetter},${t.run_id}<>""),1,FALSE)`;
  const formulas = fields.map((f) => {
    const colIndex = letterToIndex(t._letters[f]);
    return `=IFERROR(INDEX(${table},1,${colIndex}),"-")`;
  });
  sheet.getRange(9, 1, 1, fields.length).setFormulas([formulas]);
  sheet.getRange("C9:D9").setNumberFormat(PCT);
  sheet.getRange("F9").setNumberFormat(PCT);
}

function letterToIndex(letter: string): number {
  return letter.split("").reduce((acc, ch) => acc * 26 + (ch.charCodeAt(0) - 64), 0);
}

function writeLabelTable(sheet: Sheet, p: ColumnRanges<PredictionField>, row: number) {
  sectionTitle(sheet, row, "Distribusi label");
  header(sheet, row + 1, ["label", "jumlah", "% total", "avg confidence", STATUS_AUTO, STATUS_REVIEW]);
  const first = row + 2;
  const rows = LABELS.map((label, i) => {
    const r = first + i;
    return [
      label,
      `=COUNTIF(${p.pred_label},A${r})`,
      `=IFERROR(B${r}/$A$5,0)`,
      `=IFERROR(AVERAGEIF(${p.pred_label},A${r},${p.confidence}),0)`,
      `=COUNTIFS(${p.pred_label},A${r},${p.status},"${STATUS_AUTO}")`,
      `=COUNTIFS(${p.pred_label},A${r},${p.status},"${STATUS_REVIEW}")`,
    ];
  });
  sheet.getRange(first, 1, rows.length, 6).setFormulas(rows.map((r) => ["", ...r.slice(1)]));
  sheet.getRange(first, 1, rows.length, 1).setValues(rows.map((r) => [r[0]]));
  sheet.getRange(first, 3, rows.length, 2).setNumberFormat(PCT);

  const last = first + LABELS.length - 1;
  return {
    counts: sheet.getRange(`A${row + 1}:B${last}`),
    status: [sheet.getRange(`A${row + 1}:A${last}`), sheet.getRange(`E${row + 1}:F${last}`)],
  };
}

function writeConfidenceBins(sheet: Sheet, p: ColumnRanges<PredictionField>, row: number) {
  sectionTitle(sheet, row, "Distribusi confidence");
  header(sheet, row + 1, ["rentang", "jumlah"]);
  const first = row + 2;
  const rows: string[][] = [];
  for (let i = 0; i < 10; i++) {
    const lo = i / 10;
    const hi = (i + 1) / 10;
    const upper = i === 9 ? `"<="&${hi}` : `"<"&${hi}`;
    rows.push([`${i * 10}–${(i + 1) * 10}%`, `=COUNTIFS(${p.confidence},">="&${lo},${p.confidence},${upper})`]);
  }
  sheet.getRange(first, 1, rows.length, 1).setValues(rows.map((r) => [r[0]]));
  sheet.getRange(first, 2, rows.length, 1).setFormulas(rows.map((r) => [r[1]]));
  return sheet.getRange(row + 1, 1, rows.length + 1, 2);
}

function writeConfusedPairs(sheet: Sheet, p: ColumnRanges<PredictionField>, row: number): void {
  sectionTitle(sheet, row, "Model ragu: prediksi vs tebakan ke-2 (status needs_review)");
  header(sheet, row + 1, ["pred_label", "top2_label", "jumlah"]);
  sheet
    .getRange(row + 2, 1)
    .setFormula(
      `=IFERROR(QUERY(FILTER({${p.pred_label},${p.top2_label}},${p.status}="${STATUS_REVIEW}"),` +
        `"select Col1, Col2, count(Col1) group by Col1, Col2 order by count(Col1) desc limit 10 label count(Col1) ''",0),"Belum ada")`,
    );
}

function writeRecentPredictions(sheet: Sheet, p: ColumnRanges<PredictionField>, row: number): void {
  sectionTitle(sheet, row, "10 prediksi terakhir");
  header(sheet, row + 1, ["predicted_at", "file_name", "pred_label", "confidence", "status", "top2_label"]);
  const L = p._letters;
  const query =
    `select ${L.predicted_at}, ${L.file_name}, ${L.pred_label}, ${L.confidence}, ${L.status}, ${L.top2_label} ` +
    `where ${L.pred_id} is not null order by ${L.predicted_at} desc limit 10`;
  sheet
    .getRange(row + 2, 1)
    .setFormula(`=IFERROR(QUERY('${PREDICTIONS_SHEET}'!A2:${p._lastLetter},"${query}",0),"Belum ada")`);
  sheet.getRange(row + 2, 4, 10, 1).setNumberFormat(PCT);
  sheet.setColumnWidth(1, 150);
}

function writeDailyTrend(sheet: Sheet, p: ColumnRanges<PredictionField>, row: number) {
  sectionTitle(sheet, row, "Jumlah foto per hari");
  header(sheet, row + 1, ["tanggal", "jumlah"]);
  sheet
    .getRange(row + 2, 1)
    .setFormula(
      `=IFERROR(QUERY({ARRAYFORMULA(LEFT(FILTER(${p.predicted_at},${p.predicted_at}<>""),10))},` +
        `"select Col1, count(Col1) group by Col1 order by Col1 label count(Col1) ''",0),"")`,
    );
  return sheet.getRange(row + 1, 1, 367, 2);
}

function addColumnChart(
  sheet: Sheet,
  ranges: GoogleAppsScript.Spreadsheet.Range | GoogleAppsScript.Spreadsheet.Range[],
  title: string,
  anchorRow: number,
  stacked: boolean,
): void {
  let builder = sheet.newChart().asColumnChart().setTitle(title);
  builder = stacked ? builder.setStacked() : builder.setLegendPosition(Charts.Position.NONE);
  for (const r of ([] as GoogleAppsScript.Spreadsheet.Range[]).concat(ranges)) builder.addRange(r);
  const chart = builder
    .setNumHeaders(1)
    .setOption("width", CHART_WIDTH)
    .setOption("height", CHART_HEIGHT)
    .setPosition(anchorRow, CHART_COLUMN, 0, 0)
    .build();
  sheet.insertChart(chart);
}

function addLineChart(sheet: Sheet, range: GoogleAppsScript.Spreadsheet.Range, title: string, anchorRow: number): void {
  const chart = sheet
    .newChart()
    .asLineChart()
    .setTitle(title)
    .setLegendPosition(Charts.Position.NONE)
    .addRange(range)
    .setNumHeaders(1)
    .setHiddenDimensionStrategy(Charts.ChartHiddenDimensionStrategy.IGNORE_ROWS)
    .setOption("width", CHART_WIDTH)
    .setOption("height", CHART_HEIGHT)
    .setPosition(anchorRow, CHART_COLUMN, 0, 0)
    .build();
  sheet.insertChart(chart);
}
