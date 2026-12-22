function columnLetter(index: number): string {
  let letter = "";
  let n = index;
  while (n > 0) {
    const rem = (n - 1) % 26;
    letter = String.fromCharCode(65 + rem) + letter;
    n = Math.floor((n - 1) / 26);
  }
  return letter;
}

type ColumnRanges<F extends string> = Record<F, string> & { _letters: Record<F, string>; _lastLetter: string };

function mapColumns<F extends string>(
  ss: GoogleAppsScript.Spreadsheet.Spreadsheet,
  sheetName: string,
  fields: readonly F[],
): ColumnRanges<F> {
  const sheet = ss.getSheetByName(sheetName);
  if (!sheet) {
    throw new Error(`Sheet '${sheetName}' tidak ditemukan. Jalankan system/setup_gsheets.py dulu.`);
  }
  const header = sheet.getRange(1, 1, 1, sheet.getLastColumn()).getValues()[0].map(String);
  const missing = fields.filter((f) => !header.includes(f));
  if (missing.length) {
    throw new Error(`Kolom tidak ditemukan di '${sheetName}': ${missing.join(", ")}`);
  }

  const ranges = {} as Record<F, string>;
  const letters = {} as Record<F, string>;
  for (const f of fields) {
    const letter = columnLetter(header.indexOf(f) + 1);
    letters[f] = letter;
    ranges[f] = `'${sheetName}'!${letter}2:${letter}`;
  }
  return Object.assign(ranges, { _letters: letters, _lastLetter: columnLetter(header.length) });
}
