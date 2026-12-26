// The Plan page's "as image" exports: a pass's info and commands drawn on a
// canvas in the browser, whose monospace font and emoji fallback the server
// (with no fonts) lacks. Laid out as the Excel download: title (amber), info
// rows, two to a line (keys shaded), then the table (header shaded); `counts`
// (the agenda's rows, actions, exec and uplink TCMDs) at the top right.
//
// `planPng(rows, unused, info, title, filename, bad, flagged, counts)`:
// downloads as `filename`, or copies to the clipboard if it's empty.
// `unused[r][c]` hatches `rows[r][c]`, as the sheet greys a field the row's
// Mode doesn't use; as the sheet's validation shows them, `bad[r][c]` reds and
// outlines a field that won't build an agenda, and `flagged[r]` tints a row
// with a Check warning. Returns "" or the error.
window.planPng = async (rows, unused, info, title, filename, bad, flagged, counts) => {
  const FACE = "ui-monospace, Consolas, 'DejaVu Sans Mono', monospace";
  const PAD = 6;
  const MARGIN = 12;
  const LINE = 20;
  // Sharp on high-DPI screens and when zoomed in chat; less so for 100+ rows, as
  // encoding and copying take time per pixel.
  const SCALE = rows.length > 100 ? 1.5 : 2;
  // Let the page show its "working" notification before drawing blocks it.
  await new Promise((resolve) => setTimeout(resolve, 50));
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const font = (bold) => `${bold ? "bold " : ""}15px ${FACE}`;
  const lines = (v) => String(v || " ").split("\n");
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  // Info rows two to a line (label, value, label, value): wider, less tall.
  const pairs = [];
  for (let i = 0; i < info.length; i += 2) {
    pairs.push([...info[i], ...(info[i + 1] || ["", ""])]);
  }
  // Grey diagonal stripes, for an unused field.
  const tile = document.createElement("canvas");
  tile.width = tile.height = 8;
  const t = tile.getContext("2d");
  t.fillStyle = "#f2f2f2";
  t.fillRect(0, 0, 8, 8);
  t.strokeStyle = "#cfcfcf";
  t.beginPath();
  t.moveTo(0, 8);
  t.lineTo(8, 0);
  t.stroke();
  const hatch = ctx.createPattern(tile, "repeat");
  // Each block's cells, which are bold, and each cell's fill (top down).
  // As the sheet's (`plan_sheet.py`): red fields, and rows with a warning.
  const GREY = "#e8e8e8";
  const BAD = "#ffcdd2";
  const ISSUE = "#f9e0e0";
  const rowFill = (r, c) =>
    r === 0 ? GREY : bad[r][c] ? BAD : unused[r][c] ? hatch : flagged[r] ? ISSUE : "white";
  const blocks = [
    [[[title]], () => true, () => "#ffc107"],
    [pairs, (r, c) => c % 2 === 0, (r, c) => (c % 2 === 0 ? GREY : "white")],
    [rows, (r) => r === 0, rowFill, (r, c) => r > 0 && bad[r][c]],
  ].filter(([cells]) => cells.some((row) => row.some((v) => v)));
  const width = (v, bold) => {
    ctx.font = font(bold);
    return Math.ceil(Math.max(...lines(v).map((l) => ctx.measureText(l).width)));
  };
  const layouts = blocks.map(([cells, bold, fill, outline = () => false]) => ({
    cells,
    bold,
    fill,
    outline,
    widths: cells[0].map(
      (_, c) => Math.max(...cells.map((row, r) => width(row[c], bold(r, c)))) + 2 * PAD,
    ),
    heights: cells.map((row) => Math.max(...row.map((v) => lines(v).length)) * LINE + 2 * PAD),
  }));
  const top = counts ? LINE + MARGIN : 0; // The counts' line.
  const w =
    Math.max(width(counts, false), ...layouts.map((l) => sum(l.widths))) + 2 * MARGIN;
  const h = top + sum(layouts.map((l) => sum(l.heights) + MARGIN)) + MARGIN;
  canvas.width = w * SCALE;
  canvas.height = h * SCALE;
  ctx.scale(SCALE, SCALE);
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, w, h);
  ctx.textBaseline = "top";
  if (counts) {
    ctx.fillStyle = "#555";
    ctx.font = font(false);
    ctx.textAlign = "right";
    ctx.fillText(counts, w - MARGIN, MARGIN);
    ctx.textAlign = "left";
  }
  ctx.strokeStyle = "#999";
  let y = MARGIN + top;
  for (const { cells, bold, fill, outline, widths, heights } of layouts) {
    cells.forEach((row, r) => {
      let x = MARGIN;
      row.forEach((v, c) => {
        ctx.fillStyle = fill(r, c);
        ctx.fillRect(x, y, widths[c], heights[r]);
        ctx.strokeRect(x + 0.5, y + 0.5, widths[c], heights[r]);
        if (outline(r, c)) {
          ctx.strokeStyle = "#e53935";
          ctx.lineWidth = 2;
          ctx.strokeRect(x + 1.5, y + 1.5, widths[c] - 2, heights[r] - 2);
          ctx.strokeStyle = "#999";
          ctx.lineWidth = 1;
        }
        ctx.fillStyle = "black";
        ctx.font = font(bold(r, c));
        lines(v).forEach((l, i) => ctx.fillText(l, x + PAD, y + PAD + 2 + i * LINE));
        x += widths[c];
      });
      y += heights[r];
    });
    y += MARGIN;
  }
  try {
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (filename) {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      a.click();
      URL.revokeObjectURL(a.href);
    } else {
      await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
    }
    return "";
  } catch (e) {
    return String(e);
  }
};
