// The Plan page's "as image" exports: a pass's info and commands drawn on a
// canvas in the browser, whose monospace font and emoji fallback the server
// (with no fonts) lacks. Laid out as the Excel download: title (amber), info
// rows, two to a line (keys shaded), then the table (header shaded).
//
// `planPng(rows, info, title, filename)`: downloads as `filename`, or copies
// to the clipboard if it's empty. Returns "" or the error.
window.planPng = async (rows, info, title, filename) => {
  const FACE = "ui-monospace, Consolas, 'DejaVu Sans Mono', monospace";
  const PAD = 6;
  const MARGIN = 12;
  const LINE = 20;
  const SCALE = 2; // Sharp on high-DPI screens and when zoomed in chat.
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
  const blocks = [
    [[[title]], () => true, "#ffc107"],
    [pairs, (r, c) => c % 2 === 0, "#e8e8e8"],
    [rows, (r) => r === 0, "#e8e8e8"],
  ].filter(([cells]) => cells.some((row) => row.some((v) => v)));
  const width = (v, bold) => {
    ctx.font = font(bold);
    return Math.ceil(Math.max(...lines(v).map((l) => ctx.measureText(l).width)));
  };
  const layouts = blocks.map(([cells, shaded, fill]) => ({
    cells,
    shaded,
    fill,
    widths: cells[0].map(
      (_, c) => Math.max(...cells.map((row, r) => width(row[c], shaded(r, c)))) + 2 * PAD,
    ),
    heights: cells.map((row) => Math.max(...row.map((v) => lines(v).length)) * LINE + 2 * PAD),
  }));
  const w = Math.max(...layouts.map((l) => sum(l.widths))) + 2 * MARGIN;
  const h = sum(layouts.map((l) => sum(l.heights) + MARGIN)) + MARGIN;
  canvas.width = w * SCALE;
  canvas.height = h * SCALE;
  ctx.scale(SCALE, SCALE);
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, w, h);
  ctx.textBaseline = "top";
  ctx.strokeStyle = "#999";
  let y = MARGIN;
  for (const { cells, shaded, fill, widths, heights } of layouts) {
    cells.forEach((row, r) => {
      let x = MARGIN;
      row.forEach((v, c) => {
        ctx.fillStyle = shaded(r, c) ? fill : "white";
        ctx.fillRect(x, y, widths[c], heights[r]);
        ctx.strokeRect(x + 0.5, y + 0.5, widths[c], heights[r]);
        ctx.fillStyle = "black";
        ctx.font = font(shaded(r, c));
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
