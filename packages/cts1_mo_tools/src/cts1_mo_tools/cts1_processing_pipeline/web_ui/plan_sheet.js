// Client side of `plan_sheet.PlanSheet`: a Jspreadsheet CE (MIT) sheet, for
// Excel-style range selection, copy/paste (TSV, to/from Excel and Google
// Sheets) and the drag-to-fill handle -- all AG Grid Enterprise-only.
//
// The server owns the rows: every edit (typed, pasted or filled) goes up as
// one `cells_changed` event, and the server's reload comes back down as the
// `rows` prop. Column 0 is each row's hidden command id; a row without one
// (the spare last row, or one a paste added) is a new command.

import jspreadsheet from "https://cdn.jsdelivr.net/npm/jspreadsheet-ce@5.0.4/+esm";

// A stored tsexec ("2026-12-10 08:36:00", seconds optional) <-> epoch ms (UTC).
const TIME = /^\s*(\d{4})-(\d{2})-(\d{2}) (\d{1,2}):(\d{2})(?::(\d{2}))?\s*$/;
const parseTime = (text) => {
  const m = TIME.exec(String(text ?? ""));
  return m && Date.UTC(m[1], m[2] - 1, m[3], m[4], m[5], m[6] ?? 0);
};
const formatTime = (ms) => new Date(ms).toISOString().slice(0, 19).replace("T", " ");

// Copies `rows`, never empty: Jspreadsheet's `minSpareRows` crashes on no data.
const sheetData = (rows, width) =>
  rows.length ? rows.map((r) => [...r]) : [Array(width).fill("")];

export default {
  template: "<div></div>",
  // `locked`: the whole sheet is read-only, its spare row too (the pass shown
  // has a locked agenda). A row is also read-only if its `locked` column is set.
  props: { columns: Array, rows: Array, locked: Boolean },

  mounted() {
    this.createSheet();
    // Grabbing the fill handle: remember what's being filled from, until the
    // fill (run in Jspreadsheet's own mouseup, or dblclick) is done. The spare
    // row is read-only meanwhile, so a fill to the bottom adds no command.
    this.startFill = (e) => {
      if (!e.target.classList.contains("jss_corner")) return;
      this.fillFrom = [...this.ws.selectedContainer];
      this.lockRow(this.ws.options.data.length - 1);
    };
    this.endFill = () =>
      setTimeout(() => {
        if (!this.fillFrom) return;
        this.fillFrom = null;
        this.lockRow(this.ws.options.data.length - 1);
      });
    for (const type of ["mousedown", "dblclick"]) this.$el.addEventListener(type, this.startFill, true);
    for (const type of ["mouseup", "dblclick"]) document.addEventListener(type, this.endFill);
    // Ctrl+Z is the page's Undo (it saves); Jspreadsheet's own undo/redo
    // (Ctrl+Z, Ctrl+Y, Ctrl+Shift+Z) would only change this screen. Text
    // fields (the cell editor, dialogs') keep their own.
    this.onKey = (e) => {
      if (this.pickOption(e)) {
        e.preventDefault();
        e.stopImmediatePropagation(); // Else Jspreadsheet opens the editor.
        return;
      }
      // F2 opens Jspreadsheet's editor; keep the browser's own F2 out of it.
      if (e.key === "F2" && this.ws.selectedCell && !document.querySelector(".q-dialog")) {
        const field = e.target.closest?.("input, textarea, select, [contenteditable]");
        if (!field || this.$el.contains(field)) e.preventDefault();
        return;
      }
      const key = e.key.toLowerCase();
      if (!(e.ctrlKey || e.metaKey) || !["z", "y"].includes(key)) return;
      if (e.target.closest?.("input, textarea, select, [contenteditable]")) return;
      if (document.querySelector(".q-dialog")) return;
      e.preventDefault();
      e.stopImmediatePropagation(); // Before Jspreadsheet's (on document).
      if (key === "z" && !e.shiftKey) this.$emit("undo");
    };
    window.addEventListener("keydown", this.onKey, true);
    this.widths = [];
    this.lockRows();
    this.autosize();
    // The sheet scrolls, not the page: refit whenever what's around it changes.
    this.fit = () => this.fitHeight();
    this.resizeObserver = new ResizeObserver(this.fit);
    this.resizeObserver.observe(this.$el.parentElement);
    window.addEventListener("resize", this.fit);
    this.fitHeight();
  },

  unmounted() {
    this.resizeObserver.disconnect();
    window.removeEventListener("resize", this.fit);
    for (const type of ["mouseup", "dblclick"]) document.removeEventListener(type, this.endFill);
    window.removeEventListener("keydown", this.onKey, true);
    jspreadsheet.destroy(this.$el);
  },

  watch: {
    locked() {
      this.lockRows();
    },
    // A new column order (`_sheet_columns`): rebuild with it.
    columns(columns, old) {
      const names = (cols) => cols.map((c) => c.name).join();
      if (names(columns) === names(old)) return;
      jspreadsheet.destroy(this.$el);
      jspreadsheet.current = null; // Else its keys still go to the old one.
      this.selectedRows = this.selectedCols = this.pendingRows = null;
      this.createSheet();
      this.widths = [];
      this.lockRows();
      this.autosize();
      this.fitHeight();
    },
    rows(rows) {
      this.pendingRows = rows;
      // Rebuilding under an open editor would throw away what's being typed.
      if (!this.ws.edition) this.applyPending();
    },
  },

  methods: {
    // (Re)build the Jspreadsheet: from scratch, as it can't reorder columns.
    createSheet() {
      this.ws = jspreadsheet(this.$el, {
        worksheets: [
          {
            data: sheetData(this.rows, this.columns.length),
            columns: this.columns.map((c) => ({
              align: "left",
              ...c,
              // Warnings (`check`) in red.
              ...(c.name === "check" && {
                render: (td, value) => td.classList.toggle("plan-check", !!value),
              }),
            })),
            minSpareRows: 1, // Typing in the last, blank row adds a command.
            allowInsertColumn: false,
            allowDeleteColumn: false,
            allowRenameColumn: false,
            allowManualInsertRow: false,
            allowDeleteRow: false,
            columnDrag: false,
            rowDrag: false,
            columnSorting: false,
            parseFormulas: false, // A cell starting with "=" is just text.
            tableOverflow: true,
            tableHeight: "65vh",
            tableWidth: "100%",
          },
        ],
        // Clicking a button outside the sheet clears its selection, so keep
        // the last one for `selectedIds`.
        onselection: (ws, x1, y1, x2, y2) => {
          this.selectedRows = [Math.min(y1, y2), Math.max(y1, y2)];
          this.selectedCols = [Math.min(x1, x2), Math.max(x1, x2)];
        },
        // Apply any server update held back while this cell was being edited
        // -- after the edit's own change event, once its editor's gone.
        oneditionend: () => setTimeout(() => this.applyPending()),
        // Returning a value replaces the one being set (undefined: keep it).
        onbeforechange: (ws, td, x, y) => this.fillTime(Number(x), Number(y)),
        // Its default menu inserts/deletes rows behind the server's back.
        contextMenu: () => false,
        // Per cell, mid-paste/fill too: a row pasted in as Interval gets its
        // tsexec End, since Mode is to its left.
        onchange: (ws, td, x, y) => {
          if (this.columns[Number(x)].name === "mode") this.lockRow(Number(y));
        },
        onafterchanges: (ws, changes) => {
          const data = ws.options.data;
          const out = changes
            .filter((c) => Number(c.x) !== 0)
            .map((c) => ({
              id: data[Number(c.y)][0] || null,
              row: Number(c.y),
              field: this.columns[Number(c.x)].name,
              value: c.value == null ? "" : String(c.value),
            }));
          if (out.length) this.$emit("cells_changed", out);
        },
      })[0];
    },

    // A letter typed on selected dropdown cells (Mode) picks the option it
    // starts ("i" -> Interval), the next such option on a repeat; all the
    // selected cells in one change. True if it did.
    pickOption(e) {
      const key = e.key.toLowerCase();
      if (e.ctrlKey || e.metaKey || e.altKey || !/^[a-z]$/.test(key)) return false;
      const ws = this.ws;
      if (ws.edition || !ws.selectedCell || document.querySelector(".q-dialog")) return false;
      const field = e.target.closest?.("input, textarea, select, [contenteditable]");
      if (field && !this.$el.contains(field)) return false; // Typing elsewhere.
      const [ax, ay, bx, by] = ws.selectedCell.map(Number);
      const xs = [];
      for (let x = Math.min(ax, bx); x <= Math.max(ax, bx); x++) xs.push(x);
      if (!xs.every((x) => this.columns[x].type === "dropdown")) return false;
      const changes = [];
      for (const x of xs) {
        const options = this.columns[x].source.filter((o) => String(o).toLowerCase().startsWith(key));
        if (!options.length) continue;
        for (let y = Math.min(ay, by); y <= Math.max(ay, by); y++) {
          if (ws.records[y]?.[x]?.element.classList.contains("readonly")) continue;
          const value = options[(options.indexOf(ws.options.data[y][x]) + 1) % options.length];
          changes.push({ x, y, value });
        }
      }
      if (changes.length) ws.setValue(changes);
      return true; // Even with no option for it: don't open an editor on a dropdown.
    },

    // Jspreadsheet's fill repeats a multi-row selection (A, B, A, B). In a
    // column of datetimes, continue their step instead (08:00, 08:05 ->
    // 08:10, 08:15...): the value for (x, y) mid-fill, else undefined.
    fillTime(x, y) {
      if (!this.fillFrom) return undefined;
      const [ax, ay, bx, by] = this.fillFrom;
      const [y1, y2] = [Math.min(ay, by), Math.max(ay, by)];
      if (y2 === y1 || x < Math.min(ax, bx) || x > Math.max(ax, bx)) return undefined;
      const times = [];
      for (let r = y1; r <= y2; r++) times.push(parseTime(this.ws.options.data[r][x]));
      if (times.some((t) => t === null)) return undefined;
      const step = (times[times.length - 1] - times[0]) / (y2 - y1);
      return formatTime(times[0] + Math.round((y - y1) * step / 1000) * 1000);
    },

    // Cap the sheet's height at what the window has left once everything
    // above and below it (in its column, with its padding) is in.
    fitHeight() {
      const content = this.ws.content;
      const box = content.getBoundingClientRect();
      const below = this.$el.parentElement.getBoundingClientRect().bottom - box.bottom;
      const fit = Math.max(200, Math.floor(window.innerHeight - (box.top + window.scrollY) - below));
      if (content.style.maxHeight !== `${fit}px`) content.style.maxHeight = `${fit}px`;
    },

    // Widen each column to fit its widest cell (or header), up to its
    // `width` -- never narrowing it, so it doesn't jump about as rows change.
    autosize() {
      const data = this.ws.options.data;
      const ctx = document.createElement("canvas").getContext("2d");
      ctx.font = getComputedStyle(this.$el.querySelector(".jss_worksheet tbody td") ?? this.$el).font;
      const textWidth = (text) => ctx.measureText(String(text ?? "")).width;
      this.columns.forEach((col, x) => {
        if (col.type === "hidden") return;
        const widest = Math.max(textWidth(col.title), ...data.map((r) => textWidth(r[x])));
        const padding = col.type === "dropdown" ? 40 : 16; // Room for its arrow.
        const fit = Math.round(Math.min(Math.max(widest + padding, col.minWidth ?? 50), col.width));
        if (fit > (this.widths[x] ?? 0)) this.ws.setWidth(x, (this.widths[x] = fit));
      });
    },

    // Make a column with `modes` read-only (greyed) on rows of any other
    // Mode. A blank Mode (the spare row) stays editable, so a paste lands
    // whole -- but during a fill. A locked row (or sheet) is read-only throughout.
    lockRow(y) {
      const data = this.ws.options.data[y];
      const at = (name) => data?.[this.columns.findIndex((c) => c.name === name)];
      const mode = String(at("mode") ?? "").trim().toLowerCase();
      const locked = this.locked || !!at("locked");
      const noFill = !!this.fillFrom && y === this.ws.options.data.length - 1;
      // Also: tint the whole row if it has a Check warning, or is locked.
      this.ws.rows[y]?.element.classList.toggle("plan-issue", !!at("check"));
      this.ws.rows[y]?.element.classList.toggle("plan-locked", locked);
      // Its fields that won't build an agenda (comma-separated `bad`), in red.
      const bad = new Set(String(at("bad") ?? "").split(","));
      this.columns.forEach((col, x) => {
        const td = col.type !== "hidden" && this.ws.records[y]?.[x]?.element;
        if (!td) return;
        const unused = !!col.modes && !!mode && !col.modes.some((m) => m.toLowerCase() === mode);
        this.ws.setReadOnly(td, !!col.readOnly || locked || unused || noFill);
        td.classList.toggle("plan-unused", unused);
        td.classList.toggle("plan-bad", bad.has(col.name));
      });
    },

    lockRows() {
      this.ws.options.data.forEach((_, y) => this.lockRow(y));
    },

    applyPending() {
      const rows = this.pendingRows;
      if (!rows || this.ws.edition) return;
      this.pendingRows = null;
      const ws = this.ws;
      const current = ws.options.data.filter((r) => r[0]);
      ws.parent.ignoreEvents = true; // Not the user's edits: don't echo them.
      try {
        const sameRows =
          rows.length === current.length &&
          rows.every((r, y) => String(r[0]) === String(current[y][0]));
        if (!sameRows) {
          // Its rows may have moved: follow them by id, so a button (Insert
          // above/below) can be clicked again on the same selection.
          const ids = new Set(this.selectedIds().map(String));
          const ys = rows.flatMap((r, y) => (ids.has(String(r[0])) ? [y] : []));
          this.selectedRows = ys.length ? [Math.min(...ys), Math.max(...ys)] : null;
          ws.setData(sheetData(rows, this.columns.length));
          return;
        }
        // Same rows: only touch changed cells, leaving the selection alone.
        rows.forEach((r, y) =>
          r.forEach((value, x) => {
            if (String(current[y][x] ?? "") !== String(value ?? "")) {
              ws.setValueFromCoords(x, y, value, true);
            }
          }),
        );
      } finally {
        ws.parent.ignoreEvents = false;
        this.lockRows();
        this.autosize();
        // Show the (kept) selection again: a rebuild or a click outside the
        // sheet (Jspreadsheet resets on those) hid it.
        if (this.selectedRows && this.selectedCols) {
          const [y1, y2] = this.selectedRows;
          const [x1, x2] = this.selectedCols;
          ws.updateSelectionFromCoords(x1, y1, x2, y2);
        }
      }
    },

    selectedIds() {
      if (!this.selectedRows) return [];
      const [first, last] = this.selectedRows;
      return this.ws.options.data
        .slice(first, last + 1)
        .map((r) => Number(r[0]))
        .filter(Boolean);
    },
  },
};
