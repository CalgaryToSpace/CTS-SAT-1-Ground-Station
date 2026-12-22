"""`PlanSheet`: the Plan page's spreadsheet-style table -- see `plan_sheet.js`.

Its library (Jspreadsheet CE, MIT) and stylesheets load from jsDelivr.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = ["PlanSheet"]

from typing import Any

from nicegui import ui

_STYLESHEETS = (
    "https://cdn.jsdelivr.net/npm/jspreadsheet-ce@5.0.4/dist/jspreadsheet.css",
    "https://cdn.jsdelivr.net/npm/jspreadsheet-ce@5.0.4/dist/jspreadsheet.themes.css",
    # The version jsDelivr's jspreadsheet-ce@5.0.4 bundle imports.
    "https://cdn.jsdelivr.net/npm/jsuites@5.12.0/dist/jsuites.css",
)

# Monospaced, like the Excel download; colours follow NiceGUI's dark mode.
_CSS = """
.plan-sheet .jss_worksheet { font-family: ui-monospace, Consolas, monospace; }
/* jspreadsheet.css styles every `.fullscreen` (its fullscreen mode) white at
   z-index 21 -- and Quasar's dialogs are `.fullscreen` too. Undo it on them. */
.q-dialog.fullscreen { background-color: transparent; z-index: 6000; }
.plan-sheet .jss_content { box-shadow: none !important; }
.body--dark .plan-sheet .jss_worksheet td.readonly { color: #999; }
.plan-sheet .jss_worksheet td.plan-check { color: #c62828; font-weight: 600;
    white-space: pre-wrap; overflow-wrap: anywhere; }  /* Long warnings wrap. */
.body--dark .plan-sheet .jss_worksheet td.plan-check { color: #ef9a9a; }
/* A row with a Check warning, all along (but its selected cells). */
.plan-sheet .jss_worksheet tr.plan-issue > td:not(.highlight) {
    background-color: rgba(198, 40, 40, 0.12);
}
.body--dark .plan-sheet .jss_worksheet tr.plan-issue > td:not(.highlight) {
    background-color: rgba(239, 154, 154, 0.16);
}
/* A row of a locked agenda (read-only throughout): readable, not greyed like
   other read-only cells (but the ones its Mode doesn't use). */
.plan-sheet .jss_worksheet > tbody > tr.plan-locked > td.readonly:not(.plan-unused),
.body--dark .plan-sheet .jss_worksheet > tbody
    > tr.plan-locked > td.readonly:not(.plan-unused) {
    color: inherit;
}
/* A row of a locked agenda (read-only throughout): marked on its row number
   only, so the row stays easy to read. */
.plan-sheet .jss_worksheet tr.plan-locked > td:first-child {
    background-color: #cfd8dc;
}
.body--dark .plan-sheet .jss_worksheet tr.plan-locked > td:first-child {
    background-color: #455a64;
    color: #eceff1;
}
/* A cell its row's Mode doesn't use (after plan-issue, to win on its rows). */
.plan-sheet .jss_worksheet tr > td.plan-unused:not(.highlight) {
    background-color: rgba(0, 0, 0, 0.07);
}
.body--dark .plan-sheet .jss_worksheet tr > td.plan-unused:not(.highlight) {
    background-color: rgba(255, 255, 255, 0.07);
}
/* A cell that won't build an agenda (after plan-issue, to win on its rows):
   opaque and outlined, so it doesn't read as a greyed cell on a red row. */
.plan-sheet .jss_worksheet tr > td.plan-bad:not(.highlight) {
    background-color: #ffcdd2;
    box-shadow: inset 0 0 0 2px #e53935;
}
.body--dark .plan-sheet .jss_worksheet tr > td.plan-bad:not(.highlight) {
    background-color: #7f1d1d;
    box-shadow: inset 0 0 0 2px #ef5350;
}
/* Selection in blue: Jspreadsheet's grey looks like the unused cells'. */
.plan-sheet {
    --selection: rgba(25, 118, 210, 0.14);
    --cursor: rgba(25, 118, 210, 0.22);
    --border_color_highlighted: #1976d2;
}
.body--dark .plan-sheet {
    --border_color: #555;
    --header_background: #2a2a2a;
    --header_color: #ddd;
    --header_background_highlighted: #3c3c3c;
    --header_color_highlighted: #fff;
    --content_background: #1d1d1d;
    --content_color: #ddd;
    --selection: rgba(144, 202, 249, 0.18);
    --cursor: rgba(144, 202, 249, 0.28);
    --border_color_highlighted: #90caf9;
}
"""


class PlanSheet(ui.element, component="plan_sheet.js"):
    """A spreadsheet of rows (lists of cell values, a hidden id first).

    `columns` are Jspreadsheet column options (each with a `name`), the first
    `{"type": "hidden", "name": "id"}`; a `locked` column's truthy value makes
    its row read-only, as the `locked` prop does every row, and a `bad` column's
    comma-separated column names show red on its row. Edits arrive as a
    `cells_changed` event: a list of `{id, row, field, value}`, `id` null for
    a new row.
    """

    def __init__(self, columns: list[dict[str, Any]]) -> None:
        super().__init__()
        for href in _STYLESHEETS:
            ui.add_head_html(f'<link rel="stylesheet" href="{href}">')
        ui.add_css(_CSS)
        self.classes("plan-sheet w-full")
        self.props["columns"] = columns
        self.props["rows"] = []
        self.props["locked"] = False
        self.rows: list[list[Any]] = []

    def set_rows(self, rows: list[list[Any]]) -> None:
        self.rows = rows
        self.props["rows"] = rows
        self.update()

    async def selected_ids(self) -> list[int]:
        """Ids of the rows with a selected cell."""
        return await self.run_method("selectedIds")
