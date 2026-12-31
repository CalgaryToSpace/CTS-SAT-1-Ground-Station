"""Shared page-chrome helpers used by every page in this web UI."""

from __future__ import annotations

__all__ = ["add_live_times", "page_shell", "search_by_words"]

import json
from typing import Final

from nicegui import ui


def page_shell() -> ui.column:
    """The column every page's content sits in: full page width."""
    return ui.column().classes("w-full gap-4 p-4")


_HAS_WORDS_JS: Final = r"""((text, query) =>
    query.toLowerCase().split(/\s+/).every((w) => text.toLowerCase().includes(w)))"""


def search_by_words(
    element: ui.select | ui.table | ui.tree, columns: tuple[str, ...] = ()
) -> None:
    """Searching `element` finds what has every word typed, in any order ("set
    config"), not the whole text as one substring. A table row's words may be
    in different columns: any of the named `columns` (default: all)."""
    if isinstance(element, ui.table):
        searched = (
            f".filter((col) => {json.dumps(columns)}.includes(col.name))"
            if columns
            else ""
        )
        element.props[":filter-method"] = f"""(rows, query, cols, cell) =>
            rows.filter((row) => {_HAS_WORDS_JS}(
                cols{searched}.map((col) => cell(col, row)).join("\\n"), query))"""
    elif isinstance(element, ui.tree):
        element.props[":filter-method"] = (
            f"(node, query) => {_HAS_WORDS_JS}(node.label, query)"
        )
    else:  # Runs after NiceGUI's own filter, replacing what it found.
        element.on(
            "filter",
            js_handler=f"""(query, update) => update(() => {{
                const select = getElement({element.id});
                select.filteredOptions = select.initialOptions.filter(
                    (o) => {_HAS_WORDS_JS}(String(o.label), query));
            }})""",
        )


_LIVE_TIMES_JS: Final = """
setInterval(() => {
  // As `duration_str`: its two largest whole units.
  const dur = (s) =>
    s < 60 ? `${s}s`
    : s < 3600 ? `${Math.floor(s / 60)}m ${s % 60}s`
    : s < 86400 ? `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`
    : `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h`;
  // As `duration_str(..., coarse=True)`.
  const coarse = (s) =>
    s < 3600 ? `${Math.floor(s / 60)}m`
    : s < 129600 ? `${Math.floor(s / 3600)}h`
    : dur(s);
  for (const el of document.querySelectorAll(".live-age, .live-duration")) {
    const ms = Date.now() - Number(el.dataset.ms);
    const sec = Math.floor(Math.abs(ms) / 1000);
    const d = el.classList.contains("coarse") ? coarse(sec) : dur(sec);
    const text = el.classList.contains("live-duration") ? d
      : ms < 0 ? `in ${d}` : `${d} ago`;
    if (el.textContent !== text) el.textContent = text;
  }
}, 1000);
"""


def add_live_times() -> None:
    """Tick the page's countdowns in the browser: `.live-age` spans (as
    `age_str`) and `.live-duration` ones (as `duration_str`; with class
    `coarse` too, as with `coarse=True`), each to its `data-ms`. From the
    server, each tick would be an element update, which
    re-renders the whole page (see `mpi_strip_view`), dropping any text
    selected in it.
    """
    ui.add_head_html(f"<script>{_LIVE_TIMES_JS}</script>")
