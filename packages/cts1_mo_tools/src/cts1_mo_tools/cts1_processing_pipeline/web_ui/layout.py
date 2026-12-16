"""Shared page-chrome helpers used by every page in this web UI."""

from __future__ import annotations

__all__ = ["add_live_times", "page_shell"]

from typing import Final

from nicegui import ui


def page_shell() -> ui.column:
    """The column every page's content sits in: full page width."""
    return ui.column().classes("w-full gap-4 p-4")


_LIVE_TIMES_JS: Final = """
setInterval(() => {
  // As `duration_str`: its two largest whole units.
  const dur = (s) =>
    s < 60 ? `${s}s`
    : s < 3600 ? `${Math.floor(s / 60)}m ${s % 60}s`
    : s < 86400 ? `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`
    : `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h`;
  for (const el of document.querySelectorAll(".live-age, .live-duration")) {
    const ms = Date.now() - Number(el.dataset.ms);
    const sec = Math.floor(Math.abs(ms) / 1000);
    const text = el.classList.contains("live-duration") ? dur(sec)
      : ms < 0 ? `in ${dur(sec)}` : `${dur(sec)} ago`;
    if (el.textContent !== text) el.textContent = text;
  }
}, 1000);
"""


def add_live_times() -> None:
    """Tick the page's countdowns in the browser: `.live-age` spans (as
    `age_str`) and `.live-duration` ones (as `duration_str`), each to its
    `data-ms`. From the server, each tick would be an element update, which
    re-renders the whole page (see `mpi_strip_view`), dropping any text
    selected in it.
    """
    ui.add_head_html(f"<script>{_LIVE_TIMES_JS}</script>")
