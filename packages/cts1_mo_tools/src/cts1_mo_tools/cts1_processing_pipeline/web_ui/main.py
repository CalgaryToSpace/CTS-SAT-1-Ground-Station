"""CTS-SAT-1 Processing Pipeline Web UI.

A NiceGUI dashboard over `everything_decoded.parquet`:
recent beacon(s) at a glance, plus line/scatter charts for every field in
the basic and extended beacon packets, grouped by subsystem -- see
`beacon_stats_page`, `time_series_page`, `packet_browser_page`,
`satellite_events_page`, `mpi_data_page`, `mpi_strip_view`, `downlinked_files_page`,
`file_reassembler_page`, `overpasses_page`, `pipeline_status_page`,
`space_weather_page`, `downlink_metrics_page`, and `export_page` for the
individual pages, and `nav_pipeline_indicator` for the navbar's live pipeline
progress.

Usage (uv):
    uv run cts1_serve_dashboard
    uv run cts1_serve_dashboard --data-dir output
    uv run cts1_serve_dashboard --hours 6
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

__all__ = ["main"]

import os
from dataclasses import dataclass
from pathlib import Path

import tyro
from dotenv import load_dotenv
from fastapi import Request
from fastapi.responses import RedirectResponse
from nicegui import app, ui

from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate import (
    pipeline as step_1_pipeline,
)
from cts1_mo_tools.satkit_data import ensure_iers_tables

from .beacon_stats_page import build_beacon_stats_page
from .downlink_metrics_page import DOWNLINK_METRICS_PATH, build_downlink_metrics_page
from .downlinked_files import register_downlinked_file_routes
from .downlinked_files_page import (
    IMAGE_GALLERY_PATH,
    SATELLITE_FILES_PATH,
    build_image_gallery_page,
    build_satellite_files_page,
)
from .export_page import build_export_page
from .export_raw import register_raw_export_route
from .file_reassembler_page import build_file_reassembler_page
from .image_map import register_image_map_routes
from .image_map_page import IMAGE_MAP_PATH, build_image_map_page
from .mpi_data_page import build_mpi_data_page, register_mpi_thumbnail_route
from .mpi_strip_view import MPI_VIS_PATH, build_mpi_vis_page, vis_page_url
from .nav_pipeline_indicator import build_nav_pipeline_indicator
from .overpasses_page import build_overpasses_page
from .packet_browser_page import build_packet_browser_page
from .pipeline_status_page import build_pipeline_status_page
from .plan_auth import build_nav_user
from .plan_list_page import PLAN_LIST_PATH, build_plan_list_page
from .plan_ops import USERS_FILENAME
from .plan_ops_page import PLAN_OPS_PATH, build_plan_ops_page
from .preview_image_route import register_preview_image_route
from .satellite_events_page import build_satellite_events_page
from .space_weather_page import SPACE_WEATHER_PATH, build_space_weather_page
from .time_series_page import build_time_series_page

# Signs the cookie `app.storage.user` uses to remember each browser (its dark
# mode preference, and who's signed in to Plan). The signed-in name
# lives server-side, keyed by a random per-browser ID, so the fixed fallback
# doesn't let anyone sign in -- but set your own in production regardless.
STORAGE_SECRET = os.environ.get(
    "CTS1_WEB_STORAGE_SECRET", "cts1-processing-pipeline-web-ui"
)

APP_TITLE = "FrontierSat Dashboard 🐮"

# Navbar dropdowns: group label -> its pages, (label, path).
NAV_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Telemetry",
        (
            ("Beacon Data", "/"),
            ("Time Series", "/time-series"),
            ("Satellite Events", "/satellite-events"),
            ("Browse Packets", "/browse-packets"),
        ),
    ),
    ("MPI", (("MPI Data", "/mpi-data"), ("MPI Vis", MPI_VIS_PATH))),
    (
        "Files",
        (
            ("Files", SATELLITE_FILES_PATH),
            ("Image Gallery", IMAGE_GALLERY_PATH),
            ("Image Map", IMAGE_MAP_PATH),
            ("File Reassembler", "/file-reassembler"),
        ),
    ),
    (
        "Ops",
        (
            ("Overpasses", "/overpasses"),
            ("Plan", PLAN_OPS_PATH),
            ("Plan List", PLAN_LIST_PATH),
            ("Space Weather", SPACE_WEATHER_PATH),
            ("Downlink Metrics", DOWNLINK_METRICS_PATH),
        ),
    ),
    (
        "Data",
        (
            ("Pipeline Status", "/pipeline-status"),
            ("Export Data", "/export"),
        ),
    ),
)
NAV_LINKS = tuple(link for _, links in NAV_GROUPS for link in links)

# Tailwind's `xl` breakpoint: below it, the navbar collapses its links into a
# menu button -- keep in step with the `xl:` classes in `_nav`.
NAV_COLLAPSE_BELOW_PX = 1280


def _page_title(path: str) -> str:
    """Browser tab title for the page at `path`, e.g. "Beacon Data | <app>"."""
    label = next(label for label, link in NAV_LINKS if link == path)
    return f"{label} | {APP_TITLE}"


@dataclass(frozen=True, slots=True)
class Args:
    """CTS-SAT-1 processing pipeline web UI."""

    data_dir: Path = step_1_pipeline.DEFAULT_DATA_DIR
    """Directory every pipeline step reads/writes its file(s) in -- each
    page finds the file(s) it needs by a fixed filename inside it."""

    hours: float = 24.0
    """Default chart time window, in hours. Adjustable in the UI afterward."""

    port: int = 8089
    """Port to serve the dashboard on."""

    plan_ops_users_file: Path | None = None
    """JSON file of `{"name": "password", ...}` allowed into the Plan
    page, re-read on every check. Default: `plan_ops_users.json` in
    `data_dir`."""


def _nav_item(label: str, path: str, *, indent: bool = False) -> None:
    """A menu entry that's a real link (`href`), so middle-click and
    "open in new tab" still work."""
    item = ui.menu_item(label).props(f'href="{path}"').classes("text-base")
    if indent:
        item.classes("pl-8")


def _build_pages(args: Args) -> None:  # noqa: C901, PLR0915
    users_file = args.plan_ops_users_file or args.data_dir / USERS_FILENAME

    def _nav(*, sign_in_link: bool = False) -> None:
        # Remembered per-browser (see STORAGE_SECRET) so a toggle sticks
        # across page navigations and later visits; defaults to light for a
        # browser that's never set a preference.
        dark = ui.dark_mode(app.storage.user.get("dark_mode", False))

        def _toggle_dark() -> None:
            dark.toggle()
            app.storage.user["dark_mode"] = dark.value

        # Below Tailwind's `xl` breakpoint the full link row doesn't fit (it
        # used to wrap into a multi-row header eating a third of a phone
        # screen): collapse it into a menu button, slim the header down, and
        # let it slide away while scrolling down (Quasar's `reveal`), coming
        # back on scroll up. `:reveal` is evaluated in the browser on render.
        header = ui.header().classes(
            "items-center gap-2 px-2 py-1 xl:gap-4 xl:px-4 xl:py-2"
        )
        header.props[":reveal"] = f"window.innerWidth < {NAV_COLLAPSE_BELOW_PX}"
        with header:
            with (
                ui.button(icon="menu")
                .props("flat round dense color=white")
                .classes("xl:hidden"),
                ui.menu().classes("min-w-56"),
            ):
                # Divider + small caps heading per group, links indented under it.
                for i, (group, links) in enumerate(NAV_GROUPS):
                    if i:
                        ui.separator()
                    ui.item_label(group).props("header").classes(
                        "text-xs font-bold uppercase tracking-wider pb-1"
                    )
                    for label, path in links:
                        _nav_item(label, path, indent=True)
            ui.label(APP_TITLE).classes(
                "min-w-0 truncate text-base font-bold 2xl:text-lg"
            )
            # One dropdown per group, so the row stays short as pages are added.
            with ui.row().classes(
                "max-xl:hidden items-center gap-0 ml-2 2xl:ml-4 "
                "divide-x divide-white/25"
            ):
                for group, links in NAV_GROUPS:
                    with (
                        ui.dropdown_button(group, auto_close=True)
                        .props(
                            "flat no-caps color=white "
                            # Menu hangs from the button's left edge, square top.
                            'menu-anchor="bottom left" menu-self="top left" '
                            'content-class="rounded-none rounded-b-sm"'
                        )
                        .classes("font-normal text-sm px-3 2xl:text-base 2xl:px-4")
                    ):
                        for label, path in links:
                            _nav_item(label, path)
            ui.space()
            build_nav_pipeline_indicator(args.data_dir)
            build_nav_user(users_file, sign_in_link=sign_in_link)
            ui.button(icon="dark_mode", on_click=_toggle_dark).props(
                "flat round dense color=white"
            ).bind_icon_from(
                dark,
                "value",
                backward=lambda is_dark: "light_mode" if is_dark else "dark_mode",
            ).tooltip("Toggle dark mode")

    @ui.page("/", title=_page_title("/"))
    def beacon_stats_page() -> None:
        _nav()
        build_beacon_stats_page(args.data_dir, args.hours)

    @ui.page("/time-series", title=_page_title("/time-series"))
    async def time_series_page() -> None:
        _nav()
        await build_time_series_page(args.data_dir)

    @ui.page("/browse-packets", title=_page_title("/browse-packets"))
    def packet_browser_page() -> None:
        _nav()
        build_packet_browser_page(args.data_dir)

    @ui.page("/satellite-events", title=_page_title("/satellite-events"))
    def satellite_events_page() -> None:
        _nav()
        build_satellite_events_page(args.data_dir)

    @ui.page("/mpi-data", title=_page_title("/mpi-data"))
    def mpi_data_page(collection: str | None = None) -> RedirectResponse | None:
        if collection:
            # The strip view used to open over this page, at this URL.
            return RedirectResponse(vis_page_url(collection))
        _nav()
        build_mpi_data_page(args.data_dir)
        return None

    @ui.page(MPI_VIS_PATH, title=_page_title(MPI_VIS_PATH))
    def mpi_vis_page(collection: str | None = None) -> None:
        _nav()
        build_mpi_vis_page(args.data_dir, collection=collection)

    @ui.page(SATELLITE_FILES_PATH, title=_page_title(SATELLITE_FILES_PATH))
    def satellite_files_page(request: Request, file: str | None = None) -> None:
        _nav()
        build_satellite_files_page(
            args.data_dir, file_key=file, referer=request.headers.get("referer")
        )

    @ui.page(IMAGE_GALLERY_PATH, title=_page_title(IMAGE_GALLERY_PATH))
    def image_gallery_page() -> None:
        _nav()
        build_image_gallery_page(args.data_dir)

    @ui.page(IMAGE_MAP_PATH, title=_page_title(IMAGE_MAP_PATH))
    def image_map_page() -> None:
        _nav()
        build_image_map_page(args.data_dir)

    @ui.page("/file-reassembler", title=_page_title("/file-reassembler"))
    def file_reassembler_page() -> None:
        _nav()
        build_file_reassembler_page(args.data_dir)

    @ui.page("/overpasses", title=_page_title("/overpasses"))
    def overpasses_page() -> None:
        _nav(sign_in_link=True)  # Signing in shows its plan columns.
        build_overpasses_page(args.data_dir, users_file)

    @ui.page("/pipeline-status", title=_page_title("/pipeline-status"))
    def pipeline_status_page() -> None:
        _nav()
        build_pipeline_status_page(args.data_dir)

    @ui.page("/export", title=_page_title("/export"))
    def export_page() -> None:
        _nav()
        build_export_page(args.data_dir)

    @ui.page(PLAN_OPS_PATH, title=_page_title(PLAN_OPS_PATH))
    def plan_ops_page(aos: str | None = None) -> None:
        _nav()
        build_plan_ops_page(
            args.data_dir,
            users_file,
            aos,
        )

    @ui.page(PLAN_LIST_PATH, title=_page_title(PLAN_LIST_PATH))
    def plan_list_page() -> None:
        _nav()
        build_plan_list_page(args.data_dir, users_file)

    @ui.page(SPACE_WEATHER_PATH, title=_page_title(SPACE_WEATHER_PATH))
    def space_weather_page() -> None:
        _nav()
        build_space_weather_page(args.data_dir)

    @ui.page(DOWNLINK_METRICS_PATH, title=_page_title(DOWNLINK_METRICS_PATH))
    def downlink_metrics_page() -> None:
        _nav()
        build_downlink_metrics_page(args.data_dir)

    register_raw_export_route(app, args.data_dir)
    register_preview_image_route(app)
    register_downlinked_file_routes(app, args.data_dir)
    register_image_map_routes(app, args.data_dir)
    register_mpi_thumbnail_route(app, args.data_dir)


def main() -> None:
    """Entry point: parse CLI args, build pages, and start the NiceGUI server."""
    load_dotenv()  # CARTO_API_KEY, when run outside docker compose
    args = tyro.cli(Args)
    ensure_iers_tables()
    _build_pages(args)
    # "info" (NiceGUI's default is "warning") is what turns on uvicorn's
    # per-request access log -- one line per HTTP request, to stderr, which
    # `docker compose logs web` (or the daemon's own log driver -- see
    # DEPLOY.md) already captures like every other log line in this stack.
    ui.run(
        title=APP_TITLE,
        port=args.port,
        reload=False,
        uvicorn_logging_level="info",
        storage_secret=STORAGE_SECRET,
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
