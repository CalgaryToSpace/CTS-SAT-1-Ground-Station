"""Who's signed in to this web UI: one sign-in per browser (on the Plan page),
shared by every page that shows the plan."""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = ["USER_KEY", "build_nav_user", "signed_in_user"]

from typing import TYPE_CHECKING

from nicegui import app, ui

from . import plan_ops

if TYPE_CHECKING:
    from pathlib import Path

USER_KEY = "plan_ops_user"
"""`app.storage.user` key of this browser's signed-in user."""


def signed_in_user(users_file: Path) -> str | None:
    """This browser's user, if still in the users file."""
    user = app.storage.user.get(USER_KEY)
    return user if user in plan_ops.load_users(users_file) else None


def build_nav_user(users_file: Path, *, sign_in_link: bool) -> None:
    """The navbar's user and sign-out button -- or, signed out, a link to sign
    in if `sign_in_link` (else nothing)."""
    if (user := signed_in_user(users_file)) is None:
        if not sign_in_link:
            return
        ui.button("Sign in", icon="login").props(
            f'flat dense no-caps color=white href="{plan_ops.PLAN_OPS_PATH}"'
        )
        return

    def _sign_out() -> None:
        app.storage.user.pop(USER_KEY, None)
        ui.navigate.reload()

    ui.label(user).classes("max-sm:hidden")
    ui.button(icon="logout", on_click=_sign_out).props(
        "flat round dense color=white"
    ).tooltip("Sign out")
