"""Shared JSON pretty-printer for the dashboard's JSON views."""

import fracturedjson  # pyright: ignore[reportMissingTypeStubs]


def pretty_json(obj: object) -> str:
    """Format `obj` as readable JSON, without column alignment padding."""
    return fracturedjson.dumps(  # pyright: ignore[reportUnknownMemberType]
        obj,
        indent=2,
        line_length=60,
        max_prop_name_padding=0,
        max_table_row_complexity=-1,
        number_list_alignment="left",
    )
