from datetime import UTC, datetime
from pathlib import Path

from cts1_mo_tools.cts1_spreadsheet_to_agenda import (
    parse_time,
    spreadsheet_file_to_agenda_file,
)

SAMPLE_CSV = (
    Path(__file__).parent
    / "cts1_spreadsheet_to_agenda_templates"
    / "agenda_spreadsheet_template_example.csv"
)
SAMPLE_EXCEL_FILE = (
    Path(__file__).parent
    / "cts1_spreadsheet_to_agenda_templates"
    / "agenda_spreadsheet_template_example.xlsx"
)


def test_agenda_file_from_csv(tmp_path: Path) -> None:
    assert SAMPLE_CSV.is_file()

    output_file = tmp_path / "output.txt"

    spreadsheet_file_to_agenda_file(
        input_file=SAMPLE_CSV,
        output_file=output_file,
        seed=0,
    )

    assert output_file.stat().st_size > 1000


def test_agenda_file_from_xlsx(tmp_path: Path) -> None:
    assert SAMPLE_CSV.is_file()

    output_file = tmp_path / "output.txt"

    spreadsheet_file_to_agenda_file(
        input_file=SAMPLE_CSV,
        output_file=output_file,
        seed=0,
    )

    assert output_file.stat().st_size > 1000


def test_parse_time_accepts_datetimes() -> None:
    pass_start = datetime(2026, 7, 5, 23, 0, tzinfo=UTC)

    expected = datetime(2026, 7, 4, 7, 3, 0, tzinfo=UTC)
    assert parse_time(pass_start, "2026-07-04 07:03:00") == expected
    assert parse_time(pass_start, "2026-07-04T07:03:00") == expected
    assert parse_time(pass_start, "2026-07-04T07:03") == expected


def test_parse_time_time_of_day_rolls_over() -> None:
    pass_start = datetime(2026, 7, 5, 23, 0, tzinfo=UTC)

    assert parse_time(pass_start, "23:30:00") == datetime(
        2026, 7, 5, 23, 30, tzinfo=UTC
    )
    assert parse_time(pass_start, "00:10") == datetime(2026, 7, 6, 0, 10, tzinfo=UTC)
