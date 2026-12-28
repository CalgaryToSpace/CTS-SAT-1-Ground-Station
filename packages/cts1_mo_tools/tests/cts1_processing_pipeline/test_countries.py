from cts1_mo_tools.cts1_processing_pipeline.web_ui.countries import place_text


def test_place_text() -> None:
    assert place_text(51.05, -114.07) == "Canada"
    assert place_text(-29.6, 28.2) == "Lesotho"  # A hole in South Africa.
    assert place_text(-85.0, 60.0) == "Antarctica"
    assert place_text(66.0, -175.0 + 360) == "Russia"  # Past the antimeridian.
    assert place_text(60.0, -30.0).startswith("At sea, ")
    assert place_text(60.0, -30.0).endswith(" km from Iceland")
