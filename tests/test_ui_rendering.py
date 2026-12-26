"""Regression tests for Streamlit UI card HTML generation."""

import re
from app.ui_helpers import (
    build_alternative_card_html,
    build_markdown_table,
    build_recommendation_card_html,
)
from src.domain.models import RestaurantCandidate


def _create_sample_candidate(**kwargs) -> RestaurantCandidate:
    defaults = {
        "place_id": "test_1",
        "name": "Test Trattoria",
        "cuisine": "Italian",
        "rating": 4.5,
        "user_ratings_count": 120,
        "price_level": 2,
        "distance_km": 2.4,
        "dietary_tags": ["Vegetarian"],
        "order_minimum_usd": 50.0,
        "cutoff_hours_before": 24.0,
        "is_open_for_delivery": True,
        "delivery_status": "confirmed",
        "venue_operational_status": "OPERATIONAL",
        "source": "fixture",
    }
    defaults.update(kwargs)
    return RestaurantCandidate(**defaults)


def test_build_recommendation_card_html_fixture_variant_is_contiguous():
    """Verify fixture card contains synthetic badges, no empty lines, and no markdown code blocks."""
    candidate = _create_sample_candidate(source="fixture")
    html = build_recommendation_card_html(candidate, "Top ranked Italian restaurant", 0.88)

    assert '<div class="rec-card">' in html
    assert "⭐ Recommended: Test Trattoria" in html
    assert '<span class="badge-public">Italian</span>' in html
    assert '<span class="badge-synth">4.5★ (120 synthetic reviews)</span>' in html
    assert '<span class="badge-public">2.4 km</span>' in html
    assert '<span class="badge-synth">delivery: synthetic eligible</span>' in html
    assert "venue:" not in html
    assert "<b>Why Selected:</b> Top ranked Italian restaurant" in html
    assert "<b>Baseline Score:</b> 0.88" in html
    assert "<b>Dietary:</b> Vegetarian" in html

    # Regression check: no blank lines inside card markup
    lines = html.splitlines()
    assert not any(line.strip() == "" for line in lines), "Found blank line inside HTML block"

    # Regression check: no line has >= 4 leading spaces following a blank line
    assert not any(line.startswith("    ") for line in lines), "Found indentation that could trigger markdown code block"


def test_build_recommendation_card_html_fixture_unavailable_delivery():
    """Verify fixture card correctly labels synthetic unavailable delivery."""
    candidate = _create_sample_candidate(
        source="fixture",
        is_open_for_delivery=False,
        delivery_status="synthetic_unavailable",
    )
    html = build_recommendation_card_html(candidate, "Fallback choice", 0.65)
    assert '<span class="badge-synth">delivery: synthetic unavailable</span>' in html


def test_build_recommendation_card_html_google_places_variant():
    """Verify Google Places card distinguishes public venue status and operational assumptions."""
    candidate = _create_sample_candidate(
        source="google_places",
        delivery_status="unverified",
        venue_operational_status="OPERATIONAL",
        rating=4.3,
        user_ratings_count=95,
        dietary_tags=[],
    )
    html = build_recommendation_card_html(candidate, "High public rating", 0.82)

    assert '<span class="badge-public">venue: OPERATIONAL</span>' in html
    assert '<span class="badge-public">4.3★ (95 public reviews)</span>' in html
    assert '<span class="badge-synth">delivery: unverified (prototype assumption)</span>' in html
    assert "<b>Dietary:</b> Standard" in html


def test_build_recommendation_card_html_google_places_missing_ratings():
    """Verify graceful fallback when public provider omits ratings."""
    candidate = _create_sample_candidate(
        source="google_places",
        rating=None,
        user_ratings_count=None,
        delivery_status="confirmed",
    )
    html = build_recommendation_card_html(candidate, "Novel addition", 0.70)
    assert '<span class="badge-synth">rating unavailable</span>' in html
    assert '<span class="badge-public">delivery: confirmed</span>' in html


def test_build_alternative_card_html():
    """Verify alternative card structure for both fixture and public sources."""
    fix_candidate = _create_sample_candidate(source="fixture")
    fix_html = build_alternative_card_html(1, fix_candidate, 0.81, "Alternative Italian choice")
    assert '<div class="alt-card">' in fix_html
    assert "<b>#1 Test Trattoria</b> (Italian, 4.5★ (synthetic), 2.4 km)" in fix_html
    assert "<i>Score: 0.81</i>" in fix_html

    gp_candidate = _create_sample_candidate(source="google_places", rating=None)
    gp_html = build_alternative_card_html(2, gp_candidate, 0.74, "Alternative unrated option")
    assert "<b>#2 Test Trattoria</b> (Italian, unrated, 2.4 km)" in gp_html


def test_build_cards_escape_html_markup():
    """Verify untrusted HTML markup in candidate fields and explanations is escaped."""
    candidate = _create_sample_candidate(
        source="google_places",
        name='<script>alert(1)</script> Bistro',
        cuisine='Italian<img src=x onerror=1>',
        dietary_tags=['<script>diet()</script>'],
        venue_operational_status='OPERATIONAL<img src=x onerror=2>',
    )
    explanation = 'Top pick <script>alert("x")</script> & <img src=x onerror=3>'

    rec_html = build_recommendation_card_html(candidate, explanation, 0.85)
    assert "<script>" not in rec_html
    assert "<img " not in rec_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rec_html
    assert "&lt;img src=x onerror=1&gt;" in rec_html
    assert "&lt;script&gt;diet()&lt;/script&gt;" in rec_html
    assert "&lt;img src=x onerror=2&gt;" in rec_html
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in rec_html

    alt_html = build_alternative_card_html(1, candidate, 0.79, explanation)
    assert "<script>" not in alt_html
    assert "<img " not in alt_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in alt_html
    assert "&lt;img src=x onerror=1&gt;" in alt_html
    assert "&lt;img src=x onerror=3&gt;" in alt_html


def test_build_markdown_table_sanitizes_pipes_and_newlines():
    """Verify Markdown table helper flattens newlines and replaces pipes while keeping '&' intact."""
    assert build_markdown_table([]) == ""

    rows = [
        {"Name": "Oak & Grain Hearth", "Notes": "Standard"},
        {"Name": "Test Bistro", "Notes": "Note line 1\n| injected | cell\r\nline 2"},
    ]
    table = build_markdown_table(rows)
    lines = table.splitlines()

    assert len(lines) == 4
    assert lines[0] == "| Name | Notes |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| Oak & Grain Hearth | Standard |"
    assert lines[3] == "| Test Bistro | Note line 1 / injected / cell line 2 |"
