"""Presentation helper functions for deterministic HTML rendering in Streamlit."""

from html import escape
from src.domain.models import RestaurantCandidate


def build_recommendation_card_html(
    candidate: RestaurantCandidate,
    explanation: str,
    score: float,
) -> str:
    """Construct a clean, self-contained HTML representation for a recommendation card.

    Badges are built as a contiguous list to avoid blank lines or excessive
    indentation when rendered through Streamlit markdown.
    """
    safe_name = escape(candidate.name, quote=True)
    safe_cuisine = escape(candidate.cuisine, quote=True)
    safe_explanation = escape(explanation, quote=True)
    cuisine_badge = f'<span class="badge-public">{safe_cuisine}</span>'

    if candidate.source == "fixture":
        deliv_badge = (
            '<span class="badge-synth">delivery: synthetic eligible</span>'
            if candidate.is_open_for_delivery and candidate.delivery_status != "synthetic_unavailable"
            else '<span class="badge-synth">delivery: synthetic unavailable</span>'
        )
        rating_badge = f'<span class="badge-synth">{candidate.rating:.1f}★ ({candidate.user_ratings_count} synthetic reviews)</span>'
    else:
        deliv_badge = (
            '<span class="badge-public">delivery: confirmed</span>'
            if candidate.delivery_status == "confirmed"
            else '<span class="badge-synth">delivery: unverified (prototype assumption)</span>'
        )
        if candidate.rating is not None and candidate.user_ratings_count is not None:
            rating_badge = f'<span class="badge-public">{candidate.rating:.1f}★ ({candidate.user_ratings_count} public reviews)</span>'
        elif candidate.rating is not None:
            rating_badge = f'<span class="badge-public">{candidate.rating:.1f}★ (review count unavailable)</span>'
        else:
            rating_badge = '<span class="badge-synth">rating unavailable</span>'

    distance_badge = f'<span class="badge-public">{candidate.distance_km} km</span>'

    badge_parts = [
        cuisine_badge,
        rating_badge,
        distance_badge,
    ]
    if candidate.source == "google_places" and candidate.venue_operational_status:
        safe_venue_status = escape(candidate.venue_operational_status, quote=True)
        badge_parts.append(f'<span class="badge-public">venue: {safe_venue_status}</span>')
    badge_parts.append(deliv_badge)

    badge_html = " ".join(badge_parts)
    dietary_str = escape(", ".join(candidate.dietary_tags), quote=True) if candidate.dietary_tags else "Standard"

    return (
        '<div class="rec-card">\n'
        '<div style="font-size: 1.15rem; font-weight: 700; color: #166534;">\n'
        f'⭐ Recommended: {safe_name} {badge_html}\n'
        '</div>\n'
        '<div style="margin-top: 8px; font-size: 0.92rem; color: #334155;">\n'
        f'<b>Why Selected:</b> {safe_explanation}\n'
        '</div>\n'
        '<div style="margin-top: 6px; font-size: 0.85rem; color: #475569;">\n'
        f'<b>Baseline Score:</b> {score:.2f} | <b>Dietary:</b> {dietary_str} | '
        f'<b>Cutoff:</b> {candidate.cutoff_hours_before:.1f}h <span class="badge-synth">informational</span>\n'
        '</div>\n'
        '</div>'
    )


def build_alternative_card_html(
    alt_rank: int,
    candidate: RestaurantCandidate,
    score: float,
    explanation: str,
) -> str:
    """Construct a clean, self-contained HTML representation for an alternative card."""
    safe_name = escape(candidate.name, quote=True)
    safe_cuisine = escape(candidate.cuisine, quote=True)
    safe_explanation = escape(explanation, quote=True)
    alt_rating = (
        f"{candidate.rating:.1f}★ (synthetic)"
        if candidate.source == "fixture"
        else (f"{candidate.rating:.1f}★" if candidate.rating is not None else "unrated")
    )
    return (
        '<div class="alt-card">\n'
        f'<b>#{alt_rank} {safe_name}</b> ({safe_cuisine}, {alt_rating}, {candidate.distance_km} km) — '
        f'<i>Score: {score:.2f}</i><br>\n'
        f'<span style="font-size: 0.84rem; color: #64748B;">{safe_explanation}</span>\n'
        '</div>'
    )


def _sanitize_table_cell(value: object) -> str:
    """Normalize newlines and escape pipe characters so table rows stay intact."""
    return " ".join(str(value).splitlines()).replace("|", "/")


def build_markdown_table(rows: list[dict]) -> str:
    """Render rows as a Markdown table with newline- and pipe-sanitized cells."""
    if not rows:
        return ""
    headers = list(rows[0].keys())
    header_line = "| " + " | ".join(_sanitize_table_cell(h) for h in headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    row_lines = [
        "| " + " | ".join(_sanitize_table_cell(row.get(h, "")) for h in headers) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line] + row_lines)
