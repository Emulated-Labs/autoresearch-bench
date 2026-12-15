"""Refresh the README's leaderboard figure from autoresearch-bench.com.

    python3 .github/scripts/update_leaderboard.py                 # from the website
    python3 .github/scripts/update_leaderboard.py --source FILE   # from a saved leaderboard.json

The website serves the ranking its leaderboard page shows as /leaderboard.json, built by the same
code, so the figure here always matches the page. This draws it as assets/leaderboard.svg, styled
as the website's Rankings table without its sort controls and in the website's colours (light or
dark, following GitHub's theme), and writes the figure's alt text (the full ranking, so the numbers
stay readable as text) between the README's leaderboard markers.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import urllib.request
from pathlib import Path

URL = "https://www.autoresearch-bench.com/leaderboard.json"
ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
ASSETS = ROOT / "assets"
START = "<!-- leaderboard:start -->"
END = "<!-- leaderboard:end -->"

SANS = "'Miranda Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# The website's DataTable (components/ui/DataTable.tsx) as it lays out the Rankings table at its
# 872 px measure: text-small (14 px) throughout, cells padded py-table-y (8 px) and pr-table-x
# (16 px), the first column also pl-table-x, and a 1 px border-b under the header and every row but
# the last. A row is 8 + 20.3 (line height) + 8 + 1 px tall, as the browser measures it.
TABLE_WIDTH = 872
FONT_SIZE = 14
CELL_X = 16
HEADER_HEIGHT = 36.8
ROW_HEIGHT = 37.3
RULE = 1

# Where the text and the marks sit in a row: the middle of the 20.3 px line, and the baseline a
# little below it for 14 px text.
MIDDLE = 8 + 20.3 / 2
BASELINE = MIDDLE + 5

# The header's sort control (a 4 px gap and a 12 px icon) is not drawn, but its width still counts
# when the columns are sized, so they land where the site's do.
SORT_CONTROL = 16

# ModelNameCell (layout "inline"): a 16 px logo, then the name 10 px (gap-2.5) to its right.
LOGO_SIZE = 16
LOGO_GAP = 10

# ScoreBar (layout "inline"): a square-cornered h-bar (10 px) track filling the cell, then the value
# 12 px (gap-3) to its right. The score cell is at least min-w-[11rem] (176 px).
BAR_HEIGHT = 10
BAR_GAP = 12
SCORE_MIN_WIDTH = 176

# Helvetica's advance widths (per 1000 units of the em) for printable ASCII, to estimate how wide
# text sets when sizing the columns the way the browser's automatic table layout does. Miranda Sans
# runs slightly narrower; the estimate only has to put the columns near the site's.
GLYPH_WIDTHS = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
    333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
]  # fmt: skip

# Monospace digits are 0.6 em wide (IBM Plex Mono and the system monospace fonts alike).
MONO_ADVANCE = 0.6


# The website's tokens (styles/tokens.css) for each role in the table, light then dark. The figure
# is one SVG whose own dark media query swaps the colours: shown as an image, an SVG takes its
# colour scheme from the page, which GitHub sets from its theme (a <picture> would follow the OS).
# The roles are the DataTable's: the header is text-table-head, the rank text-secondary, the model
# name text-heading, the harness (and any currentColor logo) text-tertiary, the score text-text,
# the rules border, and the bar track chart-track. Bars take the provider's brand colour, and a
# provider without one falls back to --brand-emulated, the accent (Moonshot's Kimi among them).
DAY = {
    "head": "#1e2939",
    "rank": "#4a5565",
    "name": "#101828",
    "harness": "#364153",
    "value": "#1f1f1f",
    "rule": "#ededed",
    "track": "#f3f4f6",
    "anthropic": "#d97757",
    "openai": "#10a37f",
    "google": "#4285f4",
    "xai": "#1a1a1a",
    "other": "#0d7377",
}
NIGHT = {
    "head": "#e4e4e7",
    "rank": "#a1a1aa",
    "name": "#fafafa",
    "harness": "#d4d4d8",
    "value": "#ededed",
    "rule": "#1f1f1f",
    "track": "#1f1f23",
    "anthropic": "#d97757",
    "openai": "#10a37f",
    "google": "#4285f4",
    "xai": "#e4e4e7",
    "other": "#5bbbb8",
}
BRANDS = {"Anthropic": "anthropic", "OpenAI": "openai", "Google": "google", "xAI": "xai"}

# The model-family logos the website draws in its tables (content/data/model-family-logos.json,
# synced from SVGL), as (light, dark) markup; dark is None where one mark serves both themes. Claude
# Sonnet and Claude Fable use the Claude mark, as on the site.
LOGOS: dict[str, tuple[str, str | None]] = {
    "GPT": (
        (
            '<svg preserveAspectRatio="xMidYMid" viewBox="0 0 256 260"><path d="M239.184 '
            "106.203a64.716 64.716 0 0 0-5.576-53.103C219.452 28.459 191 15.784 163.213 "
            "21.74A65.586 65.586 0 0 0 52.096 45.22a64.716 64.716 0 0 0-43.23 31.36c-14.31 "
            "24.602-11.061 55.634 8.033 76.74a64.665 64.665 0 0 0 5.525 53.102c14.174 24.65 "
            "42.644 37.324 70.446 31.36a64.72 64.72 0 0 0 48.754 21.744c28.481.025 53.714-18.361 "
            "62.414-45.481a64.767 64.767 0 0 0 43.229-31.36c14.137-24.558 "
            "10.875-55.423-8.083-76.483Zm-97.56 136.338a48.397 48.397 0 0 "
            "1-31.105-11.255l1.535-.87 51.67-29.825a8.595 8.595 0 0 0 4.247-7.367v-72.85l21.845 "
            "12.636c.218.111.37.32.409.563v60.367c-.056 26.818-21.783 48.545-48.601 "
            "48.601Zm-104.466-44.61a48.345 48.345 0 0 1-5.781-32.589l1.534.921 51.722 "
            "29.826a8.339 8.339 0 0 0 8.441 0l63.181-36.425v25.221a.87.87 0 0 1-.358.665l-52.335 "
            "30.184c-23.257 13.398-52.97 5.431-66.404-17.803ZM23.549 85.38a48.499 48.499 0 0 1 "
            "25.58-21.333v61.39a8.288 8.288 0 0 0 4.195 7.316l62.874 36.272-21.845 "
            "12.636a.819.819 0 0 1-.767 0L41.353 "
            "151.53c-23.211-13.454-31.171-43.144-17.804-66.405v.256Zm179.466 "
            "41.695-63.08-36.63L161.73 77.86a.819.819 0 0 1 .768 0l52.233 30.184a48.6 48.6 0 0 "
            "1-7.316 87.635v-61.391a8.544 8.544 0 0 "
            "0-4.4-7.213Zm21.742-32.69-1.535-.922-51.619-30.081a8.39 8.39 0 0 0-8.492 0L99.98 "
            "99.808V74.587a.716.716 0 0 1 .307-.665l52.233-30.133a48.652 48.652 0 0 1 72.236 "
            "50.391v.205ZM88.061 139.097l-21.845-12.585a.87.87 0 0 1-.41-.614V65.685a48.652 "
            "48.652 0 0 1 79.757-37.346l-1.535.87-51.67 29.825a8.595 8.595 0 0 0-4.246 "
            "7.367l-.051 72.697Zm11.868-25.58 28.138-16.217 28.188 16.218v32.434l-28.086 "
            '16.218-28.188-16.218-.052-32.434Z"/></svg>'
        ),
        (
            '<svg preserveAspectRatio="xMidYMid" viewBox="0 0 256 260"><path fill="#fff" '
            'd="M239.184 106.203a64.716 64.716 0 0 0-5.576-53.103C219.452 28.459 191 15.784 '
            "163.213 21.74A65.586 65.586 0 0 0 52.096 45.22a64.716 64.716 0 0 0-43.23 "
            "31.36c-14.31 24.602-11.061 55.634 8.033 76.74a64.665 64.665 0 0 0 5.525 "
            "53.102c14.174 24.65 42.644 37.324 70.446 31.36a64.72 64.72 0 0 0 48.754 "
            "21.744c28.481.025 53.714-18.361 62.414-45.481a64.767 64.767 0 0 0 "
            "43.229-31.36c14.137-24.558 10.875-55.423-8.083-76.483Zm-97.56 136.338a48.397 48.397 "
            "0 0 1-31.105-11.255l1.535-.87 51.67-29.825a8.595 8.595 0 0 0 "
            "4.247-7.367v-72.85l21.845 12.636c.218.111.37.32.409.563v60.367c-.056 26.818-21.783 "
            "48.545-48.601 48.601Zm-104.466-44.61a48.345 48.345 0 0 1-5.781-32.589l1.534.921 "
            "51.722 29.826a8.339 8.339 0 0 0 8.441 0l63.181-36.425v25.221a.87.87 0 0 "
            "1-.358.665l-52.335 30.184c-23.257 13.398-52.97 5.431-66.404-17.803ZM23.549 "
            "85.38a48.499 48.499 0 0 1 25.58-21.333v61.39a8.288 8.288 0 0 0 4.195 7.316l62.874 "
            "36.272-21.845 12.636a.819.819 0 0 1-.767 0L41.353 "
            "151.53c-23.211-13.454-31.171-43.144-17.804-66.405v.256Zm179.466 "
            "41.695-63.08-36.63L161.73 77.86a.819.819 0 0 1 .768 0l52.233 30.184a48.6 48.6 0 0 "
            "1-7.316 87.635v-61.391a8.544 8.544 0 0 "
            "0-4.4-7.213Zm21.742-32.69-1.535-.922-51.619-30.081a8.39 8.39 0 0 0-8.492 0L99.98 "
            "99.808V74.587a.716.716 0 0 1 .307-.665l52.233-30.133a48.652 48.652 0 0 1 72.236 "
            "50.391v.205ZM88.061 139.097l-21.845-12.585a.87.87 0 0 1-.41-.614V65.685a48.652 "
            "48.652 0 0 1 79.757-37.346l-1.535.87-51.67 29.825a8.595 8.595 0 0 0-4.246 "
            "7.367l-.051 72.697Zm11.868-25.58 28.138-16.217 28.188 16.218v32.434l-28.086 "
            '16.218-28.188-16.218-.052-32.434Z"/></svg>'
        ),
    ),
    "Claude Opus": (
        (
            '<svg preserveAspectRatio="xMidYMid" viewBox="0 0 256 257"><path fill="#D97757" '
            'd="m50.228 170.321 '
            "50.357-28.257.843-2.463-.843-1.361h-2.462l-8.426-.518-28.775-.778-24.952-1.037-24.17"
            "5-1.296-6.092-1.297L0 125.796l.583-3.759 5.12-3.434 7.324.648 16.202 1.101 24.304 "
            "1.685 17.629 1.037 26.118 "
            "2.722h4.148l.583-1.685-1.426-1.037-1.101-1.037-25.147-17.045-27.22-18.017-14.258-10."
            "37-7.713-5.25-3.888-4.925-1.685-10.758 7-7.713 9.397.649 2.398.648 9.527 7.323 "
            "20.35 15.75L94.817 91.9l3.889 3.24 "
            "1.555-1.102.195-.777-1.75-2.917-14.453-26.118-15.425-26.572-6.87-11.018-1.814-6.61c-"
            ".648-2.723-1.102-4.991-1.102-7.778l7.972-10.823L71.42 0 82.05 1.426l4.472 3.888 "
            "6.61 15.101 10.694 23.786 16.591 32.34 4.861 9.592 2.592 8.879.973 "
            "2.722h1.685v-1.556l1.36-18.211 2.528-22.36 2.463-28.776.843-8.1 4.018-9.722 "
            "7.971-5.25 6.222 2.981 5.12 7.324-.713 4.73-3.046 19.768-5.962 30.98-3.889 "
            "20.739h2.268l2.593-2.593 10.499-13.934 17.628-22.036 7.778-8.749 9.073-9.657 "
            "5.833-4.601h11.018l8.1 12.055-3.628 12.443-11.342 14.388-9.398 12.184-13.48 "
            "18.147-8.426 14.518.778 1.166 2.01-.194 30.46-6.481 16.462-2.982 19.637-3.37 8.88 "
            "4.148.971 4.213-3.5 8.62-20.998 5.184-24.628 4.926-36.682 8.685-.454.324.519.648 "
            "16.526 1.555 7.065.389h17.304l32.21 2.398 8.426 5.574 5.055 6.805-.843 5.184-12.962 "
            "6.611-17.498-4.148-40.83-9.721-14-3.5h-1.944v1.167l11.666 11.406 21.387 19.314 "
            "26.767 24.887 1.36 6.157-3.434 "
            "4.86-3.63-.518-23.526-17.693-9.073-7.972-20.545-17.304h-1.36v1.814l4.73 6.935 "
            "25.017 37.59 1.296 11.536-1.814 3.76-6.481 "
            "2.268-7.13-1.297-14.647-20.544-15.1-23.138-12.185-20.739-1.49.843-7.194 77.448-3.37 "
            "3.953-7.778 2.981-6.48-4.925-3.436-7.972 3.435-15.749 4.148-20.544 3.37-16.333 "
            "3.046-20.285 1.815-6.74-.13-.454-1.49.194-15.295 20.999-23.267 31.433-18.406 "
            "19.702-4.407 1.75-7.648-3.954.713-7.064 4.277-6.286 25.47-32.405 15.36-20.092 "
            "9.917-11.6-.065-1.686h-.583L44.07 198.125l-12.055 1.555-5.185-4.86.648-7.972 "
            '2.463-2.593 20.35-13.999-.064.065Z"/></svg>'
        ),
        None,
    ),
    "Gemini": (
        (
            '<svg viewBox="0 0 296 298" fill="none"><mask id="a" width="296" height="298" x="0" '
            'y="0" maskUnits="userSpaceOnUse" style="mask-type:alpha"><path fill="#3186FF" '
            'd="M141.201 4.886c2.282-6.17 11.042-6.071 13.184.148l5.985 17.37a184.004 184.004 0 '
            "0 0 111.257 113.049l19.304 6.997c6.143 2.227 6.156 10.91.02 13.155l-19.35 "
            "7.082a184.001 184.001 0 0 0-109.495 109.385l-7.573 20.629c-2.241 6.105-10.869 "
            "6.121-13.133.025l-7.908-21.296a184 184 0 0 "
            "0-109.02-108.658l-19.698-7.239c-6.102-2.243-6.118-10.867-.025-13.132l20.083-7.467A18"
            '3.998 183.998 0 0 0 133.291 26.28l7.91-21.394Z"/></mask><g mask="url(#a)"><g '
            'filter="url(#b)"><ellipse cx="163" cy="149" fill="#3689FF" rx="196" '
            'ry="159"/></g><g filter="url(#c)"><ellipse cx="33.5" cy="142.5" fill="#F6C013" '
            'rx="68.5" ry="72.5"/></g><g filter="url(#d)"><ellipse cx="19.5" cy="148.5" '
            'fill="#F6C013" rx="68.5" ry="72.5"/></g><g filter="url(#e)"><path fill="#FA4340" '
            'd="M194 10.5C172 82.5 65.5 134.333 22.5 135L144-66l50 76.5Z"/></g><g '
            'filter="url(#f)"><path fill="#FA4340" d="M190.5-12.5C168.5 59.5 62 111.333 19 '
            '112L140.5-89l50 76.5Z"/></g><g filter="url(#g)"><path fill="#14BB69" d="M194.5 '
            '279.5C172.5 207.5 66 155.667 23 155l121.5 201 50-76.5Z"/></g><g '
            'filter="url(#h)"><path fill="#14BB69" d="M196.5 320.5C174.5 248.5 68 196.667 25 '
            '196l121.5 201 50-76.5Z"/></g></g><defs><filter id="b" width="464" height="390" '
            'x="-69" y="-46" color-interpolation-filters="sRGB" '
            'filterUnits="userSpaceOnUse"><feFlood flood-opacity="0" '
            'result="BackgroundImageFix"/><feBlend in="SourceGraphic" in2="BackgroundImageFix" '
            'result="shape"/><feGaussianBlur result="effect1_foregroundBlur_69_17998" '
            'stdDeviation="18"/></filter><filter id="c" width="265" height="273" x="-99" y="6" '
            'color-interpolation-filters="sRGB" filterUnits="userSpaceOnUse"><feFlood '
            'flood-opacity="0" result="BackgroundImageFix"/><feBlend in="SourceGraphic" '
            'in2="BackgroundImageFix" result="shape"/><feGaussianBlur '
            'result="effect1_foregroundBlur_69_17998" stdDeviation="32"/></filter><filter id="d" '
            'width="265" height="273" x="-113" y="12" color-interpolation-filters="sRGB" '
            'filterUnits="userSpaceOnUse"><feFlood flood-opacity="0" '
            'result="BackgroundImageFix"/><feBlend in="SourceGraphic" in2="BackgroundImageFix" '
            'result="shape"/><feGaussianBlur result="effect1_foregroundBlur_69_17998" '
            'stdDeviation="32"/></filter><filter id="e" width="299.5" height="329" x="-41.5" '
            'y="-130" color-interpolation-filters="sRGB" filterUnits="userSpaceOnUse"><feFlood '
            'flood-opacity="0" result="BackgroundImageFix"/><feBlend in="SourceGraphic" '
            'in2="BackgroundImageFix" result="shape"/><feGaussianBlur '
            'result="effect1_foregroundBlur_69_17998" stdDeviation="32"/></filter><filter id="f" '
            'width="299.5" height="329" x="-45" y="-153" color-interpolation-filters="sRGB" '
            'filterUnits="userSpaceOnUse"><feFlood flood-opacity="0" '
            'result="BackgroundImageFix"/><feBlend in="SourceGraphic" in2="BackgroundImageFix" '
            'result="shape"/><feGaussianBlur result="effect1_foregroundBlur_69_17998" '
            'stdDeviation="32"/></filter><filter id="g" width="299.5" height="329" x="-41" '
            'y="91" color-interpolation-filters="sRGB" filterUnits="userSpaceOnUse"><feFlood '
            'flood-opacity="0" result="BackgroundImageFix"/><feBlend in="SourceGraphic" '
            'in2="BackgroundImageFix" result="shape"/><feGaussianBlur '
            'result="effect1_foregroundBlur_69_17998" stdDeviation="32"/></filter><filter id="h" '
            'width="299.5" height="329" x="-39" y="132" color-interpolation-filters="sRGB" '
            'filterUnits="userSpaceOnUse"><feFlood flood-opacity="0" '
            'result="BackgroundImageFix"/><feBlend in="SourceGraphic" in2="BackgroundImageFix" '
            'result="shape"/><feGaussianBlur result="effect1_foregroundBlur_69_17998" '
            'stdDeviation="32"/></filter></defs></svg>'
        ),
        None,
    ),
    "Grok": (
        (
            '<svg viewBox="0 0 841.89 595.28"><path d="m557.09 211.99 8.31 '
            "326.37h66.56l8.32-445.18zM640.28 56.91H538.72L379.35 284.53l50.78 72.52zM201.61 "
            "538.36h101.56l50.79-72.52-50.79-72.53zM201.61 211.99l228.52 326.37h101.56L303.17 "
            '211.99z"/></svg>'
        ),
        (
            '<svg fill="#ffff" viewBox="0 0 841.89 595.28"><path d="m557.09 211.99 8.31 '
            "326.37h66.56l8.32-445.18zM640.28 56.91H538.72L379.35 284.53l50.78 72.52zM201.61 "
            "538.36h101.56l50.79-72.52-50.79-72.53zM201.61 211.99l228.52 326.37h101.56L303.17 "
            '211.99z"/></svg>'
        ),
    ),
    "Kimi": (
        (
            '<svg viewBox="0 0 512 512" fill-rule="evenodd" clip-rule="evenodd" '
            'stroke-linejoin="round" stroke-miterlimit="2"><path d="M503 114.333v280c0 '
            "60.711-49.29 110-110 110H113c-60.711 0-110-49.289-110-110v-280c0-60.71 49.289-110 "
            '110-110h280c60.71 0 110 49.29 110 110z"/><path d="M342.065 189.759c1.886-2.42 '
            "3.541-4.63 "
            "5.289-6.77.81-1.007.74-1.771-.046-2.824-7.58-9.965-8.298-21.028-3.935-32.254 "
            "3.275-8.448 10.52-12.406 19.373-13.25 5.52-.521 10.936.046 15.959 2.73 6.596 3.53 "
            "10.438 8.912 11.688 16.341.995 5.926.81 11.712-.868 17.452-2.974 10.161-10.277 "
            '15.427-20.287 16.758-8.31 1.11-16.734 1.25-25.113 1.817-.648.046-1.308 0-2.06 0z" '
            'fill="#027aff"/><path d="M321.512 144.254h-50.064l-39.637 '
            "90.384h-56.036v-89.99H131v232.868h44.787v-98.103h78.973c13.598 0 26.015-7.927 "
            "31.744-20.252v118.355h44.787v-98.103c0-23.342-18.239-42.97-41.523-44.671v-.116h-24.5"
            '93a45.577 45.577 0 0026.884-24.534l29.453-65.838z" fill="#fff"/></svg>'
        ),
        None,
    ),
    "Qwen": (
        (
            '<svg fill="currentColor" fill-rule="evenodd" viewBox="0 0 24 24"><path d="M12.604 '
            "1.34c.393.69.784 1.382 1.174 2.075a.18.18 0 00.157.091h5.552c.174 0 "
            ".322.11.446.327l1.454 2.57c.19.337.24.478.024.837-.26.43-.513.864-.76 "
            "1.3l-.367.658c-.106.196-.223.28-.04.512l2.652 "
            "4.637c.172.301.111.494-.043.77-.437.785-.882 1.564-1.335 "
            "2.34-.159.272-.352.375-.68.37-.777-.016-1.552-.01-2.327.016a.099.099 0 00-.081.05 "
            "575.097 575.097 0 01-2.705 "
            "4.74c-.169.293-.38.363-.725.364-.997.003-2.002.004-3.017.002a.537.537 0 "
            "01-.465-.271l-1.335-2.323a.09.09 0 "
            "00-.083-.049H4.982c-.285.03-.553-.001-.805-.092l-1.603-2.77a.543.543 0 "
            "01-.002-.54l1.207-2.12a.198.198 0 000-.197 550.951 550.951 0 "
            "01-1.875-3.272l-.79-1.395c-.16-.31-.173-.496.095-.965.465-.813.927-1.625 "
            "1.387-2.436.132-.234.304-.334.584-.335a338.3 338.3 0 012.589-.001.124.124 0 "
            "00.107-.063l2.806-4.895a.488.488 0 01.422-.246c.524-.001 1.053 0 1.583-.006L11.704 "
            "1c.341-.003.724.032.9.34zm-3.432.403a.06.06 0 00-.052.03L6.254 6.788a.157.157 0 "
            "01-.135.078H3.253c-.056 0-.07.025-.041.074l5.81 "
            "10.156c.025.042.013.062-.034.063l-2.795.015a.218.218 0 00-.2.116l-1.32 "
            "2.31c-.044.078-.021.118.068.118l5.716.008c.046 0 .08.02.104.061l1.403 "
            "2.454c.046.081.092.082.139 0l5.006-8.76.783-1.382a.055.055 0 01.096 0l1.424 "
            "2.53a.122.122 0 00.107.062l2.763-.02a.04.04 0 00.035-.02.041.041 0 "
            "000-.04l-2.9-5.086a.108.108 0 010-.113l.293-.507 "
            "1.12-1.977c.024-.041.012-.062-.035-.062H9.2c-.059 "
            "0-.073-.026-.043-.077l1.434-2.505a.107.107 0 000-.114L9.225 1.774a.06.06 0 "
            "00-.053-.031zm6.29 8.02c.046 0 .058.02.034.06l-.832 1.465-2.613 4.585a.056.056 0 "
            "01-.05.029.058.058 0 01-.05-.029L8.498 9.841c-.02-.034-.01-.052.028-.054l.216-.012 "
            '6.722-.012z"/></svg>'
        ),
        (
            '<svg fill="#ffff" fill-rule="evenodd" viewBox="0 0 24 24"><path d="M12.604 '
            "1.34c.393.69.784 1.382 1.174 2.075a.18.18 0 00.157.091h5.552c.174 0 "
            ".322.11.446.327l1.454 2.57c.19.337.24.478.024.837-.26.43-.513.864-.76 "
            "1.3l-.367.658c-.106.196-.223.28-.04.512l2.652 "
            "4.637c.172.301.111.494-.043.77-.437.785-.882 1.564-1.335 "
            "2.34-.159.272-.352.375-.68.37-.777-.016-1.552-.01-2.327.016a.099.099 0 00-.081.05 "
            "575.097 575.097 0 01-2.705 "
            "4.74c-.169.293-.38.363-.725.364-.997.003-2.002.004-3.017.002a.537.537 0 "
            "01-.465-.271l-1.335-2.323a.09.09 0 "
            "00-.083-.049H4.982c-.285.03-.553-.001-.805-.092l-1.603-2.77a.543.543 0 "
            "01-.002-.54l1.207-2.12a.198.198 0 000-.197 550.951 550.951 0 "
            "01-1.875-3.272l-.79-1.395c-.16-.31-.173-.496.095-.965.465-.813.927-1.625 "
            "1.387-2.436.132-.234.304-.334.584-.335a338.3 338.3 0 012.589-.001.124.124 0 "
            "00.107-.063l2.806-4.895a.488.488 0 01.422-.246c.524-.001 1.053 0 1.583-.006L11.704 "
            "1c.341-.003.724.032.9.34zm-3.432.403a.06.06 0 00-.052.03L6.254 6.788a.157.157 0 "
            "01-.135.078H3.253c-.056 0-.07.025-.041.074l5.81 "
            "10.156c.025.042.013.062-.034.063l-2.795.015a.218.218 0 00-.2.116l-1.32 "
            "2.31c-.044.078-.021.118.068.118l5.716.008c.046 0 .08.02.104.061l1.403 "
            "2.454c.046.081.092.082.139 0l5.006-8.76.783-1.382a.055.055 0 01.096 0l1.424 "
            "2.53a.122.122 0 00.107.062l2.763-.02a.04.04 0 00.035-.02.041.041 0 "
            "000-.04l-2.9-5.086a.108.108 0 010-.113l.293-.507 "
            "1.12-1.977c.024-.041.012-.062-.035-.062H9.2c-.059 "
            "0-.073-.026-.043-.077l1.434-2.505a.107.107 0 000-.114L9.225 1.774a.06.06 0 "
            "00-.053-.031zm6.29 8.02c.046 0 .058.02.034.06l-.832 1.465-2.613 4.585a.056.056 0 "
            "01-.05.029.058.058 0 01-.05-.029L8.498 9.841c-.02-.034-.01-.052.028-.054l.216-.012 "
            '6.722-.012z"/></svg>'
        ),
    ),
    "DeepSeek": (
        (
            '<svg viewBox="0 0 24 24"><path fill="#4D6BFE" d="M23.748 '
            "4.482c-.254-.124-.364.113-.512.234-.051.039-.094.09-.137.136-.372.397-.806.657-1.373"
            ".626-.829-.046-1.537.214-2.163.848-.133-.782-.575-1.248-1.247-1.548-.352-.156-.708-."
            "311-.955-.65-.172-.241-.219-.51-.305-.774-.055-.16-.11-.323-.293-.35-.2-.031-.278.13"
            "6-.356.276-.313.572-.434 1.202-.422 1.84.027 1.436.633 2.58 1.838 "
            "3.393.137.093.172.187.129.323-.082.28-.18.552-.266.833-.055.179-.137.217-.329.14a5.5"
            "26 5.526 0 0 1-1.736-1.18c-.857-.828-1.631-1.742-2.597-2.458a11.365 11.365 0 0 "
            "0-.689-.471c-.985-.957.13-1.743.388-1.836.27-.098.093-.432-.779-.428-.872.004-1.67.2"
            "95-2.687.684a3.055 3.055 0 0 1-.465.137 9.597 9.597 0 0 0-2.883-.102c-1.885.21-3.39 "
            "1.102-4.497 2.623C.082 8.606-.231 10.684.152 12.85c.403 2.284 1.569 4.175 3.36 "
            "5.653 1.858 1.533 3.997 2.284 6.438 2.14 1.482-.085 3.133-.284 "
            "4.994-1.86.47.234.962.327 1.78.397.63.059 1.236-.03 "
            "1.705-.128.735-.156.684-.837.419-.961-2.155-1.004-1.682-.595-2.113-.926 1.096-1.296 "
            "2.746-2.642 3.392-7.003.05-.347.007-.565 0-.845-.004-.17.035-.237.23-.256a4.173 "
            "4.173 0 0 0 1.545-.475c1.396-.763 1.96-2.015 "
            "2.093-3.517.02-.23-.004-.467-.247-.588zM11.581 "
            "18c-2.089-1.642-3.102-2.183-3.52-2.16-.392.024-.321.471-.235.763.09.288.207.486.371."
            "739.114.167.192.416-.113.603-.673.416-1.842-.14-1.897-.167-1.361-.802-2.5-1.86-3.301"
            "-3.307-.774-1.393-1.224-2.887-1.298-4.482-.02-.386.093-.522.477-.592a4.696 4.696 0 "
            "0 1 1.529-.039c2.132.312 3.946 1.265 5.468 2.774.868.86 1.525 1.887 2.202 2.891.72 "
            "1.066 1.494 2.082 2.48 "
            "2.914.348.292.625.514.891.677-.802.09-2.14.11-3.054-.614zm1-6.44a.306.306 0 0 1 "
            ".415-.287.302.302 0 0 1 .2.288.306.306 0 0 1-.31.307.303.303 0 0 1-.304-.308zm3.11 "
            "1.596c-.2.081-.399.151-.59.16a1.245 1.245 0 0 "
            "1-.798-.254c-.274-.23-.47-.358-.552-.758a1.73 1.73 0 0 1 "
            ".016-.588c.07-.327-.008-.537-.239-.727-.187-.156-.426-.199-.688-.199a.559.559 0 0 "
            "1-.254-.078.253.253 0 0 1-.114-.358c.028-.054.16-.186.192-.21.356-.202.767-.136 "
            "1.146.016.352.144.618.408 "
            '1.001.782.391.451.462.576.685.914.176.265.336.537.445.848.067.195-.019.354-.25.452z"'
            "/></svg>"
        ),
        None,
    ),
    "Composer": (
        (
            '<svg id="Ebene_1" viewBox="0 0 466.73 532.09"><path '
            'd="M457.43,125.94L244.42,2.96c-6.84-3.95-15.28-3.95-22.12,0L9.3,125.94c-5.75,3.32-9.'
            "3,9.46-9.3,16.11v247.99c0,6.65,3.55,12.79,9.3,16.11l213.01,122.98c6.84,3.95,15.28,3."
            "95,22.12,0l213.01-122.98c5.75-3.32,9.3-9.46,9.3-16.11v-247.99c0-6.65-3.55-12.79-9.3-"
            "16.11h-.01ZM444.05,151.99l-205.63,356.16c-1.39,2.4-5.06,1.42-5.06-1.36v-233.21c0-4.6"
            "6-2.49-8.97-6.53-11.31L24.87,145.67c-2.4-1.39-1.42-5.06,1.36-5.06h411.26c5.84,0,9.49"
            ',6.33,6.57,11.39h-.01Z"/></svg>'
        ),
        (
            '<svg id="Ebene_1" viewBox="0 0 466.73 532.09"><path '
            'd="M457.43,125.94L244.42,2.96c-6.84-3.95-15.28-3.95-22.12,0L9.3,125.94c-5.75,3.32-9.'
            "3,9.46-9.3,16.11v247.99c0,6.65,3.55,12.79,9.3,16.11l213.01,122.98c6.84,3.95,15.28,3."
            "95,22.12,0l213.01-122.98c5.75-3.32,9.3-9.46,9.3-16.11v-247.99c0-6.65-3.55-12.79-9.3-"
            "16.11h-.01ZM444.05,151.99l-205.63,356.16c-1.39,2.4-5.06,1.42-5.06-1.36v-233.21c0-4.6"
            "6-2.49-8.97-6.53-11.31L24.87,145.67c-2.4-1.39-1.42-5.06,1.36-5.06h411.26c5.84,0,9.49"
            ',6.33,6.57,11.39h-.01Z"/></svg>'
        ),
    ),
}
FAMILY_ALIASES = {"Claude Sonnet": "Claude Opus", "Claude Fable": "Claude Opus"}
FAMILIES = [
    "GPT",
    "Claude Opus",
    "Claude Sonnet",
    "Claude Fable",
    "Gemini",
    "Grok",
    "GLM",
    "Kimi",
    "Qwen",
    "DeepSeek",
    "Composer",
]

# How the website reads a model's family from its name (model-family-logos.ts resolveModelFamily),
# first match wins; with no match the family follows the provider.
FAMILY_PATTERNS = [
    (r"\bfable\b", "Claude Fable"),
    (r"\bsonnet\b", "Claude Sonnet"),
    (r"\b(opus|haiku)\b", "Claude Opus"),
    (r"\bclaude\b", "Claude Opus"),
    (r"\b(composer|cursor)\b", "Composer"),
    (r"\b(gpt|codex|o[1-9])\b|^gpt", "GPT"),
    (r"\b(gemini|gemma)\b", "Gemini"),
    (r"\b(grok|xai)\b", "Grok"),
    (r"\b(glm|zhipu|chatglm)\b", "GLM"),
    (r"\b(kimi|moonshot)\b", "Kimi"),
    (r"\bqwen\b", "Qwen"),
    (r"\bdeepseek\b", "DeepSeek"),
]
PROVIDER_FAMILIES = {"Anthropic": "Claude Opus", "OpenAI": "GPT", "Google": "Gemini", "xAI": "Grok"}


def fetch(source: str | None) -> dict[str, object]:
    """The leaderboard as the website serves it, or from a saved copy."""
    if source:
        return json.loads(Path(source).read_text())
    request = urllib.request.Request(URL, headers={"user-agent": "autoresearch-bench-readme"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def ranked(leaderboard: dict[str, object]) -> list[dict[str, object]]:
    """The rows with a rank and a score, in rank order."""
    rows = [
        row for row in leaderboard["rows"] if row["rank"] is not None and row["mean"] is not None
    ]
    return sorted(rows, key=lambda row: row["rank"])


def text(x: float, y: float, words: str, role: str, **attributes: str) -> str:
    extra = "".join(f' {name.replace("_", "-")}="{value}"' for name, value in attributes.items())
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{role}"{extra}>{html.escape(words)}</text>'


def text_width(words: str, weight: int = 400) -> float:
    """Roughly how wide `words` sets at the table's font size, from Helvetica's metrics; bolder
    weights set a little wider."""
    units = sum(
        GLYPH_WIDTHS[ord(character) - 32] if 32 <= ord(character) < 127 else 556
        for character in words
    )
    emboldening = 1 + (weight - 400) / 4000
    return units / 1000 * FONT_SIZE * emboldening


def family(row: dict[str, object]) -> str:
    """The logo family the website gives a model, read from its name and then its provider."""
    name = str(row["modelName"]).strip().lower()
    for candidate in FAMILIES:
        if name == candidate.lower():
            return candidate
    for pattern, matched in FAMILY_PATTERNS:
        if re.search(pattern, name):
            return matched
    return PROVIDER_FAMILIES.get(str(row["provider"]), "GPT")


def logo(row: dict[str, object], index: int, x: float, middle: float) -> str:
    """The model's logo as ModelNameCell draws it: the family's mark in a 16 px box, in its light
    and dark variants where they differ. Ids inside a mark are made unique to the row, so two rows
    with the same mark do not share masks or filters."""
    variants = LOGOS.get(FAMILY_ALIASES.get(family(row), family(row)))
    top = middle - LOGO_SIZE / 2
    if variants is None:
        # The site's fallback mark for a family without a logo: a diamond in the brand colour.
        brand = BRANDS.get(str(row["provider"]), "other")
        size = LOGO_SIZE / 12
        points = " ".join(
            f"{x + px * size:.1f},{top + py * size:.1f}"
            for px, py in ((6, 1.5), (10.5, 6), (6, 10.5), (1.5, 6))
        )
        return f'<polygon points="{points}" class="{brand}"/>'

    light, dark = variants
    marks = []
    for variant, theme in ((light, "day" if dark else "logo"), (dark, "night")):
        if variant is None:
            continue
        prefix = f"r{index}{theme}-"
        variant = re.sub(r'id="([^"]+)"', rf'id="{prefix}\1"', variant)
        variant = re.sub(r"url\(#([^)]+)\)", rf"url(#{prefix}\1)", variant)
        box = (
            f'<svg x="{x:.1f}" y="{top:.1f}" width="{LOGO_SIZE}" height="{LOGO_SIZE}" '
            f'class="{theme}" '
        )
        marks.append(variant.replace("<svg ", box, 1))
    return "".join(marks)


def column_widths(rows: list[dict[str, object]]) -> list[float]:
    """The four columns' widths as the browser's automatic table layout sets them: each column's
    widest content (header with its sort control, or cell) plus padding, then any room left in the
    table shared out in proportion to those widths."""
    header_weight = 600
    rank = max(
        text_width("Rank", header_weight) + SORT_CONTROL,
        *(text_width(str(row["rank"])) for row in rows),
    )
    model = max(
        text_width("Model", header_weight) + SORT_CONTROL,
        *(LOGO_SIZE + LOGO_GAP + text_width(str(row["modelName"]), 500) for row in rows),
    )
    harness = max(
        text_width("Agent harness", header_weight) + SORT_CONTROL,
        *(text_width(str(row["harness"])) for row in rows),
    )
    score = max(
        SCORE_MIN_WIDTH - CELL_X,
        text_width("Score", header_weight) + SORT_CONTROL,
        *(BAR_GAP + len(f"{row['mean']:.2f}") * MONO_ADVANCE * FONT_SIZE for row in rows),
    )
    widths = [CELL_X + rank + CELL_X, model + CELL_X, harness + CELL_X, score + CELL_X]

    total = sum(widths)
    if total < TABLE_WIDTH:
        widths = [width * TABLE_WIDTH / total for width in widths]
    return widths


def figure(rows: list[dict[str, object]]) -> str:
    """The ranking drawn as the website's Rankings table (FleetRankingTable), without its sort
    controls: rank, the model with its logo, the agent harness, and the score as a bar in the
    provider's colour, scaled to the larger of 1 and the top score, with the value beside it."""
    widths = column_widths(rows)
    width = sum(widths)
    rank_x, model_x, harness_x, score_x = (sum(widths[:column]) for column in range(4))
    right = width - CELL_X
    height = HEADER_HEIGHT + ROW_HEIGHT * len(rows) - RULE
    top_score = max(1.0, *(row["mean"] for row in rows))

    header_baseline = BASELINE
    parts = [
        text(rank_x + CELL_X, header_baseline, "Rank", "head", font_weight="600"),
        text(model_x, header_baseline, "Model", "head", font_weight="600"),
        text(harness_x, header_baseline, "Agent harness", "head", font_weight="600"),
        text(right, header_baseline, "Score", "head", font_weight="600", text_anchor="end"),
        f'<rect x="0" y="{HEADER_HEIGHT - RULE}" width="{width:.1f}" height="{RULE}" '
        f'class="rule"/>',
    ]
    for index, row in enumerate(rows):
        row_top = HEADER_HEIGHT + ROW_HEIGHT * index
        middle = row_top + MIDDLE
        baseline = row_top + BASELINE

        parts.append(text(rank_x + CELL_X, baseline, str(row["rank"]), "rank"))
        parts.append(logo(row, index, model_x, middle))
        name_x = model_x + LOGO_SIZE + LOGO_GAP
        parts.append(text(name_x, baseline, str(row["modelName"]), "name", font_weight="500"))
        parts.append(text(harness_x, baseline, str(row["harness"]), "harness"))

        score = f"{row['mean']:.2f}"
        bar_width = right - len(score) * MONO_ADVANCE * FONT_SIZE - BAR_GAP - score_x
        fill = bar_width * min(1.0, max(0.0, row["mean"] / top_score))
        bar_y = middle - BAR_HEIGHT / 2
        brand = BRANDS.get(str(row["provider"]), "other")
        track = (
            f'<rect x="{score_x:.1f}" y="{bar_y:.1f}" width="{bar_width:.1f}" '
            f'height="{BAR_HEIGHT}" class="track"/>'
        )
        bar = (
            f'<rect x="{score_x:.1f}" y="{bar_y:.1f}" width="{fill:.1f}" '
            f'height="{BAR_HEIGHT}" class="{brand}"/>'
        )
        parts += [track, bar]
        parts.append(text(right, baseline, score, "value", font_family=MONO, text_anchor="end"))

        if index < len(rows) - 1:
            rule_y = row_top + ROW_HEIGHT - RULE
            rule = (
                f'<rect x="0" y="{rule_y:.1f}" width="{width:.1f}" height="{RULE}" class="rule"/>'
            )
            parts.append(rule)

    light = "".join(f".{role}{{fill:{color}}}" for role, color in DAY.items())
    dark = "".join(f".{role}{{fill:{color}}}" for role, color in NIGHT.items())
    logo_light = f".logo,.day{{color:{DAY['harness']}}}.night{{display:none}}"
    logo_dark = f".logo{{color:{NIGHT['harness']}}}.day{{display:none}}.night{{display:inline}}"
    style = (
        f"<style>{light}{logo_light}"
        f"@media (prefers-color-scheme: dark){{{dark}{logo_dark}}}</style>"
    )
    body = "".join(parts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.1f} {height:.1f}" '
        f'width="{width:.1f}" height="{height:.1f}" font-family="{SANS}" '
        f'font-size="{FONT_SIZE}">{style}{body}</svg>\n'
    )


def alt_text(rows: list[dict[str, object]]) -> str:
    """The figure's alt text: every row of the ranking, in order."""
    entries = [
        f"{row['rank']}. {row['modelName']} ({row['harness']}) {row['mean']:.2f}" for row in rows
    ]
    return "Leaderboard: " + "; ".join(entries)


def block(rows: list[dict[str, object]]) -> str:
    """What goes between the README's markers: the figure, linked to the website's leaderboard."""
    alt = html.escape(alt_text(rows), quote=True)
    return (
        '<p align="center">\n'
        '  <a href="https://www.autoresearch-bench.com/leaderboard">\n'
        f'    <img alt="{alt}" width="98%" src="assets/leaderboard.svg">\n'
        "  </a>\n"
        "</p>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", help="a saved leaderboard.json instead of the website")
    args = parser.parse_args()

    rows = ranked(fetch(args.source))
    if not rows:
        raise SystemExit("leaderboard.json has no ranked rows; README left as it is")

    readme = README.read_text()
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)
    if not pattern.search(readme):
        raise SystemExit(f"README has no {START} ... {END} block")
    updated = pattern.sub(lambda _: f"{START}\n{block(rows)}\n{END}", readme)

    ASSETS.mkdir(exist_ok=True)
    (ASSETS / "leaderboard.svg").write_text(figure(rows))
    README.write_text(updated)
    print("README leaderboard: " + ("updated" if updated != readme else "unchanged"))


if __name__ == "__main__":
    main()
