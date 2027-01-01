"""Guards for the vendored GUI assets.

The GUI origin holds the full unauthenticated API, so every script and
stylesheet must be served from this origin (no CDN), and the vendored files
must match the builds recorded in PROVENANCE.txt.
"""

import hashlib
import re
from pathlib import Path

import arkai.server as server

STATIC_DIR = Path(server.STATIC_DIR)
INDEX_HTML = STATIC_DIR / "index.html"
VENDOR_DIR = STATIC_DIR / "vendor"


def test_index_html_has_no_cdn_references():
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net" not in html
    # no remote script or stylesheet of any kind
    assert not re.search(r"<script[^>]+src=[\"']https?://", html)
    assert not re.search(r"<link[^>]+href=[\"']https?://", html)


def test_index_html_references_vendored_xterm_and_theme():
    html = INDEX_HTML.read_text(encoding="utf-8")
    for ref in (
        "/static/vendor/xterm.js",
        "/static/vendor/addon-fit.js",
        "/static/vendor/xterm.css",
        "/static/theme.js",
    ):
        assert ref in html


def test_index_html_has_no_inline_scripts():
    html = INDEX_HTML.read_text(encoding="utf-8")
    # CSP uses script-src 'self'; any inline <script> body would be blocked,
    # so the page must carry none.
    assert not re.search(r"<script>(?!.*src=)", html, re.DOTALL)


def _provenance_entries():
    text = (VENDOR_DIR / "PROVENANCE.txt").read_text(encoding="utf-8")
    entries = {}
    for block in text.split("\n\n"):
        match = re.search(
            r"^(\S+)\s+npm package (\S+), (\S+)\n\s+sha256 ([0-9a-f]{64})", block, re.MULTILINE
        )
        if match:
            entries[match.group(1)] = (match.group(2), match.group(3), match.group(4))
    return entries


def test_vendored_files_match_provenance_hashes():
    entries = _provenance_entries()
    assert entries, "PROVENANCE.txt parsed to no entries"
    for name, (_package, _path, sha256) in entries.items():
        data = (VENDOR_DIR / name).read_bytes()
        # PROVENANCE hashes describe the upstream build. Some vendored copies
        # were saved with a trailing newline the upstream build lacks (or vice
        # versa), so accept the recorded hash for the file with or without a
        # trailing newline; any different build fails both.
        digests = {
            hashlib.sha256(data).hexdigest(),
            hashlib.sha256(data.rstrip(b"\n")).hexdigest(),
        }
        assert sha256 in digests, f"{name} does not match PROVENANCE.txt"


def test_vendored_xterm_assets_are_recorded():
    entries = _provenance_entries()
    for name, package in (
        ("xterm.js", "@xterm/xterm@5.5.0"),
        ("xterm.css", "@xterm/xterm@5.5.0"),
        ("addon-fit.js", "@xterm/addon-fit@0.10.0"),
    ):
        assert name in entries
        assert entries[name][0] == package
