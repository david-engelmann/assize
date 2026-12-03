"""Render a real terminal run to a static SVG.

Usage, from the repository root:

    python docs/demo/capture.py --out assets/demo.svg --title "TITLE" -- COMMAND [ARGS...]

The script runs COMMAND, takes its standard output exactly as printed, and
writes an SVG that shows the command line and that output. Nothing is typed
in by hand, so re-running the script after a code change refreshes the image.
Output lines longer than --wrap characters (100 by default) are wrapped.
It uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import textwrap
from xml.sax.saxutils import escape

CHAR_W = 7.83
LINE_H = 20
PAD_X = 24
TOP = 64


def render(title: str, command: str, lines: list[str]) -> str:
    width_chars = max([len(command) + 2] + [len(line) for line in lines] + [40])
    width = int(PAD_X * 2 + width_chars * CHAR_W) + 1
    height = TOP + LINE_H * (len(lines) + 1) + 24
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title, {chr(34): "&quot;"})}">',
        "<style>.m{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;"
        "font-size:13px;white-space:pre}.t{font-family:-apple-system,BlinkMacSystemFont,"
        "'Segoe UI',sans-serif;font-size:12px;font-weight:600}</style>",
        f'<rect width="{width}" height="{height}" rx="10" fill="#0B0F17"/>',
        f'<rect width="{width}" height="36" rx="10" fill="#1F2937"/>',
        f'<rect y="26" width="{width}" height="10" fill="#1F2937"/>',
        '<circle cx="20" cy="18" r="6" fill="#EF4444"/>',
        '<circle cx="40" cy="18" r="6" fill="#F59E0B"/>',
        '<circle cx="60" cy="18" r="6" fill="#10B981"/>',
        f'<text x="{width / 2:.0f}" y="22" text-anchor="middle" fill="#94A3B8" class="t">{escape(title)}</text>',
        f'<text x="{PAD_X}" y="{TOP}" fill="#F8FAFC" class="m">'
        f'<tspan fill="#10B981">$ </tspan>{escape(command)}</text>',
    ]
    for i, line in enumerate(lines, start=1):
        y = TOP + LINE_H * i
        out.append(f'<text x="{PAD_X}" y="{y}" fill="#CBD5E1" class="m">{escape(line)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a real terminal run to a static SVG.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--shown-command", help="command text to show, defaults to COMMAND")
    parser.add_argument("--wrap", type=int, default=100, help="wrap output lines longer than this")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        parser.error("COMMAND is required after --")
    done = subprocess.run(cmd, check=True, capture_output=True, text=True)
    lines: list[str] = []
    for line in done.stdout.rstrip("\n").splitlines():
        line = line.rstrip()
        if len(line) <= args.wrap:
            lines.append(line)
        else:
            lines.extend(textwrap.wrap(line, args.wrap, subsequent_indent="  "))
    shown = args.shown_command or shlex.join(cmd)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(render(args.title, shown, lines))
    sys.stdout.write(done.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
