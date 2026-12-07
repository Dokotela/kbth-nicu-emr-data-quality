"""Generic markdown -> Word-pasteable HTML.

Same table styling as make_html.py (which is known to paste into Word/Google Docs
as a native table). Handles headings, pipe tables, bold, and paragraphs.

Usage: md_to_html.py <src.md> <dst.html> [col widths, e.g. "8%,62%,30%"]

Column widths matter: Word honours <colgroup> on paste, and without them a table
whose cells hold long text collapses into unreadable narrow columns.
"""
import re
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
COLS = sys.argv[3].split(",") if len(sys.argv) > 3 else None

STYLE = ("<style>body{font-family:Calibri,Arial,sans-serif;font-size:10pt}"
         "table{border-collapse:collapse;font-family:Calibri,Arial,sans-serif;"
         "font-size:9.5pt;width:100%;table-layout:fixed}"
         "th,td{border:1px solid #000;padding:4px 6px;text-align:left;"
         "vertical-align:top;word-wrap:break-word}"
         "th{background-color:#e6e6e6}"
         "h1{font-size:13pt}h2{font-size:11.5pt}h3{font-size:11pt}"
         "p{margin:4px 0}blockquote{margin:4px 0 4px 12px;color:#444}</style>")


def inline(s):
    s = s.replace("&", "&amp;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\^([a-z0-9<>−.]+)\^", r"<sup>\1</sup>", s)
    return s


out = ["<!doctype html><meta charset='utf-8'>" + STYLE]
in_tbl = False
ncol = 0

for raw in src.read_text().splitlines():
    s = raw.rstrip()

    if re.match(r"^\|\s*:?-+", s):          # table separator row
        continue

    if s.startswith("|"):
        cells = [c.strip() for c in s.strip().strip("|").split("|")]
        if not in_tbl:
            ncol = len(cells)
            widths = COLS if COLS and len(COLS) == ncol else None
            cg = ("<colgroup>" + "".join(f"<col style='width:{w}'>" for w in widths)
                  + "</colgroup>") if widths else ""
            out.append(f"<table>{cg}<thead><tr>"
                       + "".join(f"<th bgcolor='#e6e6e6'>{inline(c)}</th>" for c in cells)
                       + "</tr></thead><tbody>")
            in_tbl = True
        else:
            if cells[0].startswith("**") and all(c == "" for c in cells[1:]):
                out.append(f"<tr><td colspan='{ncol}'>{inline(cells[0])}</td></tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
        continue

    if in_tbl:
        out.append("</tbody></table>")
        in_tbl = False

    if s.startswith("### "):
        out.append(f"<h3>{inline(s[4:])}</h3>")
    elif s.startswith("## "):
        out.append(f"<h2>{inline(s[3:])}</h2>")
    elif s.startswith("# "):
        out.append(f"<h1>{inline(s[2:])}</h1>")
    elif s.startswith("> "):
        out.append(f"<blockquote>{inline(s[2:])}</blockquote>")
    elif s.startswith("---"):
        out.append("<hr>")
    elif s.strip():
        out.append(f"<p>{inline(s)}</p>")

if in_tbl:
    out.append("</tbody></table>")

dst.write_text("\n".join(out))
print("wrote", dst, dst.stat().st_size, "bytes", flush=True)
