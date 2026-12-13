"""Build report.pdf from report.md (edit the Markdown, then run this script).

  python report/build_report.py

Needs markdown-it-py (installed with the requirements) and Google Chrome or
Microsoft Edge for the HTML → PDF step.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: 'Segoe UI', Calibri, Arial, sans-serif; font-size: 10.2pt; line-height: 1.42; color: #1d1d1d; }
h1 { font-size: 19pt; margin: 0 0 4px; color: #16365c; }
h2 { font-size: 13pt; color: #16365c; border-bottom: 1px solid #c8d3e0; padding-bottom: 2px; margin-top: 18px; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #c9ced6; padding: 3px 6px; vertical-align: top; }
th { background: #eef2f7; text-align: left; }
td:not(:first-child) { text-align: left; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f3f4f6; padding: 0 2px; }
pre { page-break-inside: avoid; background: #f6f7f9; border: 1px solid #e1e4e8; padding: 6px 8px; white-space: pre-wrap; word-break: break-word; font-size: 8.2pt; }
blockquote { border-left: 3px solid #9cb3d1; margin: 6px 0; padding: 2px 10px; background: #f7f9fc; }
img { max-width: 100%; display: block; margin: 6px auto; }
hr { border: none; border-top: 1px solid #c8d3e0; }
"""


def find_browser() -> str | None:
    for candidate in [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]:
        if Path(candidate).exists():
            return candidate
    return shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("msedge")


def main():
    md = (HERE / "report.md").read_text(encoding="utf-8")
    html_body = MarkdownIt("commonmark").enable("table").render(md)
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Text-to-SQL Agent — Final Report</title><style>{CSS}</style></head><body>{html_body}</body></html>"
    html_path = HERE / "report.html"
    html_path.write_text(html, encoding="utf-8")
    browser = find_browser()
    if not browser:
        sys.exit("Chrome/Edge not found: open report/report.html and print it to PDF.")
    pdf_path = HERE / "report.pdf"
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True, capture_output=True)
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
