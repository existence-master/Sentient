"""A PDF from a web page (#183), printed by the browser already on this computer.

The browser shapes every script and wraps every table, which a small PDF library doesn't. It runs without a window, in a
temporary profile (never the user's or Sentient's own), with scripts off and no network, and closes right after.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

TIMEOUT_S = 60
NO_BROWSER = "Making a PDF needs Microsoft Edge or Google Chrome on this computer, and none was found. Make a Word document instead."
FOOTER = (
    '<div style="width:100%;font-size:8px;color:#7a828e;text-align:center">'
    '<span class="pageNumber"></span> / <span class="totalPages"></span></div>'
)


async def write_pdf(html: str, path: Path, engine: str = "auto") -> None:
    """Print ``html`` to ``path``. Raises ValueError in plain words when it can't."""
    from playwright.async_api import async_playwright

    from sentient.browser.service import EDGE_FLAGS, installed_engines

    engines = installed_engines(engine) or installed_engines("auto")
    if not engines:
        raise ValueError(NO_BROWSER)
    problem = ""
    async with async_playwright() as pw:
        for channel in engines:
            kwargs: dict[str, Any] = {"headless": True, "args": ["--no-first-run", "--no-default-browser-check"], "timeout": 45_000}
            if channel != "chromium":
                kwargs["channel"] = channel
            if channel == "msedge":
                kwargs["args"] += EDGE_FLAGS
            try:
                browser = await pw.chromium.launch(**kwargs)
            except Exception as exc:
                log.warning("pdf: %s couldn't start: %s", channel, exc)
                problem = str(exc).splitlines()[0][:200]
                continue
            try:
                async with asyncio.timeout(TIMEOUT_S):
                    context = await browser.new_context(java_script_enabled=False, offline=True)
                    page = await context.new_page()
                    await context.route("**/*", lambda route: route.abort())  # nothing is fetched, not from this computer either
                    await page.set_content(html, wait_until="load")
                    await page.pdf(
                        path=str(path), format="A4", print_background=True, display_header_footer=True, header_template="<span></span>",
                        footer_template=FOOTER, margin={"top": "18mm", "bottom": "18mm", "left": "17mm", "right": "17mm"},
                    )
            except TimeoutError as exc:
                raise ValueError("Making the PDF took too long.") from exc
            except Exception as exc:
                raise ValueError(f"The PDF couldn't be made: {str(exc).splitlines()[0][:200]}") from exc
            finally:
                await browser.close()
            return
    raise ValueError(f"The browser that makes PDFs couldn't start. {problem}".strip())
