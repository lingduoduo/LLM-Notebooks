"""Optional browser acceptance checks; requires Playwright, outside the stdlib suite.

uv run --with playwright python check_visual_report.py out/report.html \
  --browser '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
"""
from __future__ import annotations

import argparse
from pathlib import Path


def check(report: Path, executable: str | None, screenshots: Path) -> None:
    from playwright.sync_api import sync_playwright, expect

    report = report.resolve(strict=True)
    screenshots.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as p:
        launch = {"executable_path": executable} if executable else {}
        browser = p.chromium.launch(headless=True, **launch)
        context = browser.new_context(offline=True)
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(report.as_uri())
        expect(page.get_by_role("heading", level=1)).to_have_text("Where evidence gets through")
        expect(page.get_by_role("table")).to_be_visible()
        comparison = page.get_by_role("region", name="Retrieval mode comparison", exact=False)
        for width, height in ((1440, 1000), (390, 844)):
            page.set_viewport_size({"width": width, "height": height})
            page.goto(report.as_uri())
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
                f"Page overflows at {width}px"
            )
            page.screenshot(path=str(screenshots / f"comparison-{width}.png"))
            comparison.get_by_role("link").first.click()
            assert page.url.endswith("#run-0"), "Run link did not reach its section"
            details = page.locator("details").first
            summary = details.locator("summary")
            summary.focus()
            summary.press("Enter")
            expect(details).to_have_attribute("open", "")
            expect(details.locator(".case")).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
                f"Expanded case overflows at {width}px"
            )
            page.screenshot(path=str(screenshots / f"case-{width}.png"))
            summary.press("Enter")
            expect(details).not_to_have_attribute("open", "")
            page.get_by_role("link", name="Back to comparison").first.click()
            assert page.url.endswith("#comparison"), "Return link did not reach comparison"
        assert not errors, errors
        browser.close()
    print("PASS: offline desktop/mobile layout, run links, keyboard disclosures, and no page errors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Generated HTML report with per-case rows")
    parser.add_argument("--browser", help="Existing Chrome/Chromium executable")
    parser.add_argument("--screenshots", type=Path, help="Screenshot output directory")
    args = parser.parse_args()
    check(args.report, args.browser, args.screenshots or args.report.parent / "browser-check")


if __name__ == "__main__":
    main()
