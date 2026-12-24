import uuid
from pathlib import Path

from playwright.sync_api import sync_playwright


BASE_URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]


def test_complete_browser_workflow():
    email = f"browser-{uuid.uuid4().hex}@example.com"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(accept_downloads=True)
        page = context.new_page()
        console_errors = []
        page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
        page.on("pageerror", lambda error: console_errors.append(str(error)))

        page.goto(BASE_URL, wait_until="networkidle")
        assert page.locator("h1").inner_text() == "Intelligence behind every scan."
        assert page.locator("#metric-accuracy").inner_text() == "96.26%"

        page.goto(f"{BASE_URL}/login.html", wait_until="networkidle")
        page.click("#show-register")
        page.fill("#auth-name", "Browser QA")
        page.fill("#auth-email", email)
        page.fill("#auth-password", "browser-password-123")
        page.click("#auth-submit")
        page.wait_for_url(f"{BASE_URL}/workspace.html")

        page.wait_for_selector(".image-item")
        page.click(".image-item")
        page.wait_for_timeout(400)
        assert page.locator("#viewer-placeholder").evaluate("(el) => getComputedStyle(el).display") == "none"
        image = page.locator("#mri-image")
        assert image.evaluate("(el) => el.complete && el.naturalWidth > 0")

        page.click("#analyze-mri")
        page.wait_for_function(
            "() => ['Flagged', 'Not flagged'].includes(document.querySelector('#finding-status')?.textContent)",
            timeout=120000,
        )
        assert page.locator("[data-mode='heatmap']").is_enabled()
        assert page.locator("[data-mode='side-by-side']").is_enabled()
        assert "Specialist review is recommended" in page.locator(".summary-block").inner_text()
        assert "glioma/test.jpg" not in page.locator(".summary-block").inner_text()

        page.click("[data-mode='heatmap']")
        page.wait_for_timeout(1200)
        assert page.locator("#mri-image").evaluate("(el) => el.complete && el.naturalWidth > 0")

        page.click("[data-mode='side-by-side']")
        page.wait_for_timeout(1200)
        assert page.locator("#side-original").evaluate("(el) => el.complete && el.naturalWidth > 0")
        assert page.locator("#side-heatmap").evaluate("(el) => el.complete && el.naturalWidth > 0")
        assert page.locator("#side-by-side-view").evaluate("(el) => getComputedStyle(el).display") == "grid"

        page.click("#open-review")
        assert page.locator("#review-modal").evaluate("(el) => getComputedStyle(el).display") != "none"
        page.select_option("#human-review-status-select", "accept")
        page.fill("#reviewer-notes", "Browser QA review")
        page.click("#save-review")
        page.wait_for_timeout(300)

        with page.expect_download(timeout=30000) as download_info:
            page.click("#download-current-pdf")
        download = download_info.value
        assert download.suggested_filename.endswith(".pdf")

        page.click('[data-source="upload"]')
        upload = next((ROOT / "data" / "official_dataset" / "Training").rglob("*.jpg"))
        page.set_input_files("#mri-upload", str(upload))
        page.wait_for_timeout(500)
        assert page.locator("#mri-image").evaluate("(el) => el.complete && el.naturalWidth > 0")
        assert page.locator("#viewer-placeholder").evaluate("(el) => getComputedStyle(el).display") == "none"

        page.click('a[href="/audit.html"]')
        page.wait_for_url(f"{BASE_URL}/audit.html")
        assert "Analysis History" in page.locator("h1").inner_text()

        page.click("#logout-cortex")
        page.wait_for_url(f"{BASE_URL}/login.html")
        page.goto(f"{BASE_URL}/workspace.html")
        cookies = context.cookies()
        assert not any(cookie["name"] == "cortex_session" for cookie in cookies), cookies
        protected_status = page.evaluate("() => fetch('/api/reviews').then(response => response.status)")
        assert protected_status == 401

        unexpected_errors = [
            error for error in console_errors
            if "favicon" not in error.lower()
            and "401 (unauthorized)" not in error.lower()
        ]
        assert not unexpected_errors, unexpected_errors
        browser.close()
