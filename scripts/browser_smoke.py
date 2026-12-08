"""Chromium end-to-end check against an isolated running procedural demonstration."""

import argparse
import json
import os
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--base", default="http://localhost:3000")
parser.add_argument("--chromium", default=os.environ.get("CHROMIUM_EXECUTABLE"))
arguments = parser.parse_args()
base = arguments.base.rstrip("/")
fixture = Path(__file__).resolve().parents[1] / "web/public/procedural-sample.wav"

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=arguments.chromium, args=["--disable-dev-shm-usage"])
    context = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
    page = context.new_page()
    exceptions: list[str] = []
    page.on("pageerror", lambda error: exceptions.append(str(error)))
    page.goto(base)
    expect(page.get_by_role("heading", name="Analyze acoustic signals associated with synthetic speech.")).to_be_visible()
    page.keyboard.press("Tab")
    expect(page.get_by_role("link", name="Skip to content")).to_be_focused()
    page.get_by_role("button", name="Use light theme").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "light")
    page.get_by_role("link", name="Analyze sample").click()
    expect(page.get_by_role("group", name="Models to run")).to_be_visible()
    expect(page.get_by_text("procedural-sample.wav", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Run analysis")).to_be_disabled()
    page.get_by_role("checkbox", name=re.compile("I have the right")).check()
    page.get_by_role("checkbox", name=re.compile("I understand")).check()
    page.get_by_role("checkbox", name=re.compile("occlusion")).check()
    page.get_by_label("Keep the audio for").select_option("1")
    with page.expect_response(lambda res: res.url.endswith("/api/v1/analysis/run") and res.request.method == "POST") as submitted:
        page.get_by_role("button", name="Run analysis").click()
    response = submitted.value
    assert response.ok, response.status
    analysis_id = response.json()["id"]
    analysis_url = f"{base}/analysis/{analysis_id}"
    expect(page.get_by_role("heading", name="Overall estimate")).to_be_visible(timeout=45_000)
    expect(page.get_by_text("Domain check unavailable", exact=True)).to_be_visible()
    expect(page.get_by_role("img", name="segment score timeline")).to_be_visible()
    playback = page.get_by_role("button", name="Play", exact=True)
    expect(playback).to_be_enabled(timeout=10_000)
    playback.click()
    page.get_by_role("combobox", name="Visualizer model").select_option("cnn_logmel")
    expect(page.get_by_role("img", name="segment score timeline")).to_be_visible()
    with page.expect_download() as exported:
        page.get_by_role("button", name="Export JSON").click()
    report = json.loads(Path(exported.value.path()).read_text())
    assert report["scope"] == "demo" and len(report["model_assessments"]) == 3
    assert report["report_version"] == "1" and "audio_id" not in report
    page.get_by_role("link", name="Robustness lab").click()
    page.get_by_label("Transform", exact=True).select_option("mp3")
    page.get_by_label("Parameter").select_option("32kbps")
    page.get_by_role("button", name="Re-run with transform").click()
    expect(page.get_by_role("heading", name="Comparisons")).to_be_visible(timeout=45_000)
    with page.expect_download() as robust_report:
        page.get_by_role("button", name="Export comparisons").click()
    comparison = json.loads(Path(robust_report.value.path()).read_text())["comparisons"][0]
    assert comparison["param"] == "32kbps" and comparison["after"]["model_version"]
    page.get_by_role("link", name="Workspace", exact=True).click()
    expect(page.get_by_role("cell", name="Complete", exact=True)).to_be_visible()
    page.locator("tbody").get_by_role("link").click()
    expect(page).to_have_url(analysis_url)
    expect(page.get_by_role("heading", name="Forensic visualizer")).to_be_visible()
    expect(page.get_by_text(re.compile("The server does not send audio back"))).to_be_hidden()
    page.reload()
    expect(page.get_by_text(re.compile("The server does not send audio back"))).to_be_visible()
    expect(page.get_by_role("button", name="Use dark theme")).to_be_visible()
    print("PASS Chromium sample, consent, waveform, model switching, calibrated result, JSON export, robustness, history, reload and theme")

    other = browser.new_context(viewport={"width": 390, "height": 844})
    mobile = other.new_page()
    mobile.goto(analysis_url)
    expect(mobile.get_by_role("alert").filter(has_text="Start a browser session")).to_be_visible()
    mobile.get_by_role("link", name="New analysis").first.click()
    mobile.locator("input[type=file]").set_input_files(fixture)
    expect(mobile.get_by_text("procedural-sample.wav", exact=True)).to_be_visible()
    assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    mobile.get_by_role("checkbox", name=re.compile("I have the right")).check()
    mobile.get_by_role("checkbox", name=re.compile("I understand")).check()
    mobile.get_by_role("button", name="Run analysis").click()
    expect(mobile.get_by_text("Audio deleted from the server.")).to_be_visible(timeout=45_000)
    assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    private_status = mobile.evaluate("async (path) => (await fetch(path)).status", f"/api/v1/analysis/{analysis_id}")
    assert private_status == 404, private_status
    other.close()

    page.get_by_role("button", name="Delete my audio now").click()
    expect(page.get_by_text("Audio deleted from the server.")).to_be_visible()
    expect(page.get_by_role("link", name="Robustness lab")).to_have_count(0)
    page.get_by_role("button", name="Remove analysis").click()
    page.get_by_role("button", name="Delete result").click()
    expect(page.get_by_text(re.compile("No analyses on this page"))).to_be_visible()
    page.get_by_role("link", name="Manage privacy", exact=False).click()
    expect(page).to_have_url(f"{base}/settings/privacy")
    page.get_by_role("button", name="End session").click()
    page.get_by_role("button", name="Delete session data").click()
    expect(page.get_by_text(re.compile("Session ended"))).to_be_visible()
    assert not exceptions, exceptions
    print("PASS Chromium narrow screen, two-session isolation, zero-retention deletion, result deletion and session revocation")
