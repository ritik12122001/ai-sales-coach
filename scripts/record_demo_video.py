"""Records an end-to-end live screen demonstration MP4 of the running AI Sales Coach Web UI."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import imageio_ffmpeg
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sales_coach.api.main import app, get_pipeline


CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
DEMO_DIR = PROJECT_ROOT / "demo"


def _run_server(host: str, port: int) -> uvicorn.Server:
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server


def _free_port() -> int:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = DEMO_DIR / "sales_coach_demo.mp4"

    # Preload & reset DB cleanly for deterministic demonstration recording
    pipe = get_pipeline()
    db_file = Path(pipe.settings.db_path)
    if db_file.exists():
        db_file.unlink()
    pipe.store._init_schema()
    pipe.store.ensure_simulated_baseline("REP-101", "Rahul Verma")

    host = "127.0.0.1"
    port = _free_port()
    server = _run_server(host, port)

    # Wait for server readiness
    import httpx

    for _ in range(40):
        try:
            r = httpx.get(f"http://{host}:{port}/api/health", timeout=2.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.25)

    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as tmp:
        rec_dir = Path(tmp)
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME_PATH, headless=True)
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                record_video_dir=str(rec_dir),
                record_video_size={"width": 1440, "height": 900},
            )
            page = context.new_page()
            page.goto(f"http://{host}:{port}/", wait_until="networkidle")
            page.wait_for_timeout(1500)

            # 1. Upload visit_01_strong_pharma_en.wav and run live end-to-end analysis
            page.set_input_files(
                "#audioUpload",
                str(PROJECT_ROOT / "data" / "sample_audio" / "visit_01_strong_pharma_en.wav"),
            )
            page.wait_for_timeout(1200)
            page.click("#analyzeBtn")

            # Wait for real pipeline completion
            page.wait_for_selector("#reportPanel:not(.hidden)", timeout=120000)
            page.wait_for_timeout(2500)

            # 2. Scroll through OBSERVE (audio text) and REPORT
            page.locator("#transcriptWrap").scroll_into_view_if_needed()
            page.wait_for_timeout(1800)

            page.locator("#step-2").scroll_into_view_if_needed()
            page.wait_for_timeout(2200)

            # Click an evidence chip in REPORT to show transcript jump
            ev_btn = page.locator("#questionsReportList .ev-chip").first
            if ev_btn.count() > 0:
                ev_btn.click()
                page.wait_for_timeout(2000)

            video_path = page.video.path()
            context.close()
            browser.close()

        server.should_exit = True

        # Transcode Playwright WebM -> clean H.264 MP4
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            check=True,
        )
        print(f"Generated live demonstration MP4: {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
