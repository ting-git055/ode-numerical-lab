"""Capture README screenshots and a short demo GIF from a running app.

Start the app first, then run this script in another terminal:

    streamlit run app.py
    python scripts/capture_assets.py

The script needs Selenium 4 and an installed Edge or Chrome browser.  Selenium
Manager resolves the matching driver automatically on first use.
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

from PIL import Image
from selenium import webdriver
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.support.ui import WebDriverWait

VIEWPORT_WIDTH = 1440
VIEWPORT_HEIGHT = 1100
OVERVIEW_HEIGHT = 1220
GIF_WIDTH = 1100
STEP_OPTIONS = (0.00625, 0.0125, 0.025, 0.05, 0.1, 0.125, 0.25)

SCREENSHOTS = {
    "overview": "app-overview.png",
    "error_table": "app-error-table.png",
    "convergence": "app-convergence.png",
}
GIF_FRAMES = (
    ("top", 0.25, 1000),
    ("charts", 0.25, 1000),
    ("charts", 0.125, 1100),
    ("charts", 0.05, 1100),
    ("charts", 0.025, 1100),
    ("charts", 0.0125, 1100),
    ("charts", 0.00625, 1000),
    ("convergence", 0.00625, 1600),
    ("top", 0.00625, 1000),
)


def _make_driver(url: str, browser: str) -> webdriver.Remote:
    options = ChromeOptions() if browser == "chrome" else EdgeOptions()
    for argument in (
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        "--no-first-run",
    ):
        options.add_argument(argument)
    if browser == "chrome":
        driver = webdriver.Chrome(options=options)
    else:
        driver = webdriver.Edge(options=options)
    driver.set_page_load_timeout(60)
    driver.get(url)
    return driver


def _set_viewport(driver: webdriver.Remote, width: int, height: int) -> None:
    driver.execute_cdp_cmd(
        "Emulation.setDeviceMetricsOverride",
        {
            "width": width,
            "height": height,
            "deviceScaleFactor": 1,
            "mobile": False,
        },
    )


def _wait_ready(driver: webdriver.Remote, timeout: float = 90.0) -> None:
    WebDriverWait(driver, timeout).until(
        lambda current: "常微分方程数值解法实验台"
        in current.find_element(By.TAG_NAME, "body").text
        and current.execute_script(
            "return document.querySelectorAll('[data-testid=\"stDataFrame\"]').length"
        )
        >= 1
    )
    WebDriverWait(driver, timeout).until(
        lambda current: current.execute_script(
            "return document.querySelectorAll('[data-testid=\"stException\"]').length"
        )
        == 0
    )
    time.sleep(2.0)


def _scroll_to(driver: webdriver.Remote, y: int) -> None:
    driver.execute_script(
        """
        const main = document.querySelector('[data-testid="stMain"]');
        if (main) main.scrollTo(0, arguments[0]);
        """,
        int(y),
    )
    time.sleep(1.0)


def _heading_document_y(driver: webdriver.Remote, heading: str) -> float | None:
    return driver.execute_script(
        """
        const main = document.querySelector('[data-testid="stMain"]');
        if (!main) return null;
        const heading = [...main.querySelectorAll('h2')]
          .find(element => element.textContent.includes(arguments[0]));
        if (!heading) return null;
        return main.scrollTop + heading.getBoundingClientRect().top;
        """,
        heading,
    )


def _first_chart_document_y(driver: webdriver.Remote) -> float | None:
    return driver.execute_script(
        """
        const main = document.querySelector('[data-testid="stMain"]');
        const chart = main && main.querySelector('[data-testid="stPlotlyChart"]');
        if (!chart) return null;
        return main.scrollTop + chart.getBoundingClientRect().top;
        """
    )


def _slider_value(driver: webdriver.Remote) -> str:
    return driver.find_element(
        By.CSS_SELECTOR, '[data-testid="stSliderThumbValue"]'
    ).text.strip()


def _set_target_step(driver: webdriver.Remote, target: float) -> None:
    """Move the select slider with the keyboard until it shows ``target``."""

    target_text = f"{target:g}"
    for _ in range(12):
        current_text = _slider_value(driver)
        if current_text == target_text:
            break
        current = min(STEP_OPTIONS, key=lambda value: abs(value - float(current_text)))
        target_index = STEP_OPTIONS.index(min(STEP_OPTIONS, key=lambda value: abs(value - target)))
        current_index = STEP_OPTIONS.index(current)
        key = Keys.ARROW_RIGHT if target_index > current_index else Keys.ARROW_LEFT
        slider = driver.find_element(
            By.CSS_SELECTOR, '[data-testid="stSlider"] input[type="range"]'
        )
        driver.execute_script("arguments[0].focus();", slider)
        slider.send_keys(key)
        WebDriverWait(driver, 60).until(
            lambda _, previous=current_text: _slider_value(driver) != previous
        )
        time.sleep(0.35)
    else:
        raise RuntimeError(f"未能把步长滑块调到 {target}（当前显示 {_slider_value(driver)}）。")
    time.sleep(1.3)


def _screenshot(driver: webdriver.Remote) -> bytes:
    return driver.get_screenshot_as_png()


def _capture_screenshots(driver: webdriver.Remote, images_dir: Path) -> None:
    _set_viewport(driver, VIEWPORT_WIDTH, OVERVIEW_HEIGHT)
    _wait_ready(driver)
    _scroll_to(driver, 0)
    time.sleep(0.8)
    (images_dir / SCREENSHOTS["overview"]).write_bytes(_screenshot(driver))

    _set_viewport(driver, VIEWPORT_WIDTH, VIEWPORT_HEIGHT)
    time.sleep(1.0)
    error_y = _heading_document_y(driver, "误差表与逐步明细")
    if error_y is not None:
        _scroll_to(driver, max(0, int(error_y - 86)))
        time.sleep(0.8)
        (images_dir / SCREENSHOTS["error_table"]).write_bytes(_screenshot(driver))

    convergence_y = _heading_document_y(driver, "收敛阶验证")
    if convergence_y is not None:
        _scroll_to(driver, max(0, int(convergence_y - 86)))
        time.sleep(0.8)
        (images_dir / SCREENSHOTS["convergence"]).write_bytes(_screenshot(driver))


def _capture_gif_frames(driver: webdriver.Remote) -> tuple[list[Image.Image], list[int]]:
    _set_viewport(driver, VIEWPORT_WIDTH, VIEWPORT_HEIGHT)
    _wait_ready(driver)
    _scroll_to(driver, 0)
    _set_target_step(driver, 0.25)

    chart_y = _first_chart_document_y(driver)
    chart_scroll = max(0, int((chart_y or 0) - 88))
    convergence_y = _heading_document_y(driver, "收敛阶验证")
    convergence_scroll = max(0, int((convergence_y or 0) - 80))

    frames: list[Image.Image] = []
    durations: list[int] = []
    current_scroll = 0
    for scroll_name, target_step, duration in GIF_FRAMES:
        desired_scroll = {
            "top": 0,
            "charts": chart_scroll,
            "convergence": convergence_scroll,
        }[scroll_name]
        if desired_scroll != current_scroll:
            _scroll_to(driver, desired_scroll)
            current_scroll = desired_scroll
            time.sleep(0.7)
        if _slider_value(driver) != f"{target_step:g}":
            _set_target_step(driver, target_step)
        frames.append(Image.open(io.BytesIO(_screenshot(driver))).convert("RGB"))
        durations.append(duration)

    return frames, durations


def _save_gif(frames: list[Image.Image], durations: list[int], path: Path) -> None:
    resized: list[Image.Image] = []
    for frame in frames:
        height = round(frame.height * GIF_WIDTH / frame.width)
        resized.append(frame.resize((GIF_WIDTH, height), Image.Resampling.LANCZOS))

    # Quantise without a shared palette to keep the GIF reasonably small while
    # preserving the dark hero and the coloured Plotly lines.
    palette_frames = [
        frame.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        for frame in resized
    ]
    palette_frames[0].save(
        path,
        save_all=True,
        append_images=palette_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501", help="运行中的 Streamlit 地址")
    parser.add_argument(
        "--docs-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs"
    )
    parser.add_argument("--browser", choices=("edge", "chrome"), default="edge")
    args = parser.parse_args(argv)

    docs_dir: Path = args.docs_dir
    images_dir = docs_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    driver = _make_driver(args.url, args.browser)
    try:
        _capture_screenshots(driver, images_dir)
    finally:
        driver.quit()

    driver = _make_driver(args.url, args.browser)
    try:
        frames, durations = _capture_gif_frames(driver)
    finally:
        driver.quit()

    gif_path = docs_dir / "demo.gif"
    _save_gif(frames, durations, gif_path)
    print(f"截图已写入：{images_dir}")
    print(f"演示动图已写入：{gif_path}（{sum(durations) / 1000:.1f} 秒，{len(frames)} 帧）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
