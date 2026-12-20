"""用 Playwright 驱动本机 Edge 给 Streamlit 系统截图（v13 真实推理），再按区块裁切。

输出 results/system/streamlit_home.png / _baseline.png / _improved.png / _metrics.png / _full.png
运行：D:\\anaconda\\envs\\py311\\python.exe tools\\take_screenshots.py
（需要先启动 streamlit run visualization/app.py --server.port 8501）
"""
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(r"D:\PythonProject\CV\lab4")
OUT = ROOT / "results" / "system"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8501"


def box(locator):
    value = locator.first.bounding_box()
    return value


with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1680, "height": 1200}, device_scale_factor=1)
    page.goto(URL, wait_until="domcontentloaded")
    page.wait_for_selector("text=检测结果并排对比", timeout=240000)
    page.wait_for_timeout(4000)

    # Streamlit 的滚动发生在其内部容器上，full_page 截不到，先把视口拉到内容高度
    content_height = page.evaluate(
        """() => {
            const el = document.querySelector('[data-testid="stMain"]') ||
                       document.querySelector('section.main') || document.body;
            return Math.max(el.scrollHeight, document.body.scrollHeight) + 60;
        }"""
    )
    print("content height", content_height)
    page.set_viewport_size({"width": 1680, "height": min(6000, int(content_height))})
    page.wait_for_timeout(3000)

    full_path = OUT / "_full.png"
    page.screenshot(path=str(full_path), full_page=True)
    print("full ok")

    baseline = box(page.locator("h3", has_text="Strong Baseline"))
    improved = box(page.locator("h3", has_text="Improved Model"))
    metrics = box(page.locator("text=多模型指标对比"))
    print("boxes", baseline, improved, metrics)

    image = Image.open(full_path)
    width, height = image.size
    cuts = [
        ("streamlit_home.png", 0, int(baseline["y"]) - 20),
        ("streamlit_baseline.png", int(baseline["y"]) - 30, int(improved["y"]) - 30),
        ("streamlit_improved.png", int(improved["y"]) - 30, int(metrics["y"]) - 30),
        ("streamlit_metrics.png", int(metrics["y"]) - 20, height),
    ]
    for name, top, bottom in cuts:
        top = max(0, top)
        bottom = min(height, max(top + 50, bottom))
        image.crop((0, top, width, bottom)).save(OUT / name)
        print("saved", name, bottom - top)
    browser.close()
