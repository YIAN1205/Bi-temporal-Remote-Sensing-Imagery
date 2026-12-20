# -*- coding: utf-8 -*-
"""用便携包自带 Python 跑 7 步流程（离线）：验证 U 盘包可独立真实推理。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = ROOT / "portable_demo"
os.environ["LEVIR_MCI_ROOT"] = str(PORT / "LEVIR-MCI-dataset")
os.environ["TORCH_HOME"] = str(PORT / "torch_home")
(PORT / "tmp").mkdir(exist_ok=True)
os.environ["TEMP"] = os.environ["TMP"] = str(PORT / "tmp")
# 故意指向不可用代理，证明全程离线、不会去下载 ResNet34 权重
os.environ["http_proxy"] = "http://127.0.0.1:9"
os.environ["https_proxy"] = "http://127.0.0.1:9"
os.environ["HTTP_PROXY"] = "http://127.0.0.1:9"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:9"

import tempfile
tempfile.tempdir = str(PORT / "tmp")

from streamlit.testing.v1 import AppTest

APP = str(PORT / "app" / "visualization" / "app.py")


def subheads(at):
    return [s.value for s in at.subheader]


def main():
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    assert not at.exception, at.exception
    print("step1-2 initial OK | subheaders:", subheads(at)[:3])

    at.sidebar.multiselect[0].set_value(["strong_baseline"]).run()
    assert not at.exception, at.exception
    assert any("Strong Baseline" in s for s in subheads(at)), subheads(at)
    assert not any("Improved" in s for s in subheads(at)), subheads(at)
    print("step3-4 baseline only OK")

    at.sidebar.multiselect[0].set_value(["strong_baseline", "improved"]).run()
    assert not at.exception, at.exception
    assert any("Improved Model" in s for s in subheads(at))
    assert any("多模型指标对比" in s for s in subheads(at))
    assert len(at.dataframe) >= 1
    print("step5-6 improved compare OK | tables:", len(at.dataframe))

    flt = [s for s in at.sidebar.selectbox if s.label == "案例筛选"][0]
    flt.set_value("Only Failed Samples").run()
    assert not at.exception, at.exception
    sid = [s for s in at.sidebar.selectbox if s.label == "Sample ID"][0]
    assert "test_001294.png" in sid.options
    print("step7 failed filter OK | options:", len(sid.options))
    [s for s in at.sidebar.selectbox if s.label == "Sample ID"][0].set_value(
        "test_001294.png"
    ).run()
    assert not at.exception, at.exception
    print("step7 failed sample shown OK | subheaders:", [s for s in subheads(at) if "输入样本" in s])
    print("PORTABLE ALL 7 STEPS PASS (offline)")


if __name__ == "__main__":
    sys.exit(main())
