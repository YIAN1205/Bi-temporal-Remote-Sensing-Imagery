# -*- coding: utf-8 -*-
"""用 Streamlit AppTest 复核课程要求的 7 步现场演示流程是否都能在 app 中完成。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

APP = str(ROOT / "visualization" / "app.py")


def find(el_list, key):
    return [el for el in el_list if el.key == key] or [
        el for el in el_list if key in getattr(el, "label", "")
    ]


def subheads(at):
    return [s.value for s in at.subheader]


def main():
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    assert not at.exception, at.exception
    print("step1-2 initial OK | subheaders:", subheads(at)[:3])

    # 步骤 3-4：只运行 Baseline（B1）
    ms = at.sidebar.multiselect[0]
    ms.set_value(["strong_baseline"]).run()
    assert not at.exception, at.exception
    assert any("Strong Baseline" in s for s in subheads(at)), subheads(at)
    assert not any("Improved" in s for s in subheads(at)), subheads(at)
    captions = [c.value for c in at.markdown if "Predicted Caption" in c.value]
    print("step3-4 baseline only OK | captions:", len(captions))

    # 步骤 5-6：切回 Improved 并排比较
    at.sidebar.multiselect[0].set_value(["strong_baseline", "improved"]).run()
    assert not at.exception, at.exception
    assert any("Improved Model" in s for s in subheads(at))
    assert any("多模型指标对比" in s for s in subheads(at))
    assert len(at.dataframe) >= 1
    print("step5-6 improved compare OK | tables:", len(at.dataframe))

    # 步骤 7：失败案例（Only Failed Samples → test_001294）
    flt = [s for s in at.sidebar.selectbox if s.label == "案例筛选"][0]
    flt.set_value("Only Failed Samples").run()
    assert not at.exception, at.exception
    sid = [s for s in at.sidebar.selectbox if s.label == "Sample ID"][0]
    opts = sid.options
    assert "test_001294.png" in opts, "失败样本不在筛选列表"
    print("step7 failed filter OK | options:", len(opts))
    [s for s in at.sidebar.selectbox if s.label == "Sample ID"][0].set_value(
        "test_001294.png"
    ).run()
    assert not at.exception, at.exception
    print("step7 failed sample shown OK | subheaders:", [s for s in subheads(at) if "输入样本" in s])
    print("ALL 7 STEPS PASS")


if __name__ == "__main__":
    main()
