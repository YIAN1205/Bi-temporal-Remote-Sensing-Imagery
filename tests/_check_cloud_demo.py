# -*- coding: utf-8 -*-
"""模拟 Streamlit Cloud 环境（无本地完整数据集、无本地完整权重）跑通 app 关键流程。"""
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIM = Path(tempfile.mkdtemp(prefix="lab4_cloud_sim_"))
try:
    for name in ("models", "visualization", "web_demo"):
        shutil.copytree(
            ROOT / name,
            SIM / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for name in ("dataset.py", "evaluate.py"):
        shutil.copy2(ROOT / name, SIM / name)
    (SIM / "results").mkdir()
    shutil.copy2(ROOT / "results" / "predictions_improved_v13.json", SIM / "results")
    (SIM / "checkpoints").mkdir()
    shutil.copy2(ROOT / "checkpoints" / "vocab.json", SIM / "checkpoints")
    shutil.copytree(ROOT / "checkpoints" / "deploy", SIM / "checkpoints" / "deploy")

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(SIM / "visualization" / "app.py"), default_timeout=600)
    at.run()
    if at.exception:
        print("EXC:", at.exception)
    if at.error:
        print("ERR:", [e.value for e in at.error])
    if at.warning:
        print("WARN:", [w.value for w in at.warning])
    assert not at.exception, at.exception

    texts = {t.label: t.value for t in at.sidebar.text_input}
    assert "web_demo" in texts["LEVIR-MCI 数据目录"], texts
    assert "deploy" in texts["Strong Baseline 权重（B1 公平基线）"], texts
    assert "deploy" in texts["Improved 权重（v13）"], texts
    assert any("在线演示子集" in m.value for m in at.info), [m.value for m in at.info]
    subs = [s.value for s in at.subheader]
    assert "输入样本：test_000004.png" in subs, subs
    assert any("Improved Model" in s for s in subs), subs
    assert any("多模型指标对比" in s for s in subs), subs
    print("cloud initial OK | sample:", [s for s in subs if "输入样本" in s])

    flt = [s for s in at.sidebar.selectbox if s.label == "案例筛选"][0]
    flt.set_value("Only Failed Samples").run()
    assert not at.exception, at.exception
    sid = [s for s in at.sidebar.selectbox if s.label == "Sample ID"][0]
    assert len(sid.options) == 12, sid.options
    assert "test_001294.png" in sid.options, sid.options
    sid.set_value("test_001294.png").run()
    assert not at.exception, at.exception
    subs = [s.value for s in at.subheader]
    assert "输入样本：test_001294.png" in subs, subs
    print("cloud failed-case OK | options:", len(sid.options))

    flt = [s for s in at.sidebar.selectbox if s.label == "案例筛选"][0]
    flt.set_value("Only Correct Samples").run()
    assert not at.exception, at.exception
    sid = [s for s in at.sidebar.selectbox if s.label == "Sample ID"][0]
    assert len(sid.options) == 12, sid.options
    print("cloud correct-case OK | options:", len(sid.options))

    split = [s for s in at.sidebar.selectbox if s.label == "数据划分"][0]
    split.set_value("val").run()
    assert not at.exception, at.exception
    warns = [w.value for w in at.warning]
    assert any("只包含 test 划分" in w for w in warns), warns
    print("cloud split hint OK:", warns[-1])
    print("CLOUD DEMO SIMULATION PASS")
finally:
    shutil.rmtree(SIM, ignore_errors=True)
