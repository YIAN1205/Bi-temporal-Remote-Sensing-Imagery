# -*- coding: utf-8 -*-
"""本地字宽自检：测量 SVG 文字实际右边界是否越过所属 data-pptx-bounds 或页面安全边距。"""
import sys
import glob
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import ImageFont

SVG = "{http://www.w3.org/2000/svg}"
FONTS = {
    ("sans", False): ("C:/Windows/Fonts/msyh.ttc", None),
    ("sans", True): ("C:/Windows/Fonts/msyhbd.ttc", None),
    ("serif", False): ("C:/Windows/Fonts/NotoSerifSC-VF.ttf", 400),
    ("serif", True): ("C:/Windows/Fonts/NotoSerifSC-VF.ttf", 700),
}
_cache = {}


def font_for(family, weight, size):
    serif = "Serif" in family or "Noto Serif" in family
    bold = str(weight) in ("bold", "700", "600")
    key = ("serif" if serif else "sans", bold, float(size))
    if key not in _cache:
        path, wght = FONTS[key[0], key[1]]
        f = ImageFont.truetype(path, size=int(round(float(size))))
        if wght:
            try:
                f.set_variation_by_axes([wght])
            except Exception:
                pass
        _cache[key] = f
    return _cache[key]


def width_of(s, family, weight, size, ls=0.0):
    if not s:
        return 0.0
    return font_for(family, weight, size).getlength(s) + ls * max(0, len(s) - 1)


def lines_of(text_el, family, weight, size, ls):
    """返回 [(str, fill)]，按 <tspan x/dy> 拆行。"""
    lines, cur = [], []

    def push():
        if cur:
            lines.append(list(cur))
            cur.clear()

    if text_el.text:
        cur.append(text_el.text)
    for ch in text_el:
        if ch.tag != SVG + "tspan":
            continue
        own_x = "x" in ch.attrib or "dy" in ch.attrib
        if own_x:
            push()
        if ch.text:
            cur.append(ch.text)
        if own_x and ch.tail:
            push()
            cur.append(ch.tail)
        elif ch.tail:
            cur.append(ch.tail)
    push()
    return ["".join(parts) for parts in lines]


def check(path, page_w=1280, page_h=720, margin_l=64, margin_r=1216):
    tree = ET.parse(path)
    root = tree.getroot()

    def walk(el, bounds, gid):
        problems = []
        for ch in el:
            if ch.tag == SVG + "g":
                b = ch.attrib.get("data-pptx-bounds")
                nb = [float(v) for v in b.split()] if b else bounds
                problems += walk(ch, nb, ch.attrib.get("id", gid))
            elif ch.tag == SVG + "text":
                size = float(ch.attrib.get("font-size", "16"))
                fam = ch.attrib.get("font-family") or "Microsoft YaHei"
                weight = ch.attrib.get("font-weight", "normal")
                anchor = ch.attrib.get("text-anchor", "start")
                ls = float(ch.attrib.get("letter-spacing", "0"))
                x0 = float(ch.attrib.get("x", "0"))
                for s in lines_of(ch, fam, weight, size, ls):
                    w = width_of(s, fam, weight, size, ls)
                    x = x0 - w if anchor == "end" else x0
                    left, right = x, x + w
                    if bounds:
                        bx, by, bw, bh = bounds
                        over = right - (bx + bw)
                        if over > 2:
                            problems.append(
                                f"    R+{over:6.1f} | g={gid:<20} size={size:<5} right={right:7.1f} bound={bx + bw:<6.0f} | {s[:40]}"
                            )
                    else:
                        if right > margin_r + 2 or left < margin_l - 2:
                            problems.append(
                                f"    MARGIN | g={gid:<18} size={size:<5} x={left:.1f}-{right:.1f} | {s[:40]}"
                            )
        return problems

    return walk(root, None, "root")


def main():
    root = Path(__file__).resolve().parent.parent.parent
    target = sys.argv[1] if len(sys.argv) > 1 else str(root / "projects/levir_mci_editorial_ppt169_20261217/svg_output")
    files = sorted(glob.glob(str(Path(target) / "*.svg")))
    total = 0
    for f in files:
        probs = check(f)
        total += len(probs)
        print(f"== {Path(f).name}: {len(probs)}")
        for p in probs:
            print(p)
    print("TOTAL", total)


if __name__ == "__main__":
    main()
