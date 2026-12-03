#!/usr/bin/env python3
"""Build the self-contained 3D demo page (one HTML file, works offline).

Inputs:
  artifacts/demo3d/episodes_L{1..5}.json          replay episodes   (scripts/demo3d/record_episodes.py)
  artifacts/zeroshot_v16/summary_with_baselines.json   results, 300 test episodes per cell
  three.js 0.170.0 (MIT): build/three.module.min.js and examples/jsm/controls/OrbitControls.js from the npm package

    .venv/bin/python scripts/demo3d/build_page.py --three_dir <unpacked npm package dir>
        -> artifacts/demo3d/carry_the_couch_v16_demo.html
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SIZES = [2, 3, 4, 5, 6, 8, 10, 12]
LAYOUTS = [
    {"level": 1, "short": "Open floor", "name": "no obstacles"},
    {"level": 2, "short": "Wall", "name": "divider to go round"},
    {"level": 3, "short": "Corridor", "name": "narrow passage"},
    {"level": 4, "short": "Gate", "name": "0.9 m gate, turn to fit"},
    {"level": 5, "short": "L-corner", "name": "turn the corner"},
]
ABOUT = [
    "<b>What you're seeing.</b> A replay of the real simulation: every robot runs an identical copy of the same "
    "network (v16, trained with MAPPO), sees only its own local view (no robot IDs, no shared plan) and was trained "
    "with teams of 2 only. Larger teams use the same weights, unchanged.",
    "<b>Episodes.</b> For each layout and team size, 100 test episodes were run with checkpoint s0 on test seed 777. "
    "<i>Typical success</i> is the success with the median finishing time; <i>typical failure</i> is the failure with "
    "the median final distance to the goal (unavailable when all 100 succeeded).",
    "<b>Results.</b> Official success = couch within 0.2 m and 8.6° of the goal pose within 25 s (50 s on L2 and L5). "
    "Each cell uses 300 test episodes (3 trained checkpoints × 100), never used for training or model selection. "
    "Baselines: the scripted planner sees the full state; the waypoint version gets hand-placed waypoints round the "
    "obstacles (L2, L4, L5); the heuristic assigns contact spots by robot ID. Random actions score 0% everywhere.",
    "<b>Limits.</b> The simulator is 2D (VMAS physics); the 3D scene is a visual layer, robots are 0.4 m discs shown "
    "facing their direction of travel, and amber rings mark robots touching the couch (geometric check). The couch "
    "is 20 kg at every team size, so larger teams push it harder; with the couch at 10 kg per robot, v16 fails "
    "from about N = 8.",
]


def results():
    src = json.loads((ROOT / "artifacts/zeroshot_v16/summary_with_baselines.json").read_text())["results"]
    out = {}
    for r in src:
        if r["n_agents"] not in SIZES:
            continue
        o = r["official"]
        out.setdefault(r["controller"], {}).setdefault(str(r["level"]), {})[str(r["n_agents"])] = {
            "off": round(o["success"], 4), "lo": round(o["ci95"][0], 4), "hi": round(o["ci95"][1], 4),
            "episodes": o["episodes"], "train": round(r["train"]["success"], 4),
            "per_seed": [round(v, 4) for v in o["per_seed"]]}
    for lv in range(1, 6):          # every v16 cell must exist
        for n in SIZES:
            assert str(n) in out["v16"][str(lv)], (lv, n)
    return out


THREE_CDN = "https://cdn.jsdelivr.net/npm/three@0.170.0/"
# web build: the hosted page may only load scripts inline or from approved CDNs, so three.js comes from jsDelivr
# through an import map, and the replay data sits beside the page as data.json
WEB_SWAPS = [
    ('<script type="application/json" id="demo-data">/*__DATA__*/</script>\n'
     '<script type="text/plain" id="three-src">/*__THREE__*/</script>\n'
     '<script type="text/plain" id="orbit-src">/*__ORBIT__*/</script>\n',
     '<script type="importmap">{"imports":{"three":"' + THREE_CDN + 'build/three.module.min.js",'
     '"three/addons/":"' + THREE_CDN + 'examples/jsm/"}}</script>\n'),
    ("const DATA = JSON.parse(document.getElementById('demo-data').textContent);",
     "const DATA = await fetch('data.json').then(r => { if (!r.ok) throw new Error(`data.json: ${r.status}`); "
     "return r.json(); }).catch(e => { document.getElementById('loading').textContent = "
     "'Could not load the replay data. Please reload the page.'; throw e; });"),
    ("const threeURL = URL.createObjectURL(new Blob([document.getElementById('three-src').textContent], "
     "{ type: 'text/javascript' }));\nconst THREE = await import(threeURL);\n"
     "const orbitSrc = document.getElementById('orbit-src').textContent.replace(/from\\s*['\"]three['\"]/g, "
     "`from '${threeURL}'`);\n"
     "const { OrbitControls } = await import(URL.createObjectURL(new Blob([orbitSrc], { type: 'text/javascript' })));",
     "const THREE = await import('three');\n"
     "const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');"),
]


def build_data():
    episodes = {}
    for lv in range(1, 6):
        e = json.loads((ROOT / f"artifacts/demo3d/episodes_L{lv}.json").read_text())
        episodes[str(lv)] = {"geometry": e["geometry"], "sizes": e["sizes"]}
    data = {"sizes": SIZES, "layouts": LAYOUTS, "results": results(), "episodes": episodes,
            "frame_dt": 0.1, "sim_dt": 0.05, "about": ABOUT}
    return json.dumps(data, separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--three_dir", help="unpacked three@0.170.0 npm package (the 'package' folder); offline build")
    ap.add_argument("--web", action="store_true",
                    help="hosted build: <out_dir>/index.html + data.json, three.js from the jsDelivr CDN")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    payload = build_data()
    html = (HERE / "template.html").read_text()
    if a.web:
        for old, new in WEB_SWAPS:
            assert html.count(old) == 1, old[:60]
            html = html.replace(old, new)
        out = Path(a.out or ROOT / "artifacts/demo3d/web")
        out.mkdir(parents=True, exist_ok=True)
        (out / "index.html").write_text(html)
        (out / "data.json").write_text(payload)
        print(f"wrote {out}/index.html ({len(html) / 1e3:.0f} kB) and data.json ({len(payload) / 1e6:.1f} MB)")
        return
    if not a.three_dir:
        ap.error("--three_dir is required for the offline build")
    a.out = a.out or str(ROOT / "artifacts/demo3d/carry_the_couch_v16_demo.html")
    three = (Path(a.three_dir) / "build/three.module.min.js").read_text()
    orbit = (Path(a.three_dir) / "examples/jsm/controls/OrbitControls.js").read_text()
    for name, s in (("three", three), ("orbit", orbit)):
        assert "</script" not in s.lower(), f"{name} source would close the script tag"
    assert "</script" not in payload.lower()
    for k, v in (("/*__DATA__*/", payload), ("/*__THREE__*/", three), ("/*__ORBIT__*/", orbit)):
        assert html.count(k) == 1, k
        html = html.replace(k, v)
    Path(a.out).write_text(html)
    print(f"wrote {a.out} ({len(html) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
