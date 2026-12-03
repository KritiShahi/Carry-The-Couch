#!/usr/bin/env python3
"""One zero-shot cell for the 3D demo's results panel: v16 (3 checkpoints, one per test seed 777-779, 100 episodes
each) on one layout and team size, 20 kg couch, solid walls, L3 corridor inset, L2/L5 at 1,000 steps.
Same protocol as artifacts/zeroshot_v16/*.json, so the new cells (N = 7, 9, 11, 13-16) line up with the old ones.

    .venv/bin/python scripts/demo3d/eval_cell.py LEVEL N   -> artifacts/zeroshot_v16/v16_L<level>_N<n>.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import torch  # noqa: E402
from baseline_matrix import cell  # noqa: E402
from src.env.wrappers import LONG_ROUTE_MAX_STEPS  # noqa: E402
from src.training.evaluate import policy_act_fn  # noqa: E402
from src.training.train import load_policy  # noqa: E402

torch.set_num_threads(1)
lv, n = int(sys.argv[1]), int(sys.argv[2])
pols = [load_policy(str(ROOT / f"checkpoints/mappo_mix_v16_s{s}/latest.pt")) for s in range(3)]
t = time.time()
r = cell(lambda s: policy_act_fn(pols[s]), lv, n, 100, 20.0, corridor_inset=True,
         env_extra={"solid_walls": True, "max_steps_by_level": LONG_ROUTE_MAX_STEPS})
r.update(controller="v16", level=lv, n_agents=n, couch_mass=20.0, seconds=round(time.time() - t))
out = ROOT / "artifacts/zeroshot_v16"
out.mkdir(parents=True, exist_ok=True)
(out / f"v16_L{lv}_N{n}.json").write_text(json.dumps(r, indent=2))
print(f"v16 L{lv} N{n:2d}: official {r['official']['success']:6.1%} train {r['train']['success']:6.1%} ({r['seconds']}s)",
      flush=True)
