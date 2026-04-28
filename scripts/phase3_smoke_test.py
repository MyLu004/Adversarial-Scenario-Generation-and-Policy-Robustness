"""
scripts/phase3_smoke_test.py
-----------------------------
Verifies the full Phase 3 pipeline without CARLA (dry-run mode).
Prints PASS/FAIL for each test. Exits 0 if all pass, 1 if any fail.

Usage:
    .venv/Scripts/python.exe scripts/phase3_smoke_test.py
"""

import sys
import subprocess
import traceback
import numpy as np
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

PYTHON = str(REPO_ROOT / ".venv" / "Scripts" / "python.exe")

results = []


def test(name: str):
    def decorator(fn):
        try:
            fn()
            print(f"  PASS  {name}")
            results.append(True)
        except Exception:
            print(f"  FAIL  {name}")
            traceback.print_exc()
            results.append(False)
    return decorator


# ─────────────────────────────────────────────────────────────────────────────
print("\n── Phase 3 Smoke Tests ─────────────────────────────────────────────────")
# ─────────────────────────────────────────────────────────────────────────────

@test("1. Import rl/env.py, rl/policy.py, rl/failure_reward.py (no CARLA)")
def _():
    # These imports must NOT pull in carla at module level
    import importlib, types
    # Patch 'carla' with a stub so imports don't fail without CARLA installed
    if "carla" not in sys.modules:
        stub = types.ModuleType("carla")
        sys.modules["carla"] = stub
    from rl.policy        import DrivePolicy
    from rl.failure_reward import failure_score, collect_episode_trajectories
    # env.py imports gymnasium — only check it parses without error
    import ast
    ast.parse((REPO_ROOT / "rl" / "env.py").read_text())


@test("2. DrivePolicy forward pass — correct output shapes")
def _():
    import torch
    from rl.policy import DrivePolicy
    policy  = DrivePolicy()
    obs     = torch.randn(4, 910)
    action, log_p, value = policy.act(obs)
    assert action.shape == (4, 3),  f"action shape {action.shape}"
    assert log_p.shape  == (4,),    f"log_p shape {log_p.shape}"
    assert value.shape  == (4,),    f"value shape {value.shape}"
    log_p2, ent, val2 = policy.evaluate(obs, action)
    assert log_p2.shape == (4,)
    assert ent.shape    == (4,)
    assert val2.shape   == (4,)


@test("3. Load autoencoder_best.pt and decode 3 latents from generated.npy")
def _():
    import torch, types
    if "carla" not in sys.modules:
        sys.modules["carla"] = types.ModuleType("carla")

    from scripts.inject_scenario import load_autoencoder, decode_tokens_to_scene
    from autoencoder.model import CONTINUOUS_FIELDS, BINARY_FIELDS

    device = torch.device("cpu")
    ae     = load_autoencoder(device)

    latents = np.load(str(REPO_ROOT / "data" / "latents" / "generated.npy"))
    z = torch.from_numpy(latents[:3].astype(np.float32))
    with torch.no_grad():
        raw      = ae.decode(z)
        tok_out  = raw.clone()
        cont     = torch.tensor(CONTINUOUS_FIELDS)
        b_idx    = torch.tensor(BINARY_FIELDS)
        tok_out[:, :, cont]  = ae.denormalise(raw)[:, :, cont]
        tok_out[:, :, b_idx] = torch.sigmoid(raw[:, :, b_idx])
    toks = tok_out.numpy()
    for i in range(3):
        scene = decode_tokens_to_scene(toks[i])
        assert "vehicles" in scene and "pedestrians" in scene


@test("4. failure_reward.failure_score() on dummy trajectory")
def _():
    from rl.failure_reward import failure_score
    traj = {
        "collision": True,
        "min_npc_distance": 3.5,
        "ego_positions": [[float(t), 0.0] for t in range(50)],
        "ticks_completed": 50,
    }
    s = failure_score(traj)
    assert 0.0 <= s <= 1.0, f"score {s} out of range"
    # Collision should push score well above 0
    assert s > 0.4, f"expected score > 0.4 for collision, got {s}"


@test("5. FailurePredictor forward pass on dummy z (shape 64,)")
def _():
    import torch
    from adversarial.failure_predictor import FailurePredictor
    model = FailurePredictor()
    model.eval()
    z     = torch.randn(8, 64)
    out   = model(z)
    assert out.shape == (8,), f"expected (8,), got {out.shape}"
    assert (out >= 0).all() and (out <= 1).all(), "output not in [0,1]"


@test("6. adversarial_loop.py --dry-run --iterations 1 --n-scenes 5 exits 0")
def _():
    cmd = [
        PYTHON,
        str(REPO_ROOT / "scripts" / "adversarial_loop.py"),
        "--dry-run",
        "--iterations", "1",
        "--n-scenes",   "5",
    ]
    result = subprocess.run(cmd, timeout=120, capture_output=False)
    assert result.returncode == 0, f"exit code {result.returncode}"


# ─────────────────────────────────────────────────────────────────────────────
passed = sum(results)
total  = len(results)
print(f"\n{'─'*60}")
print(f"  {passed}/{total} tests passed")
print(f"{'─'*60}\n")
sys.exit(0 if all(results) else 1)
