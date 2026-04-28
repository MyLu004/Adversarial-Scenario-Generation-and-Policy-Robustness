# CLAUDE.md — Adversarial Scenario Generation for Autonomous Driving

## Research Objective

Train an RL-based driving policy and an adversarial scenario generator (diffusion + RL) that
learns to produce driving situations which maximally challenge the policy. The end goal is a
closed loop that continuously improves both policy robustness and scenario diversity.

**Paper title:** Adversarial Scenario Generation and Policy Robustness in Autonomous Driving
using Reinforcement Learning and Diffusion Models

---

## System Architecture

The full pipeline has three phases. Phases 1 and 2 are complete; Phase 3 is next.

```
CARLA Simulator
     │
     ▼
[Phase 1 — Data Collection]
  BEV frames + annotations  →  data/{Town}_{Weather}_{seed}/
     │
     ▼
[Phase 2 — Representation Learning]
  Tokenizer  →  SceneAutoencoder  →  EDMDenoiser (diffusion)
  (70 tokens × 13 features)          latent z ∈ R^64
     │
     ▼
[Phase 3 — Adversarial Loop]  ← NOT YET BUILT
  RL Policy (ego agent in CARLA)
       ↕  failure reward signal
  Adversarial Diffusion Generator  →  CARLA scenario injection
```

---

## Project Structure

```
research_XinQin/
├── bev/                    Bird's Eye View renderer (512x512, 0.5m/px)
│   ├── bev_renderer.py     Main BEV class
│   ├── config.py           BEVConfig dataclass
│   ├── geometry.py         Coordinate transforms
│   ├── rasterize_actors.py Draw vehicles/peds on BEV canvas
│   └── rasterize_map.py    Draw road/lane markings
│
├── tokenizer/              Scene → token tensor conversion
│   ├── schema.py           TOKEN_DIM=13, MAX_TOKENS=70, field index constants
│   ├── scene_tokenizer.py  CARLA world → (70,13) tensor + mask
│   └── torch_dataset.py    SceneDataset (loads tokenized .npy files)
│
├── autoencoder/            Phase 2a — scene representation
│   ├── model.py            SceneAutoencoder (Transformer, latent_dim=64)
│   └── train.py            Training loop, saves checkpoints/autoencoder_*.pt
│
├── diffusion/              Phase 2b — latent generative model
│   ├── model.py            EDMDenoiser (ResMLP + EDM preconditioning)
│   ├── train.py            EDM training loop, saves checkpoints/diffusion_*.pt
│   ├── sampler.py          edm_sample() — Heun 2nd-order sampler
│   └── evaluate.py         4 tests: recon MSE, validity %, MMD, token-match MSE
│
├── scripts/
│   ├── collect_bev_dataset.py   Phase 1 data collection (200 frames, sync mode)
│   ├── batch_collect.py         Multi-run batch collection
│   ├── prepare_dataset.py       Tokenize raw data → data/tokenized/
│   ├── extract_latents.py       Encode tokenized scenes → data/latents/{train,val,test}.npy
│   ├── validate_dataset.py      Per-run validation (frames + annotations)
│   ├── validate_quality.py      Token-level quality checks
│   ├── visualize_generated.py   Plot generated vs real scenes
│   └── inject_scenario.py       Phase 3 bridge: decode latents → spawn in CARLA
│
├── data/
│   ├── {Town}_{Weather}_{seed}/  Raw BEV datasets (frames/ + annotations/)
│   ├── tokenized/                Per-run tokens.npy + masks.npy + meta.json
│   ├── latents/                  train.npy, val.npy, test.npy (shape: N×64)
│   ├── stats.json                Per-field mean/std for z-score normalization
│   └── splits.json               Train/val/test run assignments
│
├── checkpoints/
│   ├── autoencoder_best.pt / autoencoder_last.pt
│   └── diffusion_best.pt  / diffusion_last.pt
│
├── figures/                Diagnostic plots (loss curves, PCA, grids)
├── validate_all.sh         Batch validation across all data/ subfolders
└── intersection_ego_test.py  Ego trajectory recording near junction
```

---

## Token Schema

Every scene frame → tensor `(MAX_TOKENS=70, TOKEN_DIM=13)` + boolean mask `(70,)`.

| Slots | Content |
|-------|---------|
| 0 | Ego vehicle (always present) |
| 1–19 | NPC vehicles (sorted by distance to ego) |
| 20–49 | Pedestrians (sorted by distance) |
| 50–69 | Traffic lights (sorted by distance) |

| Index | Name | Notes |
|-------|------|-------|
| 0–1 | x_norm, y_norm | Relative to ego, normalized by MAX_RANGE_M=128m |
| 2–3 | cos_yaw, sin_yaw | Heading |
| 4 | speed_norm | Speed / MAX_SPEED_MPS=30 |
| 5–6 | length_norm, width_norm | Bounding box |
| 7–11 | is_ego, is_vehicle, is_pedestrian, is_light, occluded | Binary flags |
| 12 | light_state | Red=-1, Yellow/Off=0, Green=1 |

Continuous fields (0–6, 12): z-score normalized, MSE loss.
Binary fields (7–11): raw 0/1, BCE loss.

---

## Model Configs (current best checkpoints)

**SceneAutoencoder** (`checkpoints/autoencoder_best.pt`):
- `d_model=32`, `n_heads=4`, `n_enc_layers=2`, `n_dec_layers=2`
- `latent_dim=64`, `dropout=0.25`
- Pre-LN Transformer encoder/decoder, masked mean pool to bottleneck

**EDMDenoiser** (`checkpoints/diffusion_best.pt`):
- `latent_dim=64`, `hidden_dim=256`, `emb_dim=128`
- 5-layer ResMLP with skip connections, AdaScaleShift noise conditioning
- EDM preconditioning (Karras et al. 2022), sigma_data=0.5
- Heun 2nd-order sampler, 20 denoising steps

---

## Evaluation Metrics (Phase 2)

Run `diffusion/evaluate.py` to produce all four metrics:

| Test | Metric | What it measures |
|------|--------|-----------------|
| 1 | Reconstruction MSE | Diffusion can denoise real latents |
| 2 | Validity % | Generated scenes pass physical sanity checks |
| 3 | MMD (RBF kernel) | Generated distribution matches real distribution |
| 4 | Token-match MSE | Generated tokens resemble nearest real scene |

Outputs `data/latents/generated.npy` (200×64) — ready for CARLA injection.

---

## Phase 3 — What Needs to Be Built

These components do not yet exist and are the core research contribution:

1. **RL Driving Policy** — An ego agent that learns to drive in CARLA.
   - Observation: tokenized scene `(70, 13)` or latent `z ∈ R^64`
   - Action: steering, throttle, brake
   - Reward: progress, collision penalty, lane keeping
   - Suggested library: Stable-Baselines3 or custom PPO

2. **Policy-failure reward signal** — A function that measures how badly the policy failed
   in a generated scenario (collisions, near-misses, discomfort). This signal feeds back
   into the adversarial generator.

3. **Adversarial diffusion guidance** — Condition the diffusion sampler to bias toward
   latents z that maximize policy failure. Options:
   - Classifier guidance on a trained failure predictor
   - RL-trained conditioning signal injected via cross-attention or AdaLN
   - Fine-tune diffusion model with policy-failure as reward (RLHF-style)

4. **CARLA scenario injection** — `scripts/inject_scenario.py` (built). Decodes
   latents → token tensors → spawns NPCs, pedestrians, and overrides traffic light
   states in CARLA. Runs ego on autopilot and records collision/proximity outcomes.
   Has `--dry-run` mode for testing without CARLA. The ego autopilot is the placeholder
   for the RL policy (marked with `# TODO Phase 3` comment).

5. **Closed training loop** — Alternate between:
   - Running policy in CARLA scenarios
   - Using failure outcomes to update the adversarial generator
   - Retraining / fine-tuning the policy on hard scenarios

---

## Coding Conventions

- **Python 3.12**, virtual env at `.venv/` — always run scripts as:
  `.venv/Scripts/python.exe <script>`
- **CARLA**: synchronous mode only (`fixed_delta_seconds=0.05`). Always clean up
  actors in `finally` blocks. Preferred vehicle: Tesla Model 3.
- **Imports**: all modules add `REPO_ROOT` to `sys.path` so imports work from any
  working directory. Follow the same pattern in new scripts.
- **Checkpoints**: save both `_best.pt` (lowest val loss) and `_last.pt` (final epoch).
  Checkpoint dict must include `model_state_dict`, `model_cfg`, and training metadata.
- **Field indices**: always use named constants from `tokenizer/schema.py`
  (e.g., `X_NORM`, `IS_EGO`), never raw integers.
- **Loss**: use `masked_scene_loss` from `autoencoder/model.py` for any reconstruction
  loss over scene tokens — it correctly handles padded slots.
- **Gradient clipping**: `clip_grad_norm_(model.parameters(), max_norm=1.0)` in all
  training loops.

---

## Key File Paths

| Path | Purpose |
|------|---------|
| `data/stats.json` | Normalization stats (required by SceneAutoencoder) |
| `data/splits.json` | Train/val/test run assignments |
| `data/tokenized/` | Pre-tokenized scenes per run |
| `data/latents/` | Encoded latent vectors per split |
| `data/latents/generated.npy` | Latest batch of diffusion-generated latents |
| `checkpoints/autoencoder_best.pt` | Best autoencoder for encoding/decoding scenes |
| `checkpoints/diffusion_best.pt` | Best diffusion model for generation |

---

## Running the Pipeline (Phase 1 → 2)

```bash
# 1. Collect data (CARLA must be running)
.venv/Scripts/python.exe scripts/collect_bev_dataset.py

# 2. Validate collected data
bash validate_all.sh

# 3. Tokenize raw data
.venv/Scripts/python.exe scripts/prepare_dataset.py

# 4. Train autoencoder
.venv/Scripts/python.exe autoencoder/train.py

# 5. Extract latents
.venv/Scripts/python.exe scripts/extract_latents.py

# 6. Train diffusion model
.venv/Scripts/python.exe diffusion/train.py

# 7. Evaluate diffusion model
.venv/Scripts/python.exe diffusion/evaluate.py
```
