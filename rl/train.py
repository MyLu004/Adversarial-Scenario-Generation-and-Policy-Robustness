"""
rl/train.py
-----------
PPO training loop for the CARLA driving policy.

Usage:
    .venv/Scripts/python.exe rl/train.py --total-steps 500000 --map Town03
"""

import sys
import csv
import argparse
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from rl.policy import DrivePolicy
from rl.env    import CARLADriveEnv

CKPT_DIR = REPO_ROOT / "checkpoints"
LOG_CSV  = REPO_ROOT / "data" / "rl_train_log.csv"


# ─────────────────────────────────────────────────────────────────────────────
#  Rollout buffer
# ─────────────────────────────────────────────────────────────────────────────

class RolloutBuffer:
    def __init__(self, n_steps: int, obs_dim: int, act_dim: int, device: torch.device):
        self.device  = device
        self.n_steps = n_steps
        self.obs     = torch.zeros(n_steps, obs_dim, device=device)
        self.actions = torch.zeros(n_steps, act_dim, device=device)
        self.rewards = torch.zeros(n_steps,           device=device)
        self.dones   = torch.zeros(n_steps,           device=device)
        self.log_ps  = torch.zeros(n_steps,           device=device)
        self.values  = torch.zeros(n_steps,           device=device)
        self.ptr     = 0

    def add(self, obs, action, reward, done, log_p, value):
        i = self.ptr
        self.obs[i]     = torch.as_tensor(obs,    dtype=torch.float32, device=self.device)
        self.actions[i] = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        self.rewards[i] = reward
        self.dones[i]   = float(done)
        self.log_ps[i]  = log_p
        self.values[i]  = value
        self.ptr += 1

    def full(self) -> bool:
        return self.ptr >= self.n_steps

    def reset(self):
        self.ptr = 0

    def compute_gae(self, last_value: float, gamma: float, gae_lambda: float):
        """Compute GAE advantages and lambda-returns in place."""
        advantages = torch.zeros_like(self.rewards)
        gae        = 0.0
        last_v     = last_value
        for t in reversed(range(self.n_steps)):
            non_term = 1.0 - self.dones[t]
            delta    = self.rewards[t] + gamma * last_v * non_term - self.values[t]
            gae      = delta + gamma * gae_lambda * non_term * gae
            advantages[t] = gae
            last_v        = float(self.values[t])
        self.advantages = advantages
        self.returns    = advantages + self.values


# ─────────────────────────────────────────────────────────────────────────────
#  Single PPO update (reusable by adversarial_loop.py)
# ─────────────────────────────────────────────────────────────────────────────

def run_ppo_update(
    policy:        DrivePolicy,
    optimizer:     torch.optim.Optimizer,
    buffer:        RolloutBuffer,
    n_epochs:      int   = 10,
    batch_size:    int   = 64,
    clip_eps:      float = 0.2,
    vf_coef:       float = 0.5,
    ent_coef:      float = 0.01,
    max_grad_norm: float = 1.0,
) -> dict:
    """Run n_epochs of PPO mini-batch updates. Returns dict of mean losses."""
    adv  = buffer.advantages
    adv  = (adv - adv.mean()) / (adv.std() + 1e-8)
    rets = buffer.returns

    obs     = buffer.obs
    acts    = buffer.actions
    old_lps = buffer.log_ps.detach()

    n       = buffer.n_steps
    indices = torch.arange(n, device=buffer.device)

    total_ploss = total_vloss = total_ent = 0.0
    updates = 0

    for _ in range(n_epochs):
        perm = indices[torch.randperm(n, device=buffer.device)]
        for start in range(0, n, batch_size):
            idx   = perm[start:start + batch_size]
            b_obs = obs[idx]
            b_act = acts[idx]
            b_adv = adv[idx]
            b_ret = rets[idx]
            b_olp = old_lps[idx]

            log_p, entropy, value = policy.evaluate(b_obs, b_act)
            ratio  = (log_p - b_olp).exp()

            # Clipped policy loss
            p_loss = -torch.min(
                ratio * b_adv,
                ratio.clamp(1 - clip_eps, 1 + clip_eps) * b_adv,
            ).mean()

            # Value loss
            v_loss = 0.5 * (value - b_ret).pow(2).mean()

            loss = p_loss + vf_coef * v_loss - ent_coef * entropy.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()

            total_ploss += p_loss.item()
            total_vloss += v_loss.item()
            total_ent   += entropy.mean().item()
            updates     += 1

    return {
        "policy_loss": total_ploss / max(updates, 1),
        "value_loss":  total_vloss / max(updates, 1),
        "entropy":     total_ent   / max(updates, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Main training loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-steps",       type=int,   default=2048)
    parser.add_argument("--n-epochs",      type=int,   default=10)
    parser.add_argument("--batch-size",    type=int,   default=64)
    parser.add_argument("--lr",            type=float, default=3e-4)
    parser.add_argument("--gamma",         type=float, default=0.99)
    parser.add_argument("--gae-lambda",    type=float, default=0.95)
    parser.add_argument("--clip-eps",      type=float, default=0.2)
    parser.add_argument("--vf-coef",       type=float, default=0.5)
    parser.add_argument("--ent-coef",      type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--total-steps",   type=int,   default=500_000)
    parser.add_argument("--host",          default="localhost")
    parser.add_argument("--port",          type=int,   default=2000)
    parser.add_argument("--map",           default="Town03")
    parser.add_argument("--latents",       default=str(REPO_ROOT / "data" / "latents" / "generated.npy"))
    parser.add_argument("--device",        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume",        default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    device = torch.device(args.device)
    CKPT_DIR.mkdir(exist_ok=True)
    LOG_CSV.parent.mkdir(exist_ok=True)

    # ── Build env + policy ────────────────────────────────────────────────────
    env    = CARLADriveEnv(args.host, args.port, args.map, args.latents, args.device)
    policy = DrivePolicy().to(device)
    optim  = Adam(policy.parameters(), lr=args.lr)

    total_steps  = 0
    best_return  = -float("inf")
    update_count = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        policy.load_state_dict(ckpt["model_state_dict"])
        optim.load_state_dict(ckpt["optimizer_state_dict"])
        total_steps = ckpt.get("total_steps", 0)
        best_return = ckpt.get("best_return", -float("inf"))
        print(f"Resumed from {args.resume} at step {total_steps}")

    buffer = RolloutBuffer(args.n_steps, 910, 3, device)

    # ── CSV logger ────────────────────────────────────────────────────────────
    log_file   = open(LOG_CSV, "a", newline="")
    log_writer = csv.writer(log_file)
    if LOG_CSV.stat().st_size == 0:
        log_writer.writerow(
            ["update", "total_steps", "mean_ep_return", "collision_rate",
             "mean_reward_per_step", "policy_loss", "value_loss", "entropy"])

    obs, _ = env.reset()
    ep_return = 0.0
    ep_returns   = []
    ep_collisions = []
    step_rewards  = []

    print(f"\nStarting PPO  |  device={args.device}  total_steps={args.total_steps:,}")

    while total_steps < args.total_steps:
        # ── Collect rollout ───────────────────────────────────────────────────
        buffer.reset()
        while not buffer.full():
            obs_t  = torch.from_numpy(obs).float().to(device)
            with torch.no_grad():
                action, log_p, value = policy.act(obs_t)
            act_np = action.cpu().numpy()

            next_obs, reward, terminated, truncated, info = env.step(act_np)
            done = terminated or truncated

            buffer.add(obs, act_np, reward, done, log_p.item(), value.item())
            ep_return    += reward
            step_rewards.append(reward)
            total_steps  += 1

            if done:
                ep_returns.append(ep_return)
                ep_collisions.append(float(info.get("collision", False)))
                ep_return = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs

        # Bootstrap value for GAE
        with torch.no_grad():
            obs_t   = torch.from_numpy(obs).float().to(device)
            _, _, lv = policy.act(obs_t)
            last_v  = lv.item()

        buffer.compute_gae(last_v, args.gamma, args.gae_lambda)

        # ── PPO update ────────────────────────────────────────────────────────
        losses = run_ppo_update(
            policy, optim, buffer,
            n_epochs=args.n_epochs, batch_size=args.batch_size,
            clip_eps=args.clip_eps, vf_coef=args.vf_coef,
            ent_coef=args.ent_coef, max_grad_norm=args.max_grad_norm,
        )
        update_count += 1

        mean_ret  = float(np.mean(ep_returns))   if ep_returns    else 0.0
        col_rate  = float(np.mean(ep_collisions)) if ep_collisions else 0.0
        mean_rew  = float(np.mean(step_rewards))  if step_rewards  else 0.0
        ep_returns    = []
        ep_collisions = []
        step_rewards  = []

        print(f"  update {update_count:4d}  steps {total_steps:8,}  "
              f"ret={mean_ret:7.2f}  col={col_rate:.2f}  "
              f"ploss={losses['policy_loss']:.4f}  vloss={losses['value_loss']:.4f}")

        log_writer.writerow([
            update_count, total_steps, mean_ret, col_rate, mean_rew,
            losses["policy_loss"], losses["value_loss"], losses["entropy"],
        ])
        log_file.flush()

        # ── Checkpointing ─────────────────────────────────────────────────────
        def save_ckpt(path):
            torch.save({
                "model_state_dict":     policy.state_dict(),
                "optimizer_state_dict": optim.state_dict(),
                "total_steps":          total_steps,
                "best_return":          best_return,
                "model_cfg":            {"obs_dim": 910, "act_dim": 3, "hidden": 256},
            }, path)

        save_ckpt(CKPT_DIR / "rl_policy_last.pt")
        if mean_ret > best_return:
            best_return = mean_ret
            save_ckpt(CKPT_DIR / "rl_policy_best.pt")
            print(f"    ★ new best return: {best_return:.2f}")

    log_file.close()
    env.close()
    print(f"\nTraining done. Best return: {best_return:.2f}")


if __name__ == "__main__":
    main()
