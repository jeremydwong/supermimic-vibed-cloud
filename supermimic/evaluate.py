"""Checkpoint evaluation (paper Appendix F.1) on all motions of the library.

Each motion plays once from its first frame with friction 1.0, no domain randomization, no
observation or action noise. A motion fails if the rollout triggers the training termination.
Normalized return is the undiscounted reward sum divided by its maximum attainable value.
Also scored: the world model's open-loop error after 8 steps (the training log's e8) along each rollout, and both
measures separately for the clips whose name matches --focus (the flips).

Run as a watcher: ``python supermimic/evaluate.py --run_dir logs/<run> --watch``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--run_dir", type=str, required=True)
parser.add_argument("--watch", action="store_true")
parser.add_argument("--ckpt", type=str, default=None, help="evaluate one checkpoint")
parser.add_argument("--record", type=str, default=None, help="save trajectories (npz) for rendering")
parser.add_argument("--motion_dir", type=str, default=os.path.join(REPO, "data", "lafan1_g1"))
parser.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint")
parser.add_argument("--eval_envs", type=int, default=4096, help="clips simulated at once; more clips run in batches")
parser.add_argument("--latest", action="store_true", help="evaluate only the newest unscored checkpoint")
parser.add_argument("--focus", type=str, default="flip", help="regex of clip names also summarized on their own")
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np
import torch

import supermimic.networks as networks
from supermimic.env import TrackingSim, make_sim
from supermimic.kinematics import G1Kinematics
from supermimic.mdp import MAX_STEP_REWARD, OBS_DIM, MDP, normalize_xi
from supermimic.motion import MotionLib
from supermimic.networks import Policy, WorldModel
from supermimic.robot import default_joint_pos_list

torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda:0"
kin = G1Kinematics(dev)
motion = MotionLib.from_dir(args.motion_dir, kin, dev)
mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev))
C = len(motion.names)
FOCUS = torch.tensor([bool(re.search(args.focus, n)) for n in motion.names], device=dev)
WM_K = 8  # world-model rollout length scored, as the training log's e8


@torch.no_grad()
def evaluate(env: TrackingSim, ck: dict, record: str | None = None) -> dict:
    a_ = ck["args"]
    K, Hh = a_["goal_frames"], a_["hist"]
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    pi = Policy(OBS_DIM, 73 * K, hist=Hh).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    wm = WorldModel().to(dev)
    wm.load_state_dict(ck["wm"])
    wm.eval()
    err_std = torch.maximum(wm.out_norm.std(), networks.WM_ERR_FLOOR.to(dev))
    N = env.N
    assert record is None or C <= N, "recording needs every clip in one batch (raise --eval_envs)"
    # one clip per env; with more clips than envs, batches of similar length so short clips don't wait on long ones
    order = torch.arange(C, device=dev) if C <= N else torch.argsort(motion.clip_len, descending=True)
    ret = torch.zeros(C, device=dev)
    failed = torch.zeros(C, dtype=torch.bool, device=dev)
    wm_err, wm_n = torch.zeros(C, device=dev), torch.zeros(C, device=dev)
    traj = {"root_p": [], "root_quat": [], "q": [], "f": [], "alive": []}
    for s in range(0, C, N):
        clips = order[s : s + N]
        n = len(clips)
        clips = torch.cat((clips, clips[-1:].expand(N - n)))  # pad the last batch; padded envs are ignored
        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(torch.arange(N, device=dev), motion.clip_start[clips].clone())
        clip_end = motion.clip_end[clips]
        r_sum = torch.zeros(N, device=dev)
        e_sum, e_n = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        hist = None
        t = 0
        while not bool(env.done_eval.all()):
            S = env.state()
            if t % WM_K == 0:  # restart the open-loop world-model rollout from the simulator state
                S_hat, wm_ok = S, ~env.done_eval.clone()
            o = mdp.obs(S, env.a_prev, env.xi, env.f)
            hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            a = pi(hist, motion.goal(env.f, K))
            alive = ~env.done_eval.clone()
            S_hat = wm.step(S_hat, a, normalize_xi(env.xi))
            if record:
                from supermimic.rotations import mat_to_quat

                traj["root_p"].append(S[0].cpu()), traj["root_quat"].append(mat_to_quat(S[1]).cpu())
                traj["q"].append(S[4].cpu()), traj["f"].append(env.f.cpu()), traj["alive"].append(alive.cpu())
            out = env.step(a)
            r_sum += torch.where(alive, out["r"], 0.0)
            wm_ok &= alive
            t += 1
            if t % WM_K == 0:  # a fall within the window counts (the model should predict it); a finished clip does not
                ok = wm_ok & ~(env.done_eval & ~env.failed_eval)
                e = ((wm.state_error(S_hat, env.state()) / err_std) ** 2).mean(-1)
                e_sum += torch.where(ok, e, 0.0)
                e_n += ok.float()
            env.f = torch.minimum(env.f, clip_end - 1)  # finished clips keep stepping; keep f+1 in range
        ret[clips[:n]] = r_sum[:n]
        failed[clips[:n]] = env.failed_eval[:n]
        wm_err[clips[:n]], wm_n[clips[:n]] = e_sum[:n], e_n[:n]
        if C > N:
            print(f"[eval] clips {s + n}/{C}", flush=True)
    norm = ret / ((motion.clip_len - 1).float() * MAX_STEP_REWARD)
    e8 = wm_err / wm_n.clamp(min=1)
    F = FOCUS
    res = {
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / ((motion.clip_len - 1).sum() * MAX_STEP_REWARD)).item(),
        "n_failed": int(failed.sum().item()),
        "failed": [motion.names[i] for i in failed.nonzero().flatten().tolist()],
        "wm_err8": (wm_err.sum() / wm_n.sum().clamp(min=1)).item(),
        "focus": {"regex": args.focus, "n_clips": int(F.sum()), "n_failed": int((failed & F).sum()),
                  "norm_return": norm[F].mean().item() if F.any() else float("nan"),
                  "wm_err8": (wm_err[F].sum() / wm_n[F].sum().clamp(min=1)).item()},
        "per_clip": {motion.names[i]: round(norm[i].item(), 4) for i in range(C)},
        "per_clip_wm_err8": {motion.names[i]: round(e8[i].item(), 4) for i in range(C)},
    }
    if record:
        np.savez_compressed(record, names=np.array(motion.names), **{k: torch.stack(v).numpy() for k, v in traj.items()},
                            ref_root_p=motion.root_p.cpu().numpy(), ref_root_R=motion.root_R.cpu().numpy(), ref_q=motion.q.cpu().numpy(),
                            clip_start=motion.clip_start.cpu().numpy(), clip_len=motion.clip_len.cpu().numpy())  # fmt: skip
    return res


sim_cfg = make_sim(dev, args)
with launch_simulation(sim_cfg, args):
    env = TrackingSim(sim_cfg, min(C, args.eval_envs), motion, mdp, eval_mode=True)
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location=dev)
        res = evaluate(env, ck, args.record)
        print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
        sys.exit(0)
    out_csv = os.path.join(args.run_dir, "eval.csv")
    done = set()
    if os.path.exists(out_csv):
        done = {int(l.split(",")[0]) for l in open(out_csv).read().strip().splitlines()[1:]}
    else:
        open(out_csv, "w").write("iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed\n")
    while True:
        ckpts = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))
        todo = [c for c in ckpts if int(os.path.basename(c)[5:11]) not in done]
        todo = [c for c in todo if (int(os.path.basename(c)[5:11]) // 2000) % args.every == 0]
        if args.latest:
            todo = todo[-1:]
        for c in todo:
            it = int(os.path.basename(c)[5:11])
            ck = torch.load(c, map_location=dev)
            t0 = time.time()
            res = evaluate(env, ck)
            line = f"{it},{ck['wall_time'] / 3600:.4f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['norm_return']:.4f},{res['norm_return_framew']:.4f},{res['n_failed']},{'|'.join(res['failed'])}\n"
            open(out_csv, "a").write(line)
            json.dump(res, open(c.replace(".pt", "_eval.json"), "w"), indent=1)
            fo = res["focus"]
            print(f"[eval] it {it} ({ck['wall_time'] / 3600:.2f} h): norm return {res['norm_return']:.4f}, failed {res['n_failed']}/{C}, "
                  f"wm e8 {res['wm_err8']:.4f} | /{args.focus}/: return {fo['norm_return']:.4f}, failed {fo['n_failed']}/{fo['n_clips']}, "
                  f"wm e8 {fo['wm_err8']:.4f} ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
            done.add(it)
        if not args.watch:
            break
        time.sleep(60)
