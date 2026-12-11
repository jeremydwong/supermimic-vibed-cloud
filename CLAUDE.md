# SuperMimic reproduction: project state

## Status on 2026-12-10 — COMPLETED (Official `HybridRobotics/supermimic` on local RTX 5070 Ti)

- **Full BONES-SEED training completed** (`1,600,000` steps / `320,000` updates / `129.39 hrs`, zero divergences, `eff_rank = 22.96 / 32`, `sat99 = 0.16%`, World Model root error `~1.04 mm` RMS).
- **Full 134,349-clip deterministic eval** (frame 0, zero DR/noise): **0.9122 mean** (**0.9178 frame-weighted**, **0.9384 median**), **99.20% pass** (`133,274 / 134,349`), **51/56 aerial flips** (`91.07%`, `0.7172`), **99.85% pass** excluding `873` instant-death infeasible start poses (`sit_on_heels`, `sitting_legs`, `handstand_ff`).
- **Committed results:** `results/bones_full_official/` (`policy_motion_universal.onnx` 34 MB, `train_log.csv`, `brain_health.csv`, `eval_full_summary.json`, `eval_subset_final.json`, `bones_full_dashboard.html`).
- **Local full checkpoints (gitignored):** `logs/bones_full_official/` (`last.pt`, `actor.pt`, `world_model.pt`, `critic.pt`, `eval_full_final.json`).

---

## Earlier unofficial RunPod attempt (`bones_v2`, 2026-11-25)

Unofficial reproduction of SuperMimic: a world-model-based motion tracker for the Unitree G1 humanoid, built on Isaac Lab 3 (kit-less, Newton / MuJoCo-Warp). Work happens on branch `bones-seed`. The aim is a policy and world model that track the 56 flip clips in the BONES-SEED motion dataset (134,410 clips after filtering).

### Status on 2026-11-25

- Training reached iteration 163,582 of a planned 320,000 and is paused.
- All RunPod pods are terminated. Nothing is billing. The RunPod balance is about $2.
- Every file needed to resume is on this Mac, in `logs/runpod_bones_v2/` (git-ignored).

## Results so far

Each evaluation runs the policy on all 134,410 clips in the real simulator. A clip "fails" when the robot is terminated before the clip ends. `e8` is the world model's prediction error 8 steps ahead (lower is better).

| Evaluation at iteration | 58,846 | 88,000 | 163,582 |
|---|---|---|---|
| Flips failed, of 56 | 35 | 8 | 3 |
| Return on flips (normalised) | 0.43 | 0.65 | 0.65 |
| World-model `e8` on flips | 1.75 | 1.75 | 0.80 |
| All clips failed, of 134,410 | 239 | 192 | 729 |
| Return on all clips (normalised) | 0.945 | 0.946 | 0.878 |
| World-model `e8` on all clips | 0.041 | 0.037 | 0.044 |

- Flips improved a lot: 3 of 56 fail at 163,582.
- Tracking of everything else got worse between 88,000 and 163,582 (192 failures became 729). The cause is not known.
- Open question before paying for more training: which clips make up the 729 failures. `logs/runpod_bones_v2/eval.csv` lists the failed clip names for every evaluation, and `ckpt_163582_eval.json` has per-clip returns and per-clip world-model error. This analysis costs nothing.

## The divergence and its fix

- An earlier run blew up near iteration 88,750: critic loss went 9.35, then 617, then 3e12, and the policy collapsed. The evaluation at 90,000 in `eval.csv` (return -0.18, 14,760 failures) is from that broken run and should be ignored.
- Fix, commit `915e8fe`: the critic's bootstrap value and its training targets are clamped at the largest possible return, `V_MAX = MAX_STEP_REWARD / (1 - gamma) = 10`. The critic also gained LayerNorm and GELU. When a checkpoint with the old critic layout is resumed, the critic is re-initialised and the policy is frozen for 300 iterations.
- With the fix, training ran from 88,000 to 163,582 with no divergence.
- Things to watch if training continues:
  - Critic loss drifted from 0.003 to about 0.10 over that stretch. Small, but rising.
  - Real-simulator training reward (`sim_rew` in `train_log.csv`) dipped to 0.76–0.77 three times (near iterations 113,800, 115,300 and 140,450) and recovered within minutes each time. It ended near 0.885, against 0.90 at iteration 90,000.

## Files in `logs/runpod_bones_v2/`

| File | What it is |
|---|---|
| `last_final.pt` | Full training state at iteration 163,582 (policy, critic, world model, optimisers). Resume from this. |
| `ckpt_163582.pt` | Smaller checkpoint at 163,582, the one the evaluation scored. |
| `ckpt_163582_eval.json` | Per-clip results of that evaluation. |
| `last_088000_good.pt`, `ckpt_088000.pt` | State at 88,000: best overall tracking so far (192 failures). |
| `last_090000.pt`, `last_106000.pt`, `last_126000.pt`, `last_144000.pt` | Intermediate training states from the fixed run. |
| `ckpt_090000.pt` | Small checkpoint at 90,000 from the fixed run (never evaluated). |
| `train_log.csv`, `stdout.log` | Training log, all iterations. |
| `eval.csv`, `eval_stdout.log` | One row per evaluation, including the names of failed clips. |

- The checksums of `last_final.pt` and `ckpt_163582.pt` matched the copies on the pod, and the archives pass a zip integrity check.
- They have not been loaded into PyTorch on this Mac, which has no PyTorch installed.
- Deleted with the pods: all other numbered checkpoints, the per-clip evaluation files of earlier checkpoints, and the packed motion file (rebuilt automatically on a new pod).

## Resuming training on RunPod

Cost: about $2.70 per hour on an RTX PRO 6000, at about 2.7 iterations per second. The remaining 156,000 iterations are about 16 hours, roughly $44.

Pod settings (environment variables), as used on the last pods:

| Variable | Value |
|---|---|
| `RUN` | `bones_v2` |
| `MOTIONS` | `bones` |
| `ITERS` | `320000` |
| `PIECE_HOURS` | `8` |
| `BUDGET_HOURS` | `13` (raise it for a longer run) |
| `TRAIN_ARGS` | `--seed 0` |
| `EVAL_ARGS` | `--eval_envs 4096` |
| `RESTORE_FROM` | leave empty when resuming from `last.pt` |
| `HF_TOKEN` | Hugging Face token of an account that accepted the BONES-SEED licence. The user enters it. |
| `RUNPOD_API_KEY` | RunPod secret reference, so the pod can stop itself. |

- Image: `n00bcan00/supermimic@sha256:136d772d8ef4d08c35394a41b8fcfc512669550be1d30b011db0f97fe92045ec`. The saved RunPod template points at an older image, so set this one by hand.
- Volume: 20 GB at `/workspace`; container disk 30 GB.

Steps, and the trap in them:

1. `docker/start.sh` starts training as soon as the pod boots. If `logs/bones_v2/last.pt` is not on the volume yet, it trains from scratch. There is no "wait for a checkpoint" switch.
2. So after the pod boots, upload `last_final.pt` to `/workspace/supermimic/logs/bones_v2/last.pt` (plus `train_log.csv`, `eval.csv`, `stdout.log`, `eval_stdout.log`). The motion-data setup takes about 7 minutes on a fresh volume, which is the window to upload in. If training has already started from scratch, kill the `bones_v2` tmux session and relaunch `bash /opt/supermimic/docker/start.sh pipeline $(date +%s)` inside tmux.
3. Confirm the first new rows of `train_log.csv` continue from iteration 163,550, not from 0.
4. A worthwhile code change before the next run: make `start.sh` wait when a variable such as `HOLD=1` is set, so the upload cannot lose the race.

File transfer:

- The pod's own SSH server only starts if the pod has a `PUBLIC_KEY` variable. The last pods did not, so it was started by hand through RunPod's proxy shell (`ssh -tt <pod-id>-<suffix>@ssh.runpod.io`), using the key in `~/.ssh/id_ed25519.pub`.
- After that, `scp -P <port> root@<ip>:...` works. The port and address are in the pod's `RUNPOD_TCP_PORT_22` and `RUNPOD_PUBLIC_IP` variables.
- The image has no `rsync`.

## RunPod lessons

- A stopped pod keeps its disk but not its GPU. The GPU can be rented by someone else within about 15 minutes; later it may come back.
- A stopped pod shows no logs in the console. Copy the evaluation result and the checkpoint off the pod before it stops, or accept a short restart to read them.
- RunPod's "migrate" option creates a new pod and copies the disk with rsync. It worked once and failed once ("rsync direct transfer failed: exit status 23"), leaving an empty pod that billed and started training from scratch. Prefer copying checkpoints by hand.
- With `PIECE_HOURS` set, each boot trains for about that many hours, evaluates the newest checkpoint, and stops the pod itself.
- Keep a copy of the newest training state on this Mac during a run (about every 2 hours).

## Working agreements

- Test locally before spending money. Payments and top-ups are done by the user.
- Claude does not log in to RunPod and does not type tokens or API keys. Never repeat the Hugging Face token in chat.
- BONES-SEED data must never be redistributed or pushed.
- Starting, migrating, terminating pods and changing pod settings need the user's approval. Never use "Start Pod using CPUs" without an explicit OK.
- If training diverges on a paid pod, stop the pod at once without asking. Agreed stop rule: a `[diverged]` line in the log, or `sim_rew` below 0.8 for 30 minutes.
- Messages that need a decision start with a tag such as ": needs decision about ... :".
