# SuperMimic reproduction — milestone log
Times are local time (CEST, UTC+2) unless marked UTC. One GPU (RTX PRO 6000 Blackwell), 48 CPU threads.

| Time | Milestone |
|---|---|
| 2026-10-21 16:55 | Task start; paper read (no public code: project page says "Coming soon") |
| 2026-10-21 17:00 | Cloned IsaacLab main @ 46d6cc3 (VERSION 3.0.0); started kitless image build (Dockerfile.kitless) |
| 2026-10-21 17:01 | Kitless image built (isaac-lab-kitless:main-46d6cc3, +tmux/ffmpeg -> supermimic:latest); container 'supermimic' up |
| 2026-10-21 17:07 | Task 1 done: stock Isaac-Velocity-Flat-G1 PPO trains kitless on Newton/MuJoCo-Warp (physics=newton_mjwarp), 4096 envs, ~224k steps/s |
| 2026-10-21 17:16 | G1 29-DoF asset working on MJWarp (URDF->MJCF->USD, BeyondMimic actuators): ~640k control steps/s @4096 envs |
| 2026-10-21 17:26 | Full SuperMimic pipeline (sim collect -> WM fit -> BPTT policy+critic) runs end-to-end; debugging WM loss scale and speed (0.66 it/s) |
| 2026-10-21 17:49 | Speed fixes (torch.compile, batched reward/critic/WM-error, bf16 MLPs): 0.66 -> 3.1 it/s. MAIN RUN STARTED: logs/lafan1_main (tmux 'lafan1_main' in container) |
| 2026-10-21 17:50 | Restarted main run with njmax=500/nconmax=128 (rare MJWarp constraint overflow during falls) |
| 2026-10-21 18:11 | First checkpoint (it 2000, 0.15 h train time): eval normalized return 0.541, 12/40 clips failed. Eval watcher started (tmux 'eval_main') |
| 2026-10-21 18:19 | it 4000 (0.41 h train time): eval normalized return 0.685, 4/40 failed |
| 2026-10-21 18:32 | it 6000 (0.62 h train time): eval normalized return 0.781, 1/40 failed |
| 2026-10-21 18:47 | it 8000 (0.82 h train time): eval normalized return 0.779, 2/40 failed. Failure analysis of fallAndGetUp1_subject5 (it 6000): genuine tracking failure in a get-up (robot rolls over), paper tilt termination fires correctly |
| 2026-10-21 18:39 | Success criterion set: eval return >= 0.82 AND 40/40 clips without termination |
| 2026-10-21 18:57 | it 10000 (1.04 h train time): eval normalized return 0.811, 1/40 failed (fallAndGetUp2_subject3) |
| 2026-10-21 19:10 | **RETURN TARGET REACHED**: it 12000 (1.24 h train time, ckpt saved 2026-10-21 17:05:52 UTC): eval normalized return 0.824 >= 0.82 (paper: 0.82 at 1.2 h on H100); 1/40 failed (jumps1_subject2) |
| 2026-10-21 19:23 | **REPRODUCED (both criteria)**: it 14000, 1.47 h train time (ckpt saved 2026-10-21 17:19:24 UTC = 19:19 CEST): eval normalized return 0.829 >= 0.82 AND 0/40 clips failed |
| 2026-10-21 19:31 | Training stopped by request at it ~15700 (1.67 h train time); last checkpoint ckpt_014000 (the 40/40 one) |
| 2026-10-21 19:44 | Reproduction video rendered (results/supermimic_lafan1_it14000_reproduced.mp4); container removed, GPU released |

## BONES-SEED run on RunPod (`bones_v2`), 2026-11-24 to 2026-11-25
Times are UTC. One rented GPU (RTX PRO 6000), about $2.70 per hour. Dataset: BONES-SEED, 134,410 clips, 56 of them flips. A clip "fails" when the robot is terminated before the clip ends. Current state and how to resume: see `CLAUDE.md`.

| Time (UTC) | Milestone |
|---|---|
| before 2026-11-24 | Earlier run diverged near iteration 88,750 (critic loss 9.35, then 617, then 3e12). Last healthy evaluation: it 58,846, return 0.945, 239/134,410 failed, flips 35/56 failed |
| before 2026-11-24 | Fix committed (915e8fe): critic bootstrap value and targets clamped at the maximum return (10); LayerNorm + GELU in the critic; on resume with a changed critic the critic is re-initialised and the policy frozen for 300 iterations |
| 2026-11-24 20:33 | First pod's GPU was unavailable, so its data was moved to a new pod with RunPod's migration. The new container booted before the data arrived; the data landed with about a minute to spare |
| 2026-11-24 20:40 | Test of the fix: resumed from the saved 88,000 state |
| 2026-11-24 20:55 | Reached 90,000 with no divergence (critic loss 0.003, real-sim reward 0.87–0.90). The stretch that blew up before is now stable |
| 2026-11-24 21:01 | Evaluation of it 88,000: return 0.946, 192/134,410 failed, flips 8/56 failed. Pod stopped itself. Old pod terminated |
| 2026-11-24 ~21:15 | Stopped pod lost its GPU. Piece length set to 8 h (`PIECE_HOURS=8`) |
| 2026-11-24 ~21:40 | Second migration failed after creating a third pod ("rsync direct transfer failed: exit status 23"). The third pod had no checkpoint and began training from scratch |
| 2026-11-24 21:58 | Third pod stopped to cap the loss (about $0.90 wasted) |
| 2026-11-25 00:36 | Second pod's GPU was available again. Started it; training resumed from 90,000 |
| 2026-11-25 00:38 | First copy of the checkpoint to the Mac (`logs/runpod_bones_v2/`), checksums verified. Copies repeated about every 2 h (106,000, 126,000, 144,000) |
| 2026-11-25 03:23 | Real-sim reward dipped to 0.76 and world-model error doubled around it 113,800–115,300; recovered without intervention. A similar dip at 140,450 also recovered |
| 2026-11-25 ~08:15 | Piece ended at it 163,582 with no divergence. Critic loss had drifted from 0.003 to about 0.10 |
| 2026-11-25 ~08:22 | Evaluation of it 163,582: return 0.878, 729/134,410 failed, flips 3/56 failed (flip return 0.65, world-model error on flips 0.80, down from 1.75). Pod stopped itself |
| 2026-11-25 08:24 | Pod restarted for about 4 minutes to read the evaluation and copy the final training state and logs to the Mac; stopped again |
| 2026-11-25 | Both remaining pods terminated at the user's request. Nothing billing; balance about $2. Training paused at 163,582 of 320,000 |
| 2026-11-25 | Project state, results, resume steps and RunPod lessons written to `CLAUDE.md` |

Open: flips improved (35, then 8, then 3 failed of 56) while all-clip failures rose from 192 to 729 between it 88,000 and it 163,582. Which clips fail, and why, has not been analysed.

## Official SuperMimic BONES-SEED run on local RTX 5070 Ti (`bones_full_official`), 2026-11-29 to 2026-12-08
Migrated to official `HybridRobotics/supermimic` + `mjlab_research` (`SuperMimic-GenCoord-G1`) patched for 12 GB VRAM (compact fp16 GPU `MotionLoader` ~3.8 GB VRAM, offline CSV logging, atomic `last.pt`/`prev.pt` checkpointing, batched `eval_all.py`). Trained locally on an RTX 5070 Ti Laptop GPU (`$0` cloud cost) on all **134,349 BONES-SEED clips** (49.0M frames) for the full **1,600,000 sim steps (320,000 updates, 3.28B sim transitions)**.

| Date | Milestone |
|---|---|
| 2026-11-29 | Diagnosed `bones_v2` regression at it 163,582: actor 32-D `tanh` latent had collapsed (`eff_rank = 3.90 / 32`, `52.6%` saturation > 0.99) due to missing LayerNorm + Muon in the unofficial actor. Official `SuperMimic` LAFAN1 sanity check passed (`0.8597` norm return, `0/40` failed). |
| 2026-11-29 to 2026-12-05 | Completed full **1,600,000 steps / 320,000 updates** in **129.39 training hours** with **zero divergence** across the entire 5.4-day run. World Model converged to `Loss/state` med `0.00902` (`root_pos ≈ 1.04 mm` RMS); Critic `v_loss` med `0.00545`; brain health held steady at `eff_rank = 22.96 / 32` (`sat99 = 0.16%`). |
| ~190k updates | Observed live training tracking dip (`~89% → ~79%`) and episode length jump (`~203 → ~360–393` steps) while brain health stayed flat. Forensic check of `ReturnSampler` confirmed that once feasible motions were mastered, Gibbs focusing (`exp(-25 V/V_max)`) concentrated from `1.4%` (`170k`) to `24–44%` (`210k–320k`) onto bin `0.1484` — a long-clip (`med 424f`) cluster of physically infeasible `sit_on_heels` / `sitting_legs_bend` poses outside Unitree G1's knee limits. |
| 2026-12-05 | Deterministic offline subset eval (`bones_subset_mjlab`: all 56 flips + 1,000 random clips): **0.9031** mean (**0.9140** non-flip mean / **0.9385** median), **98.96%** pass (`1,045/1,056`), **51/56** flips landed. |
| 2026-12-08 | **COMPLETED — Full 134,349-clip deterministic eval** (20.6 min, `--eval-envs 1024`, zero DR/noise, frame 0 start): **0.9122 mean** (**0.9178 frame-weighted**, **0.9384 median**, p90 = `0.9803`), **99.20% pass** (`133,274 / 134,349`), **51/56 aerial flips (91.07%, `0.7172`)**. Of the `1,075` failures, `873` (`81.2%`) died immediately (`return < 0.05`) on infeasible start poses (`sit_on_heels`, `sitting_legs`, `handstand_ff`, `kneeling`), yielding **99.85% completion** on the `133,476` physically feasible clips. |
| 2026-12-08 | Exported standalone universal ONNX deployment actor `results/bones_full_official/policy_motion_universal.onnx` (`34 MB`, `obs_and_goal[1, 1570] → actions[1, 29]`, passed `onnx.checker.check_model`). Full PyTorch history (`last.pt`, `actor.pt`, `world_model.pt`, `critic.pt`, 6.1 MB per-clip `eval_full_final.json`) archived locally in gitignored `logs/bones_full_official/`. |
