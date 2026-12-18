# STATUS - where the project stands (updated 2026-12-16)

The one document to read first. Numbers live in `docs/RESULTS.md`; the plan in `docs/ROADMAP.md` and `docs/PLAN_DEPLOY.md`.
The full chronological log this file replaces is `docs/archive/status_log_2026-12-16.md` (infrastructure traps, retractions,
literature index, every past decision in detail).

Evidence tags: [M] measured by us, [L] read in a paper, [I] inference, [H] hypothesis. A 1,024-episode eval is +-2-3 points;
seed-to-seed spread is ~3-10 points. "Held-out" = `env.terrain_seed` 1 and 2 (same tile families, new layouts).

## 1. The project in five lines
- A JEPA-style latent world model of a Unitree Go1 (MuJoCo MJX / Playground) and a goal-reaching policy trained inside it by
  backpropagating imagined returns. Task `Go1Tiles`: reach a goal 2.5-3.5 m away in 8 s on 11 terrain types x 10 levels.
- **Phase A (privileged policy) is done.** The best agent, D2A01 (policy reads the model's decoded state, weak actor trust region),
  scores **.885 held-out** on its final checkpoint, against PPO .897 and mimic .778, with no late collapse [M, one seed].
  D2A01T (+ tile prior, seed 8) is also stable: held-out .856 best / .853 final [M]. The user accepted this level on 2026-12-16.
  The same recipe on seed 7 peaks when the anchor switches on (.750) and declines slowly to .605 [M]: the result is seed-sensitive.
- **Phase B (now):** a write-up (`docs/paper/main.tex`) and a **deployable policy** (depth camera + proprioception, no privileged
  inputs), planned in `docs/PLAN_DEPLOY.md`.

## 2. Standing decisions (user)
| Date | Decision |
|---|---|
| 12-05..07 | Keep the JEPA latent; decoder heads give the exact physical state; reward and termination are computed analytically from it. Skills from reward only (no mocap). |
| 12-10 | No CEM/MPPI/MPC planners (we train a policy). Second seed only for arms that look promising. Descriptive run names. |
| 12-10 | Storage: one overwritten `ckpt_latest` + `ckpt_best` (+ `ckpt_final`) per run; delete checkpoints (never logs) of weak arms. |
| 12-11 | Exact simulator state is not an allowed policy input (L1/L2 are diagnostics only). |
| 12-12 | The HF token goes on a sandbox only with approval for that sandbox, and is deleted when its runs are done. |
| 12-16 | D2A01/D2A01T's level is good enough for the privileged phase. Next: the write-up and a deployable (depth) policy. The physical-state world model and a teacher/reference policy (from SVM) are now in scope as parts of the deployable plan. |

Process rules: report polls as a table (machine, run, roadmap stage, status, eval curve, held-out). After a run finishes: held-out
evals (seeds 1, 2; best and final checkpoints), `jpw.diagnose --late`, record in `RESULTS.md` + `docs/results/raw_*.txt`, commit.
Never commit a token; never `pkill -f` or `rm -rf`; stop only processes you started; ask before launching training.

## 3. The agent (current best recipe, `tools/arms_ladder.py` D2A01)
- **World model** (`jpw/agent.py`, `jpw/models.py`): encoder `(176-d obs incl. the 123-d privileged block, 12x8 heightmap) -> z`
  (256-d), EMA target (0.995), VICReg; residual latent dynamics (3 x 512) conditioned on the heightmap at the integrated pose, 8-step
  open-loop loss; decoder to physical-state groups (`jpw/go1_state.py`) with nominal-error weights.
- **Imagination:** H=32, pose integrated from decoded velocities, goal features and heightmap recomputed there; reward and
  termination analytic (`jpw/goal_task.py`).
- **Policy:** reads `decode(encode(obs))` + goal + heightmap (`ac.state_input ac.decoded_only`); PODS actor update (eta .05, 4 steps,
  per-sample cotangent clip 3); trust region to a slow EMA copy of the actor (`ac.anchor_coef=0.1`, from it 3000); Adam 3e-4.
- **Baselines:** `jpw/ppo.py` (PPO .897 held-out), `jpw/mimic.py` (physical-state model + PODS, .778).
- Diagnostics: `jpw/diagnose.py` (per-tile success, termination causes, imagined vs real reward/survival), `tools/collapse_check.py`
  (does the model or the policy move first), `tools/decoder_check.py`.

## 4. What we learned (details and numbers in RESULTS 2.2)
1. **Policy input mattered most:** latent .745 -> decoded state .783 -> exact state .822 (held-out, seed 7) [M]. The decoded state is a
   fixed-meaning input; the latent shifts as the encoder trains.
2. **Late collapse is the policy drifting, not the model failing:** the late model still fits early data; the early model fails on the
   late policy's data; actor weights grow +40% [M, `collapse_check`].
3. **Optimiser changes only move the collapse** (Muon earlier and faster, weight decay later) [M]. A trust region: coef 1.0
   freezes learning (.70); coef 0.1 keeps learning on seed 8 (.885, and .853 with the tile prior) but on seed 7 only slows the decline (.750 -> .605) [M].
4. **Practice on hard tiles helps** (tile prior: stairs_up .75 -> .90) more than representation add-ons (INTACT head, finer policy
   heightmap, dropping foot height) [M].
5. Stones is ~0 for every agent including PPO [M]. Remaining gap to PPO: stairs_up and boxes (-.05 each); we beat PPO on gap [M].

## 5. Open items
- **Evals done 2026-12-16** (sb-44ea): D2A01T .856/.853, D2A01S7 .750/.605 (RESULTS 2.2). B1's held-out eval was never run (checkpoint on AMD only).
- **Teacher for the deployable phase:** D2A01 `ckpt_final` (.885), on HF `rayaanoidpr/jpw-runs`.
- **Write-up:** `docs/paper/main.tex` draft; all result cells are filled; author fields in `refs.bib` are TODO. Compile with `pdflatex` + `bibtex`
  (no LaTeX on the laptop).
- **Deployable policy:** `docs/PLAN_DEPLOY.md` milestones P0-P8. Done 2026-12-16: P1 renderer (`jpw/depth.py`, MuJoCo Warp, runs inside
  jitted scans), P2 plumbing and the DAgger student for P3/P4 (`jpw/student.py`, `--terrain depth|hmap|none`; depth needs `.[depth]` and
  an NVIDIA GPU). P3/P4 done: blind .642, noisy heightmap .750, depth .744 held-out (RESULTS section 3). sb-44ea was reclaimed (HTTP 410) on
  2026-12-16 with P6 (PPO teacher -> depth student) mid-run and the P5 smoke test (`jpw/student_imag.py`) just started: both lost,
  and so were the DAgger student checkpoints (no HF token there). Code is in the repo; rerun 2026-12-16 on the CDS mahamathi
  cluster (NVIDIA, `ssh mahamathi`, repo `~/jpw`, venv `~/venvs/depth` with Warp's CUDA 12 wheel: the PyPI wheel needs a CUDA 13
  driver, the nodes have 12.4): Results (RESULTS section 3): P6 (PPO teacher -> depth
  student) **.823**, D2A01-teacher depth student .750, P5 (imagination, first config) .711. All synced to HF. No jobs running.
  P5 diagnostic 2026-12-17 (`tools/student_imag_check.py`, RESULTS section 3): not exploitation (student imagined reward −.033 vs real
  .016); the student's imagined inputs drift (depth view ~.14 m off by step 8, actions moved 40-55% of their spread). Proposed next:
  P5 with horizon 8 (`--set horizon=8`), then grounding the imagined camera pose; co-training the world model is lower priority.
  **P5 horizon 8 done 2026-12-17** (job 87589): .713 best / .688 final held-out, no better than horizon 32. Diagnostic on its final
  checkpoint (job 87621): still no exploitation (student imagined -.115 vs real .001 per step); real reward fell from .016 to .001.
  Research 2026-12-18 (PLAN_DEPLOY 4b): P5 bootstraps from the frozen teacher critic, the world model is frozen on teacher data,
  and the student has no depth memory. **R1 (recurrent student) running 2026-12-18:** `--set rnn=256` (GRU over the input
  features, sequence buffer, truncated BPTT, 8-step burn-in), DAgger with both teachers: mahamathi jobs 88192 (D2A01,
  `student_dagger_depth_rnn256_seed0`) and 88193 (PPO, `..._rnn256_ppoteacher_seed0`; queued). AMD was full (8/8 GPUs), so the
  recurrent noisy-heightmap companion run was not started.
  **R1 done:** PPO teacher + GRU **.864** held-out (best; final .855) vs .823 without memory, gap tile .33 -> .78; D2A01 teacher
  + GRU .764 vs .750. New deployable bar: .864. Both on HF. No jobs running.
- **Explainer:** `docs/paper/explainer.html` (diagrams + equations of the whole method; also a private claude.ai artifact).

## 6. Machines (traps in `docs/archive/status_log_2026-12-16.md` section 4, setup in `tools/sb_setup.md`)
- **AMD** `ssh iisc_amd`, repo `~/jpw_baselines`, venv `~/venvs/jpw` (has `huggingface_hub`, can pull checkpoints from HF itself);
  1 running job per user, queue waits up to ~9 h, often unreachable. Scripts need LF endings; Triton GEMM off.
- **molab sandboxes**: ephemeral (every one so far was reclaimed, HTTP 410). Build a fresh repo/venv (`/marimo/jpwN`, `/marimo/veN`;
  pre-existing `/marimo/jpw*`, `ve*` are broken root-owned leftovers). Max 3 GPU processes. Stagger launches (menagerie clone race).
  Always run `tools/sync_to_hf.py` beside training (412 clashes between two syncs are harmless).
- No sandbox live (sb-44ea reclaimed 2026-12-16).
- **CDS mahamathi** `ssh mahamathi` (key login), repo `~/jpw`, venv `~/venvs/depth` (Warp `+cu12` wheel), HF token `~/.hf_token`;
  2 jobs per user, partition `long` (A6000, 2 days); job script `slurm/cds_student.sbatch`; `/tmp` is node-local.
