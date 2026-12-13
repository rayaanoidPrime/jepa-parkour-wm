# Results index (raw logs of evals and diagnostics)

Numbers are single seeds. Read `docs/HANDOFF.md` section 6 for the consolidated table.

| File | Covers |
|---|---|
| `run_summaries_2026-12-05.txt` | Early tiles runs (summaries) |
| `dg_*_2026-12-06.txt` | Dip-investigation rounds 1-2 (A0-A5, B0-B5, C1 etc.) on AMD and sandbox; eval numbers from 256-episode evals |
| `jepa_amd_E1_E3_E4_2026-12-08.txt`, `jepa_E4_diagnose_*` | E-series curriculum-off/PODS arms |
| `jepa_pods_J1_*`, `jepa_pods_late_diag_*` | PODS J1 collapse and late diagnosis |
| `mimic_sandbox_evals_2026-12-07.txt` | mimic and PPO baseline curves and per-tile numbers |
| `jepa_component_ablations_amd_2026-12-09.txt`, `jepa_donew5_nojepaloss_*`, `jepa_done5_pertile_diag_*` | Component ablations, no-aux-heads, per-tile late diagnosis |
| `jepa_failurebank_molab_*`, `jepa_bank_arms_molab_*`, `jepa_molab_sb-ca6c_partial_*` | Failure-bank and real-TD/ensemble/TD-MPC2-like arms |
| `jepa_mppi_diagnostic_2026-12-09.txt` | Planner does not recover dipped checkpoint |
| `puppeteer_tracker_stage1_*`, `puppeteer_hierarchy_molab_sb0955_*` | Velocity tracker and hierarchy runs |
| `jepa_x1_x2_ladder_control_molab_sb-db76_2026-12-11.txt` | X1, X2, control, L1, L2 |
| `jepa_control_terrain_arms_molab_sb-6f0b_2026-12-11.txt`, `jepa_control_pertile_diag_2026-12-11.txt` | T1, T2, S and the control diagnosis |
| `jepa_round2_amd_priostart_imagnoise_*` | P1 and N1 on AMD |
| `jepa_round2_p2_r1_d1_*`, `jepa_round2_p2_startdraw_*`, `jepa_round2_d1_decodedinput_*` | P2, R1, D1 (overlapping files from two sessions) |
| `jepa_R1_B1_amd_2026-12-13.txt` | R1 held-out + full diagnosis (AMD rerun), B1 curve (B1 held-out/diagnosis pending, job 7872) |
