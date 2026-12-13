> **STATUS (2026-12-13): historical.** Superseded by `docs/HANDOFF.md` (current state, all results) and `docs/roadmap_2026-12-13.md` (plan). Kept as a record of what we believed at the time.
> No paper in it could be confirmed as NeurIPS 2026; see HANDOFF section 12.

# NeurIPS 2026 literature search (2026-12-12): ideas worth testing for the latent-input JEPA agent

Method: three research agents searched arXiv / Hugging Face / project pages (OpenReview NeurIPS 2026 listing NOT reached; the unofficial
hongsong-wang.github.io/NeurIPS2026 page exceeded the fetch size limit). RESULT: no paper could be confirmed as NeurIPS 2026 (every arXiv page
read showed no venue line; SuperMimic is CoRL 2026 oral, DAWN is IROS 2026, Dream-MPC is ICML 2026). All numbers below come from abstract pages or
arXiv HTML summaries, not from independently checked tables unless stated. IDs resolved on arxiv.org but are unaudited.

## Candidate ideas, mapped to what we already have
| Source (arXiv, preprint) | Idea | Status in our code |
|---|---|---|
| Trust What Repeats 2611.27648 | cap each rollout's action-gradient at k x batch median; sample imagination start states by predicted gradient norm; reset to lowest predicted return | cap = ac.cot_clip (already, kappa=3). Start-state prioritisation NEW -> arm P1 (ac.start_prio) |
| LuBan 2612.08572 | soft survival weight, smooth belly-clearance penalty, PPO-initialised actor | soft termination + belly event already in goal_task.soft_termination (TGI form). PPO-init not tried |
| TGI 2611.41771 | contact-force head, terrain-query rewards/terminations, gradient cut at terrain edges | analytic soft termination already; ac.cut_eta exists (tgicut arm did not learn); force group already decoded |
| XMimic/XSoma 2611.20452 | exact foot height above terrain computed analytically, not learned | similar to wm.foot_feat patches (T2 was weak at 6k) |
| DA-LeWM 2608.18746 | inverse-dynamics head, weight 0.1 (alpha), goal head 0.1; PushT CEM success 49->93 after 1 epoch; no RL results | NOT implemented -> next candidate (I1) |
| Spectral-target latent structuring 2609.04264 | training-only Fourier aux head on physical targets at z_t and predicted z_t+1, lambda 0.1; planning-only results | NOT implemented (feet z/pos aux head variant) |
| RWM audit 2611.23118 | ensemble disagreement overconfident (4.6% coverage at 1 sigma); policy-in-the-loop checkpoint selection | audit already used in our diagnosis; calibration of unc penalty not done |
| UA-WMP 2612.04822 | feed latent disagreement into the policy features | NOT implemented |
| Trajectory-level / progress-aware curricula 2608.16164, 2611.39105 | reallocate envs by (1 - success), randomise approach direction | env.curriculum (T1) is the tile-level version; ended 0.70 |
| NablaMimic 2610.41654 | median-relative per-sample clip, window reuse | clip already; window reuse is PODS-like |

## Decision
Only one idea was both new and aimed at the diagnosed failure (imagination over-optimistic late in episodes near failure states): prioritised
imagination start states (P1). It replaced LR1 (generic cosine LR decay) in the queued AMD job. Evidence is one humanoid-tracking abstract, so P1 is
a test, not a recommendation. Next candidates if P1/D1/R1/B1/N1 do not help: I1 (inverse-dynamics head), feet aux head, disagreement as policy input.
