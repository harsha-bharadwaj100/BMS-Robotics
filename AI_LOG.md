# AI Usage Log — Team Agent Tech

**Team Name:** Agent Tech  
**Challenge:** Robotis OP3 Humanoid Locomotion in MuJoCo  
**AI Tools Used:** Gemini (conversational Q&A, math/debugging assistance, and boilerplate drafting)  
**Compliance Statement:**  
* All locomotion control is 100% model-based (analytical 6-DOF IK, phase-based gait generation, and PD whole-body feedback). No pre-trained policies, RL, or ML models were used.
* No autonomous agentic coding tools were used to edit or run the repository.
* **No AI was used during Phase 4 (No-AI Change Round).**
* Every code snippet, sign convention, and parameter was reviewed, modified, tuned, and verified in MuJoCo by the team.

---

## Summary of AI-Assisted Interactions

| Stage | Purpose / Prompt | AI Contribution | Team Verification, Modifications & Ownership |
| :--- | :--- | :--- | :--- |
| **Phase 1 & L1** *(Balance & Foot Lift)* | Architecture design, 6-DOF analytical IK, and standing push recovery | Suggested modular layout (`src/config.py`, `op3_model.py`, `ik.py`, `controller.py`), ankle/hip/arm PD structure, and `tests/test_l1_local.py` + `tests/tuner_l1.py`. | Verified joint axes/limits with `inspect_op3.py` and `test_ik.py`; tuned standing crouch, weight-shift timing, and gains; verified **3/3 seeds passed** (`7.05 s` hold on both feet). |
| **Level 2** *(Straight Walking)* | Phase-based walking gait (`src/gait.py`) and local test harness (`tests/test_l2_local.py`) | Drafted `WalkGait` (sinusoidal lateral sway, double support, raised-cosine foot arch, yaw heading lock) and telemetry plotting. Diagnosed false-positive hopping check (ankle height vs. real floor contact). | Replaced ankle-height hop check with MuJoCo contact check; tuned `walk_sway_y` (`0.032 m`), `walk_step_height` (`0.035 m`), and `walk_roll_scale` (`0.80`); verified **3/3 seeds passed** (`3.03 m` in `28.3 s`, `0.037 m` drift, `0 ms` air time). |
| **Level 3** *(Turn, Side Push, Fast Walk)* | 90° spot-turning, sideways push resistance, fast walking, and `tests/test_l3_local.py` | Helped diagnose `ARM_SIGNS` (`sho_roll`) inversion and lateral drift from un-deadbanded `wx`; drafted deadbanded hip/arm roll feedback and L3 test script. | Tuned `fast_step_time` (`0.39 s`), `max_half_stride_x` (`0.052 m`), and roll/angular-velocity deadbands (`0.09 rad`, `0.75 rad/s`); added camera tracking (`_sync_viewer`, `_hold_viewer`); verified **5/5 tests passed** (L3a `0.122 m` error, L3b 3/3 seeds, L3c `0.239 m/s` in `12.6 s`). |
| **Level 4** *(Stretch: Slope & 0.7 m/s Push)* | Local terrain/push test harness (`tests/test_l4_local.py`) and L4c recovery stepper | Generated temporary XML terrain injection for L4a (rough ground) and L4b (5° slope), and drafted isolated standing recovery-step logic for L4c. | Verified **L4b passed** (`2.00 m` in `25.8 s`); reverted rough-ground leg-leveling after testing showed L3 regressions; empirically measured L1 peak speed (`0.344 m/s`) to set `rec_trigger_vx = 0.36 m/s`, added velocity counter-lean (`rec_kvx_lean = 0.27`), emergency gains, and `rec_max_joint_vel = 30.0 rad/s`, and verified L4c. |
| **Phase 4** *(Change Round)* | Live modification round | **None (0% AI usage).** | All analysis, edits, and testing performed independently by team members without AI. |
| **Phase 5** *(Documentation)* | Structuring `AI_LOG.md` | Helped format this structured summary from team milestones. | Reviewed and edited by Team Agent Tech for accuracy before submission. |

---

*Full chat transcripts are available on request.*