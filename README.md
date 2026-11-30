# Robotis OP3 Humanoid Walking & Push-Recovery Controller

**Team:** Agent Tech  
Closed-loop 500 Hz model-based controller for the **Robotis OP3** (`3.15 kg`, 20 position-controlled joints) in MuJoCo (`mujoco==4.0.1`). Developed for the **Neurotech & Robotics Hackathon 2026 (Track 2 — Theme 1: Humanoid Robot Walking Simulation)**.

---

## 1. Environment Setup

Requires **Python 3.11+** (tested on `3.12.2`) with `uv`:

```powershell
uv sync   # or activate existing .venv:
# .venv\Scripts\Activate.ps1
```

Core dependencies: `mujoco==4.0.1`, `numpy`, `matplotlib` (plus `pillow` / `ffmpeg` only if re-rendering offscreen demo videos).  
The official `mujoco_menagerie/robotis_op3/scene.xml` model, masses, friction, actuator limits, and `2 ms` timestep are completely unmodified.

---

## 2. Repository Layout

```text
├── README.md                 # Setup and test run instructions (this file)
├── AI_LOG.md                 # Transparent log of AI tool usage & verification
├── report.html / REPORT.pdf  # 4-page technical report (architecture, tuning, results, failure analysis)
├── mujoco_menagerie/         # Unmodified Robotis OP3 MJCF & meshes
├── src/
│   ├── config.py             # ControlConfig dataclass — all tunable parameters in one place
│   ├── op3_model.py          # OP3ModelInfo: actuator mapping, link geometry, IMU/body-vel readers
│   ├── ik.py                 # Analytical 6-DOF closed-form leg IK (0.00 mm FK error)
│   ├── gait.py               # WalkGait: double-support phase gait, smoothstep swing, heading lock/turns
│   └── controller.py         # OP3Controller: reset() / step() at 500 Hz (L1–L4 modes + rate limiting)
├── tests/
│   ├── inspect_op3.py        # Inspects actuator axes/limits & measured link lengths
│   ├── test_ik.py            # Verifies analytical 6-DOF leg IK against MuJoCo FK
│   ├── tuner_l1.py           # Interactive Tkinter + MuJoCo live slider tuner for Level 1
│   ├── test_l1_local.py      # Level 1 test (0.4 m/s fwd/bwd pushes + 5 s L/R foot lifts)
│   ├── test_l2_local.py      # Level 2 test (3 m walk at 0.10 m/s, drift, hop check, 5 s stop)
│   ├── test_l3_local.py      # Level 3 tests (a: 90° course, b: 0.2 m/s side pushes, c: 0.25 m/s fast walk)
│   └── test_l4_local.py      # Level 4 tests (a: 1.5 cm bumps, b: 5° slope, c: 0.7 m/s recovery stepping)
└── results/
    ├── logs/                 # Saved CSV telemetry and test result logs (*.txt)
    ├── plots/                # Generated telemetry & trajectory plots (*.png)
    └── videos/               # Demo videos (<= 60 s each) per claimed level (*.mp4)
```

---

## 3. How to Run Each Level's Test

Replace `uv run python` with `.venv\Scripts\python.exe` if running directly from the virtual environment.

### Kinematics Sanity Check
```powershell
uv run python -m tests.inspect_op3
uv run python -m tests.test_ik
```

### Level 1 — Balance & Single-Foot Hold
* **Headless test (seeds 1, 2, 3):**
  ```powershell
  uv run python -m tests.test_l1_local 1 2 3
  ```
* **Live 3D interactive viewer** (click **Run Auto L1** in the control window):
  ```powershell
  uv run python -m tests.tuner_l1
  ```

### Level 2 — 3 m Walk & 5 s Stop
* **Headless test (seeds 1, 2, 3):**
  ```powershell
  uv run python -m tests.test_l2_local 1 2 3
  ```
* **3D viewer:**
  ```powershell
  uv run python -m tests.test_l2_local 1 --view
  ```

### Level 3 — Steer and Resist (`a`, `b`, `c`)
* **Headless (all 3 sub-tests):**
  ```powershell
  uv run python -m tests.test_l3_local
  ```
* **3D viewer (individual sub-tests):**
  ```powershell
  uv run python -m tests.test_l3_local a --view   # L3a: 2 m fwd -> 90 deg left spot-turn -> 1 m fwd -> stop
  uv run python -m tests.test_l3_local b --view   # L3b: 3 m walk with 0.2 m/s sideways pushes every 4 s
  uv run python -m tests.test_l3_local c --view   # L3c: 0.25 m/s fast walk (3 m within 20 s)
  ```

### Level 4 — Stretch (`a`: rough ground, `b`: 5° slope, `c`: 0.7 m/s pushes — requires any 2 of 3)
* **Headless (all 3 sub-tests):**
  ```powershell
  uv run python -m tests.test_l4_local
  ```
* **3D viewer (passing sub-tests `b` and `c`):**
  ```powershell
  uv run python -m tests.test_l4_local b --view   # L4b: 2 m up 5-deg slope
  uv run python -m tests.test_l4_local c --view   # L4c: standing 0.7 m/s fwd/bwd pushes with stepping
  uv run python -m tests.test_l4_local a --view   # L4a: 1.5 cm rough ground (currently failing; see report)
  ```

---

## 4. Controller Interface (`OP3Controller`)

`OP3Controller(model, cfg=None)` in [src/controller.py](src/controller.py) exposes:
* `reset()` — resets gait phase, smoothers, and push-recovery state.
* `step(model, data, cmd=None) -> np.ndarray` — called every `2 ms` (`500 Hz`); reads `cmd` keys `vx`, `vy`, `yaw_rate`, and `lift_foot` (`"left"`, `"right"`, or `None`) and returns the 20-element position target vector clamped to actuator bounds and joint velocity limits.

---

## 5. Summary of Verified Local Results

Saved logs are in `results/logs/` (`ik_results.txt`, `l1_results.txt`–`l4_results.txt`), plots in `results/plots/`, and `<= 60 s` videos in `results/videos/`:

| Level | Status | Key Local Test Metrics |
|---|---|---|
| **IK** | **PASSED** | `0.00 mm` error on all 6 left/right target poses |
| **L1 — Balance** | **PASSED (3/3)** | Survives `0.4 m/s` fwd/bwd pushes; `L_hold = 7.05 s`, `R_hold = 7.05 s` (`>= 5 s`) |
| **L2 — Walk** | **PASSED (3/3)** | `3.03 m` in `28.3 s` (`<= 40 s`), `0.037 m` drift (`<= 0.3 m`), `L:34/R:33` steps, `max_air = 0 ms`, clean `5 s` stop |
| **L3a — Course** | **PASSED** | Ends `(2.12, 1.02)`, `0.122 m` error (`<= 0.3 m`) in `37.4 s` (`<= 90 s`) |
| **L3b — SidePush** | **PASSED (3/3)** | `22.7 s / 23.1 s / 25.1 s` (`<= 60 s`); verified `30/30` seeds (`22.7–28.3 s`) |
| **L3c — FastWalk** | **PASSED** | `3.00 m` in `12.6 s` (`avg = 0.239 m/s >= 0.15 m/s`) |
| **L4 — Stretch (2/3)** | **PASSED (L4b + L4c)** | **L4b (5° slope):** `2.00 m` in `25.8 s`; **L4c (0.7 m/s):** `3/3` (`20/20` seeds); **L4a (rough):** `0/3` (fails) |
