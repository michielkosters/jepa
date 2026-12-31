# Causal World Models in JEPA (`ACE-JEPA` & `BACE-JEPA`)

> 🌐 **Live Interactive Project Website & 60-FPS Neural Demos:** **[https://michielkosters.github.io/jepa](https://michielkosters.github.io/jepa)**

[![Project Website](https://img.shields.io/badge/🌐%20Live%20Website-michielkosters.github.io%2Fjepa-00f5d4.svg)](https://michielkosters.github.io/jepa)
[![Play Live Game](https://img.shields.io/badge/🚀%20Play%20Live-2D%20Rocket%20Drone-00bfa5.svg)](https://michielkosters.github.io/jepa/drone.html)
[![ACE-JEPA CI](https://github.com/michielkosters/ace-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/michielkosters/ace-jepa/actions/workflows/ci.yml)
[![BACE-JEPA CI](https://github.com/michielkosters/bace-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/michielkosters/bace-jepa/actions/workflows/ci.yml)
[![Paper 1: ACE-JEPA](https://img.shields.io/badge/Paper%201-ACE--JEPA%20(MDPs)-00796B.svg)](https://github.com/michielkosters/ace-jepa)
[![Paper 2: BACE-JEPA](https://img.shields.io/badge/Paper%202-BACE--JEPA%20(POMDPs)-1565C0.svg)](https://github.com/michielkosters/bace-jepa)
[![Paper 3: Causal-JEPA](https://img.shields.io/badge/Paper%203-Causal--JEPA%20(Unified)-6D28D9.svg)](https://github.com/michielkosters/causal-jepa)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)

A minimal, mathematically grounded two-paper program targeting the **Predictability–Controllability** and **History–Leakage** dilemmas in **decoder-free, reward-free, slot-free, EMA-free Joint-Embedding Predictive Architectures (JEPAs)**.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://github.com/michielkosters/ace-jepa">
        <img src="https://raw.githubusercontent.com/michielkosters/ace-jepa/main/paper/ace_jepa_demo.gif" width="100%" alt="ACE-JEPA 3D OGBench-Cube + DAVIS-2017 Demo" />
      </a>
      <br />
      <b>Paper 1: <a href="https://github.com/michielkosters/ace-jepa">ACE-JEPA</a> (MDPs)</b><br />
      <sub>Live 3D visual MPC on OGBench-Cube + DAVIS-2017 dynamic videos</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://michielkosters.github.io/jepa/drone.html">
        <img src="https://raw.githubusercontent.com/michielkosters/bace-jepa/main/paper/drone_ring_hunter_30fps.gif" width="100%" alt="BACE-JEPA 30-FPS Blindfolded 2D Rocket Drone (40 vs 1 Rings)" />
      </a>
      <br />
      <b>Paper 2: <a href="https://github.com/michielkosters/bace-jepa">BACE-JEPA</a> (POMDPs)</b><br />
      <sub>30-FPS Blindfolded 2D Rocket Drone: <b>40 vs 1 Rings</b> (<a href="https://michielkosters.github.io/jepa/drone.html">Play Live at 60 FPS</a>)</sub>
    </td>
  </tr>
</table>

---

## Comparison Summary Across Controlled Benchmarks

| Method | Tier 1 *(Agent)* | Tier 2 *(Visible Hazards & Contact)* | Tier 3 *(Hidden Physics & Occlusion)* | Distractor Rejection | Action-Leakage Risk | Occluded `DROID` *(98 eps)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LeWM` / `RNN-LeWM`** *(Forward SIGReg)* | Predictability shortcut | Degrades under clutter | Encodes distractors | Weak | None (`LeWM`) / Leaks $a_t$ (`RNN`) | `0.035` arm $R^2$ |
| **`Obs / Pixel-Recon RSSM`** *(Decoder)* | Pixel-area bias | Pixel-area bias | `0.5%` RGB MPC | Weak | Pixel target | Not tested |
| **`Naive-Rec-ACE`** *($b_t \to b_{t+k}$)* | `99.4%` obs-blind | Collapses | Action-leakage trap | Copies $a_t$ | Severe (`ActLeak=0.99`) | `0.034` arm $R^2$ |
| **[`ACE-JEPA`](https://github.com/michielkosters/ace-jepa)** *(Paper 1, MDPs)* | Strong | Tested (`4.16×` Push-T, `100%` Haz.) | Memoryless | Cancels indep. distractors | None (memoryless) | `-0.009` arm $R^2$ |
| **[`BACE-JEPA`](https://github.com/michielkosters/bace-jepa)** *(`ACE` + Residual Belief, Paper 2)* | Preserved via $y_t$ | Inherited via shared $y_t$* | Tested (`R²(u)=0.951`, `42.2%` RGB MPC) | Cancels indep. distractors | Structural ($\partial y/\partial a \equiv 0$) | **`0.114`** arm $R^2$ (`3.3×` rec.) |

*\*Tier-2 exogenous hazards are benchmarked in Paper 1 (`ACE-JEPA`); Tier-3 hidden physics and occlusion are benchmarked in Paper 2 (`BACE-JEPA`). **Scope & Limitations:** All experiments are small-scale (Apple Silicon MPS / single T4, 3–5 seeds, 98 DROID episodes with frozen DINOv2-Small) and self-reported; independent replication and larger-scale closed-loop manipulation benchmarks remain open work.*

---

## Short & Sweet: The Complete Drop-In Objectives

### Paper 1 — [`ACE-JEPA`](https://github.com/michielkosters/ace-jepa) (Fully Observable MDPs)

```python
from ace_jepa import ace_jepa_loss

# Core idea (see ace_jepa/loss.py): counterfactual action InfoNCE through frozen predictor
z_seq   = enc(x_seq.flatten(0, 1)).reshape(B, H + 1, D)
z_tilde = z_seq + sigma * torch.randn_like(z_seq)          # Gaussian IB channel

z_hat, loss_pred = z_tilde[:, 0].detach(), 0.0
for k in range(H):
    z_hat = pred(z_hat, a_seq[:, k])
    loss_pred += (z_hat - z_seq[:, k + 1].detach()).pow(2).sum(-1).mean() / H

with freeze_params(pred):
    a_all = cat_true_and_inbatch_negatives(a_seq, K)
    z_r, loss_cf, loss_anc = z_tilde[:, 0:1].expand(B, 1 + K, D), 0.0, 0.0
    for k in range(H):
        z_r = pred(z_r.reshape(-1, D), a_all[:, :, k].reshape(-1, A)).reshape(B, 1 + K, D)
        loss_cf  += F.cross_entropy(-(z_r - z_tilde[:, k + 1:k + 2]).pow(2).sum(-1) / tau, tgt) / H
        loss_anc += (z_r[:, 0] - z_seq[:, k + 1]).pow(2).sum(-1).mean() / H

g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + K)))
loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + (beta * g) * z_seq[:, 0].pow(2).sum(-1).mean()
```

### Paper 2 — [`BACE-JEPA`](https://github.com/michielkosters/bace-jepa) (`ACE` + Residual Belief for POMDPs)

```python
from bace_jepa import bace_jepa_loss

# Core idea (see bace_jepa/loss.py): action-free observation targets + residual causal belief b_t = [y_t, m_t]
y_all = obs_enc(x_seq.flatten(0, 1)).reshape(B, T, D_y)    # Strictly memoryless, action-free targets
b_t   = belief_enc(y_all[:, :t + 1], a_seq[:, :t])         # Residual belief: [y_t, GRU(y_{0:t}, a_{0:t-1})]
y_fut, a_fut = y_all[:, t + 1:], a_seq[:, t:]
y_tilde, b_tilde = y_fut + sigma_y * randn_like(y_fut), b_t + sigma_b * randn_like(b_t)

b_hat, loss_pred = b_tilde.detach(), 0.0
for k in range(H):
    b_hat = dyn_pred(b_hat, a_fut[:, k])
    loss_pred += (obs_readout(b_hat) - y_fut[:, k].detach()).pow(2).sum(-1).mean() / H

with freeze_params(dyn_pred, obs_readout):
    a_all = cat_true_and_inbatch_negatives(a_fut, K)
    b_r, loss_cf, loss_anc = b_tilde.unsqueeze(1).expand(B, 1 + K, D_b), 0.0, 0.0
    for k in range(H):
        b_r = dyn_pred(b_r.reshape(-1, D_b), a_all[:, :, k].reshape(-1, A)).reshape(B, 1 + K, D_b)
        y_r = obs_readout(b_r)
        loss_cf  += F.cross_entropy(-(y_r - y_tilde[:, k:k + 1]).pow(2).sum(-1) / tau, tgt) / H
        loss_anc += (y_r[:, 0] - y_fut[:, k]).pow(2).sum(-1).mean() / H

g = torch.sigmoid(20.0 * (0.90 - loss_cf.detach() / math.log(1 + K)))
loss = loss_pred + loss_cf + (lam_anc * g) * loss_anc + g * (beta_y * y_all.pow(2).sum(-1).mean() + beta_b * b_t.pow(2).sum(-1).mean())
```

> **Unified View:** `BACE-JEPA` extends `ACE-JEPA` to partially observable worlds—setting memory $m_t = 0$ (and `t_anchor = 0`) reduces `BACE-JEPA` to `ACE-JEPA` (up to frame-averaged rate regularization and readout), while keeping $m_t$ active unlocks Tier-3 hidden physics and occlusion tracking with zero pixel decoders, zero system-ID labels, zero auxiliary inverse heads, and zero EMA.

---

## Verified Multi-Seed Results (Backed by Raw JSONs in Each Repo)

### Paper 1 — [`ACE-JEPA`](https://github.com/michielkosters/ace-jepa) (Markovian MDPs: Tier 1 + Tier 2)

| Benchmark Regime | `LeWM` (SIGReg) | `ACRO` (InvDyn) | `Action-NCE + IB` | **`ACE-JEPA` (Ours)** |
| :--- | :---: | :---: | :---: | :---: |
| **Linear-Gaussian MDP** (`c / e / d` $R^2$) | `0.27 / 0.74 / 1.00` | — | — | **`1.000 / 1.000 / 0.000`** |
| **Hazard Arena** (Tier-2 Sel. / MPC) | `-1.004 / 14.7%` | `+0.133 / 100.0%` | `+0.252 / 99.3%` | **`+0.465 / 100.0%`** |
| **3D MuJoCo `Swimmer-v5` + Hazard** (5s, Haz. $R^2$ / MPC) | `0.021 / 1.448` | `0.179 / 1.189` | — | **`0.418 / 1.100`** ($p=0.0044$) |
| **`Push-T` `224×224` Natural-Video** (Pusher / T-Block / MPC) | `0.027 / -0.128 / 16.4%` | `0.073 / -0.012 / 17.1%` | `0.231 / 0.085 / 20.0%` | **`0.961 / 0.355 / 41.3%`** (**`4.16×`** T2) |
| **Official `OGBench-Cube` + DAVIS-2017** (3D Causal Mass / EE MPC) | `25.7% / 21.4%` | `26.7% / 28.4%` | `39.5% / 70.1%` | **`46.1%` (best) / `60.6%`** (**`2.83×`** LeWM) |
| **Real-World `DROID` `224×224`** (6-DoF Arm / Full / Rank@1) | `0.166 / 0.147 / 3.1%` | — | `0.284 / 0.258 / 12.0%` | **`0.422 / 0.374 / 12.0%`** (**`2.54×`** LeWM) |

### Paper 2 — [`BACE-JEPA`](https://github.com/michielkosters/bace-jepa) (Partially Observable POMDPs: Tier 1 + Tier 2 + Tier 3)

| Benchmark Regime (3 Seeds, Matched Capacity) | `RNN-LeWM` | `Naive-Rec-ACE` | `Memless-ACE` (`ACE-JEPA`) | **`BACE-JEPA` (Ours)** |
| :--- | :---: | :---: | :---: | :---: |
| **Hidden Gain POMDP** (Tier-3 $R^2(u)$ / $R^2(d)$ / CtrlErr) | `-0.019 / 0.744 / 68.85` | `-0.006 / 0.048 / 4.43` | `0.227 / 0.151 / 1.37` | **`0.951 / -0.010 / 0.226`** ($p=4.7{\times}10^{-6}$) |
| **Leak-Free Zero-Mean Wind** ($R^2(w)$ / 4-Step / CtrlErr) | `-0.055 / -0.010 / 41.44` | — | `0.329 / 0.697 / 0.358` | **`0.983 / 0.991 / 0.041`** (**`8.7×`** ctrl) |
| **`32×32` RGB Pillar + Giant Orb** (Occ / Wind / Visual MPC) | `-0.163 / 0.027 / 1.0%` | `-0.079 / -0.022 / 0.5%` | `0.355 / 0.672 / 27.1%` | **`0.598 / 0.865 / 42.2%`** (`Pixel-RSSM`: `0.5%`) |
| **3D MuJoCo `Swimmer` + DAVIS-2017** (Pose / Tier-3 Bias / MPC) | `0.155 / -0.043 / 2.467` | `0.234 / -0.004 / 1.800` | **`0.760`** `/ 0.442 / 1.441` | `0.750 / ` **`0.502 / 1.285`** |
| **Real-World `DROID` `224×224` Clean** (Full 7-DoF / Tgt Leak) | `0.228 (0.905)` | `0.267 (0.923)` | **`0.370`** `(-0.130)` | `0.333 (` **`-0.138`** `)` |
| **Real-World `DROID` `224×224` Occluded** (Occ Arm / Occ 7-DoF / Vis 7-DoF) | `0.035 / 0.167 / 0.233` | `0.034 / 0.167 / 0.324` | `-0.009 / -0.009 / 0.273` | **`0.114 / 0.231 / 0.361`** (**`3.3×`** rec. Arm) |
| **Closed-Loop Policy & $H=12$** (Policy $R^2(u)$ / $H{=}12$ Rollout) | — | — | `0.183 / —` | **`0.964 / 0.990`** *(2L Transformer: `0.832`)* |

---

## Small-Model Footprint & Runtime (Measured on Consumer Hardware)

These are compact, task-specific world models rather than general-purpose foundation models—dropping pixel decoders and autoregressive token generation keeps latent rollouts cheap enough to run locally on a laptop or live in a browser tab:

- **18.6K-param (`73 KB`) control `BACE-JEPA` (1 CPU thread):** `0.016 ms` belief step; `0.058 ms` for an 8-ray $H=6$ counterfactual rollout.
- **668K-param (`2.55 MB`) `64×64` RGB CNN `BACE-JEPA` (Apple Silicon MPS):** `0.153 ms` per CNN + belief step.
- **Browser demos:** `1.4K–5.9K` exported float parameters (`91–255 KB` JSON), running live at 60 FPS in plain JS.
- **Training:** `98`-episode `DROID` `224×224` (frozen `DINOv2-Small`) trains in `~2.3 min`/seed on laptop MPS.

*(VLAs and pixel-diffusion world models target a much broader problem—open-vocabulary semantics and video synthesis—at higher latency and memory; small decoder-free latent JEPAs are complementary as low-level dynamics/belief modules.)*

---

## Drop-In Install

```bash
# Paper 1 — Markovian MDPs
pip install git+https://github.com/michielkosters/ace-jepa.git

# Paper 2 — Partially Observable POMDPs
pip install git+https://github.com/michielkosters/bace-jepa.git

# Paper 3 — Unified Causal-JEPA (BACE + Cross-Fitted DML Backdoor + Additive CRPS + H-ACE)
pip install git+https://github.com/michielkosters/causal-jepa.git
```

## Citations

```bibtex
@misc{kosters2026acejepa,
  author = {Kosters, Michiel},
  title  = {ACE-JEPA: Resolving the Predictability--Controllability Dilemma via Action-Counterfactual Energy World Modeling},
  year   = {2026},
  url    = {https://github.com/michielkosters/ace-jepa}
}

@misc{kosters2026bacejepa,
  author = {Kosters, Michiel},
  title  = {BACE-JEPA: Resolving the History--Leakage Dilemma in Partially Observable World Models via Asymmetric Belief--Observation Counterfactual Energy},
  year   = {2026},
  url    = {https://github.com/michielkosters/bace-jepa}
}
```

## AI Assistance Disclosure

Both papers and repositories—including literature synthesis, theoretical derivation, experimental implementation, adversarial refereeing, and manuscript drafting—were developed with the assistance of **Gemini Neon**, with all empirical results executed and verified on local Apple Silicon (MPS) and Google Colab Tesla T4 GPU hardware.
