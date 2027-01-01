# Causal World Models in JEPA (`ACE-JEPA`, `BACE-JEPA` & `Causal-JEPA`)

> 🌐 **Main Index & Live 60-FPS Neural Demos:** **[https://michielkosters.github.io/jepa](https://michielkosters.github.io/jepa)**  
> ⭐ **Start here for code:** [**`causal-jepa`**](https://github.com/michielkosters/causal-jepa) *(Paper 3 — the unified main PyTorch package)*

[![Project Website](https://img.shields.io/badge/🌐%20Live%20Website-michielkosters.github.io%2Fjepa-00f5d4.svg)](https://michielkosters.github.io/jepa)
[![Play S-Maze Live](https://img.shields.io/badge/🧭%20Play%20Live-S--Maze%20Quasimetric-34d399.svg)](https://michielkosters.github.io/jepa/smaze.html)
[![Play Drone Live](https://img.shields.io/badge/🚀%20Play%20Live-2D%20Rocket%20Drone-00bfa5.svg)](https://michielkosters.github.io/jepa/drone.html)
[![Causal-JEPA CI](https://github.com/michielkosters/causal-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/michielkosters/causal-jepa/actions/workflows/ci.yml)
[![ACE-JEPA CI](https://github.com/michielkosters/ace-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/michielkosters/ace-jepa/actions/workflows/ci.yml)
[![BACE-JEPA CI](https://github.com/michielkosters/bace-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/michielkosters/bace-jepa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)

This repository is the **main index and overview hub** for our **three-paper open-source JEPA research program** resolving five core structural dilemmas in **decoder-free, reward-free, slot-free, EMA-free Joint-Embedding Predictive Architectures**:

| Repository | Paper / Scope | Key Contribution | Status |
| :--- | :--- | :--- | :---: |
| **[`michielkosters/jepa`](https://github.com/michielkosters/jepa)** *(this repo)* | **Main Index & Live 60-FPS Portal** | Overview, comparison tables, 6 playable browser demos (`michielkosters.github.io/jepa`) | **Start Here** |
| **[`michielkosters/causal-jepa`](https://github.com/michielkosters/causal-jepa)** | **Paper 3 — `Causal-JEPA` (Unified Main Package)** | Unifies `BACE` + Cross-Fitted DML Backdoor/Lag + Additive Smooth CRPS V-Stat + `H-ACE` + 10-line Max-ReLU Quasimetric | **Main Codebase (`9/9` CI)** |
| **[`michielkosters/ace-jepa`](https://github.com/michielkosters/ace-jepa)** | **Paper 1 — `ACE-JEPA` (MDPs)** | Resolves the **Predictability–Controllability Dilemma** via Action-Counterfactual Energy | Archived Paper 1 |
| **[`michielkosters/bace-jepa`](https://github.com/michielkosters/bace-jepa)** | **Paper 2 — `BACE-JEPA` (POMDPs)** | Resolves the **History–Leakage Dilemma** via Asymmetric Action-Free Targets + 1-line Residual Belief | Archived Paper 2 |

<table>
  <tr>
    <td align="center" width="33.3%">
      <a href="https://michielkosters.github.io/jepa/smaze.html">
        <img src="https://raw.githubusercontent.com/michielkosters/causal-jepa/main/assets/smaze_geodesic_demo.gif" width="100%" alt="Causal-JEPA 2-Wall S-Maze Geodesic Planning" />
      </a>
      <br />
      <b>Paper 3: <a href="https://github.com/michielkosters/causal-jepa">Causal-JEPA</a> (Unified)</b><br />
      <sub>2-Wall S-Maze + Slow Distractors: <b>0% → 100.0%</b> (<a href="https://michielkosters.github.io/jepa/smaze.html">Play Live @ 60 FPS</a>)</sub>
    </td>
    <td align="center" width="33.3%">
      <a href="https://github.com/michielkosters/causal-jepa">
        <img src="https://raw.githubusercontent.com/michielkosters/causal-jepa/main/assets/metaworld_cem_demo.gif" width="100%" alt="Causal-JEPA Official Meta-World v3 Visual CEM" />
      </a>
      <br />
      <b>Paper 3: Official Meta-World v3</b><br />
      <sub>Fixed-offline Shifted-Goal Visual CEM (<code>64²</code> CNN &amp; <code>224²</code> DINOv2 on L4 GPU)</sub>
    </td>
    <td align="center" width="33.3%">
      <a href="https://michielkosters.github.io/jepa/drone.html">
        <img src="https://raw.githubusercontent.com/michielkosters/bace-jepa/main/paper/drone_ring_hunter_30fps.gif" width="100%" alt="BACE-JEPA 30-FPS Blindfolded 2D Rocket Drone (40 vs 1 Rings)" />
      </a>
      <br />
      <b>Paper 2: <a href="https://github.com/michielkosters/bace-jepa">BACE-JEPA</a> (POMDPs)</b><br />
      <sub>Blindfolded 2D Rocket Drone: <b>40 vs 1 Rings</b> (<a href="https://michielkosters.github.io/jepa/drone.html">Play Live @ 60 FPS</a>)</sub>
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
| **[`Causal-JEPA`](https://github.com/michielkosters/causal-jepa)** *(Unified, Paper 3 — Main)* | Strong (`0.998`) | Offline Meta-World (`224²` DINOv2) | `BACE` + DML + CRPS + `H-ACE+Q` | Cancels policy-conf., shake & slow | Structural ($\partial y/\partial a \equiv 0$) | **`53–665×↓`** 3-step MSE (`DROID`) |

*\*Tier-2 exogenous hazards are benchmarked in Paper 1 (`ACE-JEPA`); Tier-3 hidden physics and occlusion in Paper 2 (`BACE-JEPA`); offline policy confounding, transient camera shake, multimodal stochasticity, slow distractors, and Official Meta-World v3 (`64²` CNN & `224²` DINOv2-Small on NVIDIA L4 GPU) in Paper 3 (`Causal-JEPA`). **Scope & Limitations:** Experiments run on Apple Silicon MPS and Google Colab T4/L4 GPUs (3–5 seeds, 98 DROID episodes); independent replication and 10,000+ real-robot episode scaling remain open work.*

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

### Paper 3 — [`Causal-JEPA`](https://github.com/michielkosters/causal-jepa) (Unified Main Package: `BACE` + DML Backdoor/Lag + Additive CRPS + `H-ACE + MaxReLU-Q`)

```python
# Exact core additions on top of BACE-JEPA (full package: causal_jepa/loss.py):
# 1. Axis 2 — Cross-Fitted DML Backdoor Negatives (alpha = clip(R^2_OOF, 0, 1))
a_prop = mu_oof[:, None] + std_oof[:, None] * (a0 - mu_oof)[neg_idx]   # residual-matched under q_OOF(a|x)
a_neg0 = torch.where(torch.rand(B, K, 1, device=a0.device) < alpha, a_prop, a0[neg_idx])

# 2. Axis 3 — Additive Coordinate-wise Smooth CRPS (V-statistic, strictly proper on M particles)
def additive_crps_vstat(particles, target, eps=1e-3):                  # particles: (..., M, D)
    term1 = torch.sqrt((particles - target.unsqueeze(-2)).pow(2) + eps**2).mean(dim=-2)
    diff  = particles.unsqueeze(-2) - particles.unsqueeze(-3)          # (..., M, M, D)
    term2 = 0.5 * torch.sqrt(diff.pow(2) + eps**2).mean(dim=(-2, -3))  # 1/(2M^2) V-statistic
    return (term1 - term2).sum(dim=-1)                                 # additive -> exact distractor cancel

# 3. Axis 4 — 10-Line Non-Saturating Max-ReLU Quasimetric Head (MRN / IQE-inspired)
def max_relu_quasimetric(u1, u2):                                      # u1, u2: (..., n_groups, group_size)
    return F.relu(u1 - u2).max(dim=-1).values.mean(dim=-1)             # d(z,z)=0 & triangle inequality!

# Drop-in call: pip install git+https://github.com/michielkosters/causal-jepa.git
loss, metrics = causal_jepa_loss(obs_enc, belief_enc, dyn_pred, readout, x_seq, a_seq,
                                 t_anchor=t_anc, n_neg=31, lag=1, mu_oof=mu_oof, std_oof=std_oof, alpha_dml=alpha)
```

> **Unified View:** **`Causal-JEPA`** (`michielkosters/causal-jepa`) is the unified drop-in implementation of all three papers: setting `belief_enc=None, lag=0, M=1, alpha_dml=0` reduces it to `ACE-JEPA` (Paper 1); enabling `belief_enc` recovers `BACE-JEPA` (Paper 2); enabling `alpha_dml` + `lag=1` + `M>1` Additive CRPS + `H-ACE + MaxReLU-Q` unlocks all four orthogonal axes.

---

## Verified Multi-Seed Results (Backed by Raw JSONs in Each Repo)

### Paper 3 — [`Causal-JEPA`](https://github.com/michielkosters/causal-jepa) (Unified Magnum Opus, 3 Seeds, MPS & NVIDIA L4 GPU)

| Benchmark (3 Seeds) | Key Baselines | **`Causal-JEPA` (Ours)** | Margin |
| :--- | :--- | :--- | :---: |
| **Policy Confounding + Camera Shake (`32²` RGB)** | `IDM`: orb `0.857`, shake `0.957`; `ACE`: `0.312 / 0.923` | $R^2_s{=}$**`0.998`**, orb **`0.096`**, shake **`0.478`**, OOD **`0.009`** | **`8.9×↓` orb · `2.9×↓` OOD** |
| **Stochastic Pinball + 9× Orb (`32²` RGB)** | `ACE`: OffMan `0.968`, $H{=}4$ ED `0.817`; `WTA`: `0.165 / 0.909` | $R^2{=}$**`0.930`**, OffMan **`0.186`**, $H{=}4$ ED **`0.298`** | **`5.2×↓` vs ACE · `2.7×↓` $H{=}4$** |
| **2-Wall S-Maze + Slow Distractors (`32²` RGB)** | `H-LeWM+Q`: `1.7%`; `Flat ACE+Q`: `0.0%` | $R^2{=}$**`0.962`**, 48-Roll **`0.850`**, **Plan `100.0%` (60/60)** | **`0% → 100%`** |
| **Official Meta-World v3 (`224²` `DINOv2`, L4 GPU)** | 3-task mean CEM: `LeWM 0.109`, `A²-JEPA Off. 0.100` | **`ACE 0.080` / `Causal-JEPA 0.082`** (`window` **`2×`** better vs `A²`) | **`18–25%↓` 3-task CEM** |
| **Official Meta-World v3 (`64²` CNN, 4 tasks + DAVIS)** | 4-task mean CEM: `LeWM 0.220`, `A²-JEPA Off. 0.204` | **`ACE 0.161` / `Causal-JEPA 0.166`** (wins all 4 tasks) | **`4.0×` ActCos (`window`)** |
| **Real-World `DROID-100` (`224²` `DINOv2`, L4 GPU)** | `LeWM`: `-0.080` (`96.0` MSE); `A²-JEPA Off.`: `-0.059` (`776.6`) | **`ACE +0.209` (`1.17`) / `Causal-JEPA +0.140` (`1.81`)** | **`53–665×↓` 3-step MSE** |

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
- **Browser demos:** `1.4K–29K` exported float parameters (`91 KB–2.0 MB` JSON), running live at 60 FPS in plain JS.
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

@misc{kosters2026causaljepa,
  author = {Kosters, Michiel},
  title  = {Causal-JEPA: Unifying State, History, Interventional Action, Stochastic Risk, and Hierarchical Planning in Decoder-Free World Models},
  year   = {2026},
  url    = {https://github.com/michielkosters/causal-jepa}
}
```

## AI Assistance Disclosure

All three papers and repositories—including literature synthesis, theoretical derivation, experimental implementation, adversarial refereeing, and manuscript drafting—were developed with the assistance of **Gemini Neon**, with all empirical results executed and verified on local Apple Silicon (MPS) and Google Colab Tesla T4 / NVIDIA L4 GPU hardware.
