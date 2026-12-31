# Causal World Models in JEPA (`ACE-JEPA` & `BACE-JEPA`)

[![ACE-JEPA](https://img.shields.io/badge/Paper%201-ACE--JEPA%20(MDPs)-00796B.svg)](https://github.com/michielkosters/ace-jepa)
[![BACE-JEPA](https://img.shields.io/badge/Paper%202-BACE--JEPA%20(POMDPs)-1565C0.svg)](https://github.com/michielkosters/bace-jepa)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)

A minimal, mathematically grounded research program resolving the foundational failure modes of **decoder-free, reward-free, slot-free, EMA-free Joint-Embedding Predictive Architectures (JEPAs)** across all three tiers of physical causality.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://github.com/michielkosters/ace-jepa">
        <img src="https://raw.githubusercontent.com/michielkosters/ace-jepa/main/paper/ace_jepa_demo.gif" width="100%" alt="ACE-JEPA 3D OGBench-Cube + DAVIS-2017 Demo" />
      </a>
      <br />
      <b>Paper 1: <a href="https://github.com/michielkosters/ace-jepa">ACE-JEPA</a> (12 Lines, MDPs)</b><br />
      <sub>Live 3D visual MPC on OGBench-Cube + DAVIS-2017 dynamic videos</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://github.com/michielkosters/bace-jepa">
        <img src="https://raw.githubusercontent.com/michielkosters/bace-jepa/main/paper/bace_jepa_demo.gif" width="100%" alt="BACE-JEPA Behind-Pillar Belief Tracking Demo" />
      </a>
      <br />
      <b>Paper 2: <a href="https://github.com/michielkosters/bace-jepa">BACE-JEPA</a> (15 Lines, POMDPs)</b><br />
      <sub>Live 32×32 RGB behind-pillar belief tracking amid giant distractors</sub>
    </td>
  </tr>
</table>

---

## At-a-Glance Scorecard (All 3 Causal Tiers)

| Method | Tier 1 *(Agent)* | Tier 2 *(Hazards & Objects)* | Tier 3 *(Hidden Physics & Occlusion)* | Distractor Rejection | Real-World `DROID` `224×224` *(Vis / Occ 7-DoF)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LeWM` / `RNN-LeWM`** *(Forward SIGReg)* | ❌ `0.27` LG / `0.027` Push-T | ❌ `-0.128` Push-T / `0.021` Haz. | ❌ `-0.019` Gain / `1.0%` RGB MPC | ❌ `R²(d) = 1.00` | `0.233 / 0.167` |
| **`Pixel-Recon RSSM`** *(Decoder)* | ❌ Pixel-area bias | ❌ Pixel-area bias | ❌ `0.5%` RGB MPC | ❌ `R²(d) = 0.996` | — |
| **`Naive-Rec-ACE`** *($b_t \to b_{t+k}$)* | ❌ `99.4%` obs-blind | ❌ `0.5%` RGB MPC | ❌ `-0.006` Gain / `-0.079` Occ | ⚠️ Copies $a_t$, not $o_t$ | `0.324 / 0.167` |
| **[`ACE-JEPA`](https://github.com/michielkosters/ace-jepa)** *(Paper 1, 12 lines)* | ✅ **`1.000`** LG / **`0.961`** Push-T | ✅ **`+0.465`** Haz. / **`4.16×`** T2 | ⚠️ Memoryless (`0.227` / `27.1%` MPC) | ✅ **`R²(d) = 0.000`** | **`0.374`** *(Clean)* / `-0.009` |
| **[`BACE-JEPA`](https://github.com/michielkosters/bace-jepa)** *(Paper 2, 15 lines)* | ✅ **`0.989`** RGB / **`0.750`** 3D | ✅ **`0.991`** 4-st / **`1.285`** 3D MPC | ✅ **`0.951`** Gain / **`42.2%`** RGB MPC | ✅ **`R²(d) = -0.010`** | ✅ **`0.361 / 0.231`** (**`3.3×`** Occ Arm) |

---

## The 3-Tier Causal World-Model Ladder

| Paper | Setting | Fundamental Dilemma Solved | Core Mechanism | Causal Tiers Recovered | Code & PDF |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **[`ACE-JEPA`](https://github.com/michielkosters/ace-jepa)** | **MDPs** *(Fully Observable)* | **Predictability–Controllability Dilemma:** Forward JEPAs (`LeWM`, `Flow-JEPA`) fill full rank with slow distractors; inverse-dynamics (`ACRO`, `Action-NCE`) drop exogenous hazards; pixel decoders (`Iso-Dream`) suffer pixel-area bias. | **12-line drop-in:** Counterfactual action InfoNCE routed through the frozen forward predictor's own Euclidean energy + smooth scale-free self-gated Gaussian IB. | **Tier 1** *(Agent)* + **Tier 2** *(Visible Hazards & Contact Objects)* | [Repo](https://github.com/michielkosters/ace-jepa) · [PDF](https://github.com/michielkosters/ace-jepa/blob/main/paper/main.pdf) |
| **[`BACE-JEPA`](https://github.com/michielkosters/bace-jepa)** | **POMDPs** *(Partially Observable)* | **History–Leakage Dilemma:** Sequence forward JEPAs (`RNN-LeWM`) compound the predictability shortcut; `Pixel-Recon RSSM` wastes capacity on clutter; symmetric recurrent action-contrast ($b_t \to b_{t+k}$) suffers **Catastrophic Action-Leakage** (`99.4%` obs-blind / `33,500×` pixel-sensitivity collapse). | **15-line drop-in:** Strictly action-free observation targets $y_{t+k} = E_\theta(o_{t+k})$ + 1-line Residual Belief $b_t = [y_t, M_\psi(y_{0:t}, a_{0:t-1})]$ + belief-space counterfactual rollout. | **Tier 1** + **Tier 2** + **Tier 3** *(Invisible Physics & Occluded Object Permanence)* | [Repo](https://github.com/michielkosters/bace-jepa) · [PDF](https://github.com/michielkosters/bace-jepa/blob/main/paper/main.pdf) |

> **Unified View:** `BACE-JEPA` strictly generalizes `ACE-JEPA` to partially observable worlds—setting memory $m_t = 0$ (or `t_anchor = 0`) recovers `ACE-JEPA` identically, while keeping $m_t$ active unlocks Tier-3 hidden physics and occlusion tracking with zero pixel decoders, zero system-ID labels, zero auxiliary inverse heads, and zero EMA.

---

## Unified Headline Results (All Backed by Raw Multi-Seed JSONs)

### Paper 1 — [`ACE-JEPA`](https://github.com/michielkosters/ace-jepa) (Markovian MDPs: Tier 1 + Tier 2)

| Benchmark Regime | `LeWM` (SIGReg) | `ACRO` (InvDyn) | `Action-NCE + IB` | **`ACE-JEPA` (12 Lines)** |
| :--- | :---: | :---: | :---: | :---: |
| **Linear-Gaussian MDP** (`c / e / d` $R^2$) | `0.27 / 0.74 / 1.00` | — | — | **`1.000 / 1.000 / 0.000`** |
| **Hazard Arena** (Tier-2 Sel. / MPC) | `-1.004 / 14.7%` | `+0.133 / 100.0%` | `+0.252 / 99.3%` | **`+0.465 / 100.0%`** |
| **3D MuJoCo `Swimmer-v5` + Hazard** (5s, Haz. $R^2$ / MPC) | `0.021 / 1.448` | `0.179 / 1.189` | — | **`0.418 / 1.100`** ($p=0.0044$) |
| **`Push-T` `224×224` Natural-Video** (Pusher / T-Block / MPC) | `0.027 / -0.128 / 16.4%` | `0.073 / -0.012 / 17.1%` | `0.231 / 0.085 / 20.0%` | **`0.961 / 0.355 / 41.3%`** (**`4.16×`** T2) |
| **Official `OGBench-Cube` + DAVIS-2017** (3D Causal Mass / MPC) | `25.7% / 21.4%` | `26.7% / 28.4%` | `39.5% / 70.1%` | **`46.1%` (best) / `60.6%`** (**`2.83×`** LeWM) |
| **Real-World `DROID` `224×224`** (6-DoF Arm / Full / Rank@1) | `0.166 / 0.147 / 3.1%` | — | `0.284 / 0.258 / 12.0%` | **`0.422 / 0.374 / 12.0%`** (**`2.54×`** LeWM) |

### Paper 2 — [`BACE-JEPA`](https://github.com/michielkosters/bace-jepa) (Partially Observable POMDPs: Tier 1 + Tier 2 + Tier 3)

| Benchmark Regime (3 Seeds, Matched Capacity) | `RNN-LeWM` | `Naive-Rec-ACE` | `Memless-ACE` (`ACE-JEPA`) | **`BACE-JEPA` (15 Lines)** |
| :--- | :---: | :---: | :---: | :---: |
| **Hidden Gain POMDP** (Tier-3 $R^2(u)$ / $R^2(d)$ / CtrlErr) | `-0.019 / 0.744 / 68.85` | `-0.006 / 0.048 / 4.43` | `0.227 / 0.151 / 1.37` | **`0.951 / -0.010 / 0.226`** ($p=4.7{\times}10^{-6}$) |
| **Leak-Free Zero-Mean Wind** ($R^2(w)$ / 4-Step / CtrlErr) | `-0.055 / -0.010 / 41.44` | — | `0.329 / 0.697 / 0.358` | **`0.983 / 0.991 / 0.041`** (**`8.7×`** ctrl) |
| **`32×32` RGB Pillar + Giant Orb** (Occ / Wind / Visual MPC) | `-0.163 / 0.027 / 1.0%` | `-0.079 / -0.022 / 0.5%` | `0.355 / 0.672 / 27.1%` | **`0.598 / 0.865 / 42.2%`** (`Pixel-RSSM`: `0.5%`) |
| **3D MuJoCo `Swimmer` + DAVIS-2017** (Pose / Tier-3 Bias / MPC) | `0.155 / -0.043 / 2.467` | `0.234 / -0.004 / 1.800` | `0.760 / 0.442 / 1.441` | **`0.750 / 0.502 / 1.285`** ($p<10^{-3}$ vs rec.) |
| **Real-World `DROID` `224×224` Occluded** (Occ Arm / Occ 7-DoF / Vis 7-DoF) | `0.035 / 0.167 / 0.233` | `0.034 / 0.167 / 0.324` | `-0.009 / -0.009 / 0.273` | **`0.114 / 0.231 / 0.361`** (**`3.3×`** rec. Arm) |
| **95% Policy-Confounded & $H=12$** (Conf. $R^2(u)$ / $H{=}12$ Rollout) | — | — | `0.183 / —` | **`0.964 / 0.990`** *(2L Transformer: `0.832`)* |

---

## Drop-In Install

```bash
# Paper 1 — Markovian MDPs (12 lines)
pip install git+https://github.com/michielkosters/ace-jepa.git

# Paper 2 — Partially Observable POMDPs (15 lines)
pip install git+https://github.com/michielkosters/bace-jepa.git
```

## AI Assistance Disclosure

Both papers and repositories—including literature synthesis, theoretical derivation, experimental implementation, adversarial refereeing, and manuscript drafting—were developed with the assistance of **Gemini Neon**, with all empirical results executed and verified on local Apple Silicon (MPS) and Google Colab Tesla T4 GPU hardware.
