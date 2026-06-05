<div align="center">

# 🎯 Reinforcement Learning for Optimal Trade Execution

**A PPO agent that learns to liquidate a large order — validated against the closed-form Almgren–Chriss optimum, then beaten once it's given information AC structurally cannot use.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C?logo=pytorch&logoColor=white)
![Stable--Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.4-4B8BBE)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.0-0A0A0A)
![tests](https://img.shields.io/badge/tests-28%20passing-2ca02c)

</div>

---

## TL;DR

Optimal execution asks: *given `X` shares to sell over `N` time slices, how fast should you trade?* Sell too fast and you pay **market impact**; too slow and you're exposed to **price risk**. In a clean linear-impact / Gaussian-price world, **Almgren–Chriss (AC) is provably near-optimal**, so the project is built around a two-act narrative:

| Act | Claim | Result |
|---|---|---|
| **Phase 1 — Validation** | In the AC-optimal regime, RL should only *recover* AC. | ✅ RL matches AC to **< 0.5 bps** across the whole risk-aversion frontier. |
| **Phase 2 — Edge** | Add a weak order-book-imbalance signal AC can't exploit; RL should *beat* AC. | ✅ RL cuts implementation shortfall by **up to 13.4 bps**, significant at 95% CI. |

<div align="center">

![Efficient frontiers](assets/frontiers.png)

*Left: the RL frontier lies on top of AC's — the agent recovered the optimal policy (validation).
Right: with the predictive signal, RL reaches costs below AC's entire frontier (the edge).*

</div>

---

## Why this framing is defensible

> In a clean linear-impact, Gaussian-price world, **Almgren–Chriss is already near-optimal by construction.** A correct RL agent will mostly *recover* the AC trajectory. So the interesting science isn't "RL beats AC by X bps" — it's a clean experiment where the **mechanism** of any improvement is explainable.

1. **Validation first.** Matching AC proves the simulator, reward, and training loop are all correct — without this, any "win" is just a bug.
2. **Then a structural edge.** AC trades a *fixed, deterministic* schedule. It cannot react to a short-horizon **order-book-imbalance signal** that weakly predicts the next price move. The RL agent observes the signal and times its trades around it — capturing value AC has no mechanism to access.

---

## Results

### Phase 1 — RL recovers Almgren–Chriss

Trained one agent per risk-aversion `λ`, evaluated **out-of-sample on 2,000 held-out price paths**, each compared to AC **on the same path** (paired).

| λ | RL (bps) | AC (bps) | RL − AC | win-rate |
|---|---:|---:|---:|---:|
| 1e-7 | 19.54 | 19.33 | +0.21 | 47% |
| 3e-7 | 20.02 | 19.73 | +0.29 | 41% |
| 1e-6 | 22.46 | 22.00 | +0.46 | 34% |
| 3e-6 | 27.67 | 27.26 | +0.41 | 27% |
| 1e-5 | 38.14 | 38.05 | +0.09 | 36% |

Differences are **< 2% of cost** with win-rates near 50% — textbook "indistinguishable from optimal." The learned liquidation schedule traces AC's `sinh` decay:

<div align="center"><img src="assets/phase1_trajectory.png" width="560" alt="Phase 1 trajectory overlay"></div>

### Phase 2 — RL beats Almgren–Chriss with the signal

Same setup, but the mid-price now carries a weak AR(1) order-book-imbalance signal — it explains **~39% of the *next-slice* move variance** but is swamped by noise over the full horizon — included in the agent's observation.

| λ | RL (bps) | AC (bps) | RL − AC | 95% bootstrap CI | win-rate |
|---|---:|---:|---:|:--:|---:|
| 1e-7 | 17.26 | 20.14 | **−2.88** | [−4.52, −1.23] | 51% |
| 1e-6 | 16.77 | 22.64 | **−5.87** | [−8.61, −3.13] | 52% |
| **3e-6** | **14.27** | **27.70** | **−13.43** | **[−14.76, −12.13]** | **64%** |
| 1e-5 | 37.27 | 38.29 | **−1.02** | [−1.22, −0.82] | 56% |

<div align="center"><img src="assets/phase2_edge.png" width="640" alt="Phase 2 edge per lambda"></div>

The agent reaches a **minimum cost of 14.3 bps — below AC's best achievable cost (~18 bps)** — by repositioning inventory to trade into predictable moves. The honest trade-off: exploiting a signal requires holding/timing inventory, which adds variance, so the win is "lower cost than AC can reach," cleanest in the moderate-λ band.

---

## How it works

### The execution MDP

One parent order (sell `X` shares over `N` slices) = one episode.

```mermaid
flowchart LR
    O["State:<br/>time left · inventory left<br/>recent return · realized vol<br/>imbalance signal · spread"] --> A["Action a ∈ [-1,1]<br/>→ sell fraction (a+1)/2<br/>of remaining inventory"]
    A --> S["Simulator step:<br/>execute @ mid − temp impact<br/>apply permanent impact<br/>evolve mid (BM + signal)"]
    S --> R["Reward:<br/>−(cost increment + λ·σ²·q²)<br/>mean-variance shaped"]
    R --> O
    S -. "t = N: force-liquidate remainder" .-> T["Terminal:<br/>implementation shortfall"]
```

### Architecture

Clean separation between the **market simulator**, the **baselines**, the **agent**, and the **evaluation** — the price process and impact model are injected into the env, so swapping the clean ABM (Phase 1) for the signal process (Phase 2) is a one-line config change.

```mermaid
flowchart TD
    subgraph env["env/ — market simulator (Gymnasium)"]
        PP["price_process.py<br/>ABM · imbalance signal"]
        IM["impact_model.py<br/>permanent + temporary + fees"]
        EE["execution_env.py<br/>ExecutionEnv"]
        PP --> EE
        IM --> EE
    end
    subgraph base["baselines/"]
        AC["almgren_chriss.py<br/>closed form + frontier"]
        TW["twap_vwap.py"]
    end
    subgraph agent["agents/"]
        TR["train.py — SB3 PPO/SAC"]
        CF["config.yaml"]
    end
    subgraph eval["eval/"]
        WF["walk_forward.py — OOS"]
        MT["metrics.py — bps · paired bootstrap CI"]
        PL["plots.py"]
        CC["consistency_check.py — THE GATE"]
    end
    EE --> TR --> RUN["run_experiment.py"]
    EE --> WF --> RUN
    AC --> RUN
    IM --> CC
    AC --> CC
    RUN --> FIG["results/ → figures + results.json"]
```

### The reward

Dense, **mean-variance shaped** reward — each step contributes its slice of cost plus a risk penalty on remaining inventory `q`:

$$r_k = -\text{scale}\cdot\Big(\underbrace{n_k(S_0 - \tilde S_k)}_{\text{cost increment}} + \underbrace{\lambda\,\sigma^2 q_k^2}_{\text{risk penalty}}\Big)$$

Summed over an episode this equals $-(\,\mathbb{E}[\text{IS}] + \lambda\,\mathrm{Var}[\text{IS}]\,)$ — **exactly Almgren–Chriss's own objective** — so sweeping `λ` traces the efficient frontier you see above. The matching analytic cost is:

$$\mathbb{E}[\text{IS}] = \tfrac12\gamma X^2 + \epsilon X + \big(\tfrac{\eta}{\tau}-\tfrac{\gamma}{2}\big)\textstyle\sum_k n_k^2,\qquad \mathrm{Var}[\text{IS}] = \sigma^2\textstyle\sum_{k<N} q_k^2$$

with AC's optimal trajectory $x_j = X\,\dfrac{\sinh(\kappa(T-t_j))}{\sinh(\kappa T)}$ and the $\kappa\to0$ limit collapsing to **TWAP**.

---

## Validation: the AC ↔ simulator gate

Before training anything, the closed-form AC schedule is run **through the simulator** and checked against its analytic cost. This is the single most important correctness check in the project:

```
AC <-> simulator consistency  (N=50, sigma=0.1, paths=20000)
   lambda     kappa   E[IS] analytic   det sim IS   det relerr   std analytic    sim std   std relerr
  0.0e+00    0.0000      182500.00      182500.00     4.4e-14       402119.39   399912.26    5.5e-03
  1.0e-06    0.0649      213776.10      213776.10     6.5e-09       266243.15   265716.79    2.0e-03
  1.0e-05    0.2048      377397.44      377397.42     3.6e-08       140534.88   140658.98    8.8e-04
```

The deterministic rollout reproduces AC's analytic cost to **machine precision (~1e-14)**, and the Monte-Carlo std matches analytic √Var to **< 1%**. The simulator and AC use identical conventions. Reproduce with `python -m eval.consistency_check`.

---

## Quickstart

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make gate        # AC ↔ simulator consistency check (correctness gate)
make test        # 28 unit / invariant / consistency tests
make phase1      # train frontier in the clean regime → RL recovers AC
make phase2      # train frontier with the signal      → RL beats AC
make assets      # regenerate the README figures
```

<details>
<summary>…or without <code>make</code></summary>

```bash
python -m eval.consistency_check
pytest -q
python -m run_experiment --phase 1 --timesteps 1500000 --eval-episodes 2000
python -m run_experiment --phase 2 --timesteps 1500000 --eval-episodes 2000
python -m scripts.build_assets
```
</details>

Figures land in `results/phase{1,2}/figures/` and metrics in `results/phase{1,2}/results.json`.
The notebooks [`01_sanity.ipynb`](notebooks/01_sanity.ipynb) (eyeball the sim) and [`02_results.ipynb`](notebooks/02_results.ipynb) (load the figures) walk through everything interactively.

---

## Repo structure

```
rl-execution/
├── env/                     # market simulator (Gymnasium)
│   ├── execution_env.py     #   ExecutionEnv: state, step, mean-variance reward, terminal liquidation
│   ├── impact_model.py      #   permanent + temporary impact, transaction costs, analytic cost
│   ├── price_process.py     #   ABM mid-price; AR(1) order-book-imbalance signal
│   └── rollout.py           #   run a fixed schedule / trained policy through the env
├── baselines/
│   ├── almgren_chriss.py    # closed-form trajectory + analytic cost/variance + frontier
│   └── twap_vwap.py         # naive schedules (sanity floors)
├── agents/
│   ├── train.py             # Stable-Baselines3 PPO/SAC entrypoint
│   ├── config.yaml          # all env + impact + training + eval params
│   └── common.py            # config-driven env construction
├── eval/
│   ├── walk_forward.py      # strict out-of-sample evaluation harness
│   ├── metrics.py           # IS in bps, paired bootstrap CI, efficient-frontier points
│   ├── plots.py             # trajectory overlay, frontier, cost bars
│   └── consistency_check.py # AC ↔ simulator gate
├── tests/                   # 28 tests: env invariants, models, baselines, consistency
├── notebooks/               # 01_sanity, 02_results
├── scripts/build_assets.py  # render README figures
└── run_experiment.py        # end-to-end: train frontier → OOS eval → figures
```

---

## Key engineering decisions

The non-obvious choices that came out of debugging the training:

- **Symmetric `[-1, 1]` action space.** A Gaussian policy initializes near net-output 0; with a `[0, 1]` action that means "trade ≈ nothing," and low-λ agents got stuck in a *do-nothing-then-dump* trap. Re-centering so 0 ↦ "sell half of remaining" fixed it.
- **`reward_mode` (analytic vs realized).** The per-step shortfall is dominated ~8:1 by zero-mean price noise, which buries the learning signal at low λ. Phase 1 uses a **variance-reduced analytic reward** (provably the same optimum — see `tests/test_env.py`) so it trains; Phase 2 uses the **realized reward** so the agent genuinely *feels* the risk of holding inventory to time the signal.
- **Undiscounted, full-horizon credit assignment** (`γ = 1`) to match AC's total-cost objective over the fixed liquidation window.
- **Everything paired & out-of-sample.** Agent and baselines are scored on identical held-out price paths; "beats AC by X bps" always comes with a bootstrap CI.

---

## References

- Almgren & Chriss (2000), *Optimal Execution of Portfolio Transactions* — the baseline.
- Nevmyvaka, Feng & Kearns (2006), *Reinforcement Learning for Optimized Trade Execution*.
- Gârleanu & Pedersen (2013), *Dynamic Trading with Predictable Returns and Transaction Costs*.
- Cartea, Jaimungal & Penalva, *Algorithmic and High-Frequency Trading*.
- Ritter (2017), *Machine Learning for Trading* — RL reward design for execution.
