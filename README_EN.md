# Constrained predictive control of a distillation column

[中文](README.md) · [Reproduction](docs/reproduce.md) · [Attribution](docs/sources.md)

Python · CasADi · QRQP · do-mpc · IPOPT

How much does output history matter when the reflux ratio can change by at most 0.1 per step? Does nonlinear MPC reduce actuator movement under model mismatch? I implemented two closed-loop benchmarks around the epelRL distillation model to investigate these questions.

![Recorded feedback responses with and without output history](figures/response.gif)

## Prediction and constraints

The full-form dynamic linearization predictor estimates incremental sensitivities online. It predicts ten samples ahead and optimizes five input moves. The QP imposes cumulative reflux bounds and individual move limits. When QRQP reports failure, SLSQP solves the same constrained objective.

With controller settings fixed, removing output history increased mean IAE from 1.669 to 4.437 across six scenarios. Compared with PID, constrained FFDL-QP slightly reduced mean IAE (1.688 to 1.669) but increased mean reflux TV (7.431 to 10.695). These weights missed the joint target of a 10% reduction in IAE and TV at or below 1.1 times the PID value. A next experiment would increase the penalty on input increments and measure the resulting trade-off.

## Output-feedback NMPC

The nominal controller propagates a shadow model and corrects an additive output bias over a 20-step horizon. It receives no true tray states or actual relative volatility during feedback. The separately labeled matched-state reference receives both.

![Per-case change in TV](figures/difference.png)

| Eight-case means | IAE | TV |
|---|---:|---:|
| Tracking PID | 1.494 | 8.012 |
| Smooth PID | 1.512 | 7.261 |
| Nominal NMPC | 1.567 | 7.191 |

Relative to tracking PID, NMPC reduced mean TV by 10.24% but increased mean IAE by 4.91%. TV fell in only three cases. The two noisy cases account for most of the decrease. Noise levels and plant parameters vary together, so these runs cannot establish a causal effect of noise alone. Tuning budgets differed. No real-time deployment claim is made.

## Check the evidence

Run `python verify.py` with Python 3.11 and the standard library to check 90 traces covering 27,000 steps. The [summary](data/summary.csv) reports unweighted within-suite averages. [Reproduction instructions](docs/reproduce.md) cover the external plant, batch replay and tests. The [gallery](docs/results.md) includes heatmaps and recorded control times.
