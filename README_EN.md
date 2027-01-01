# Constrained predictive control of a distillation column

[中文](README.md) · [Reproduction](docs/reproduce.md) · [Attribution](docs/sources.md)

**Qiliang Huang** · Python · CasADi · QRQP · do-mpc · IPOPT

How much does output history matter when the reflux ratio can change by at most 0.1 per step? Does nonlinear MPC reduce actuator movement under model mismatch? I implemented two closed-loop benchmarks around the epelRL distillation model to investigate these questions.

![Recorded feedback responses with and without output history](figures/response.gif)

## Prediction and constraints

The full-form dynamic linearization predictor estimates incremental sensitivities online. It predicts ten samples ahead and optimizes five input moves. The QP imposes cumulative reflux bounds and individual move limits. When QRQP reports failure, SLSQP solves the same constrained objective.

Across six scenarios, removing output-history terms from the predictor increased both integrated absolute error (IAE) and total variation of reflux (TV) in every case. Mean IAE rose from 1.669 to 4.437. Solving without constraints and clipping at execution yielded 1.695. The constrained controller missed its joint improvement target against PID, with approximately 1.1% lower IAE and 44% higher TV.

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
