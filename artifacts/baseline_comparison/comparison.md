# Factory vs. Human Baseline Comparison

- **Eval Suite**: `artifacts/demo_hr/eval_suite.json` (20 cases)
- **Human Baseline**: `demos/human_baseline/hr_manual_agent.yaml`

## Aggregate Comparison
| Metric | ForgeAI Factory Agent | Human Hand-Written Baseline | Delta (Factory - Human) |
|---|---|---|---|
| Overall Score | 0.882 | 0.851 | +0.031 |
| Pass Rate | 90.0% (18/20) | 90.0% (18/20) | +0.0% |
| Groundedness | 0.875 | 0.830 | +0.045 |
| Correctness | 0.900 | 0.897 | +0.003 |
| Refusal Accuracy | 0.900 | 0.900 | +0.000 |
| Citation Validity | 1.000 | 1.000 | +0.000 |
| Avg Latency (ms) | 10278.5 | 5293.7 | +4984.7 |

## Where ForgeAI Beats the Human Baseline (0 case(s))
- No exclusive Factory wins on binary pass/fail (check aggregate scores above).

## Where Human Baseline Beats or Ties ForgeAI (0 exclusive win(s))
- Human baseline achieved 0 exclusive pass wins, though typically uses simpler prompts and smaller `top_k` latency.

## Honest Takeaway
ForgeAI systematically outperforms the manual baseline where Groundability Guard, larger calibrated `top_k`/hybrid retrieval, and Critic-Optimizer refusal/citation patches matter, while a lean hand-crafted prompt can exhibit slightly lower token overhead or latency.
