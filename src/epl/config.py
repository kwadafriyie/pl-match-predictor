"""Model settings used for real predictions.

Chosen from reports/tuning_2425.csv (weekly walk-forward backtest on
2024-25). The top settings are tied within noise: at a half-life of 180 days,
every alpha from 0 to 0.0003 is within 0.00003 RPS. Among those, a nonzero
alpha is used because it gives unique ratings and some shrinkage for teams
with few matches, and 0.0003 is the largest of the tied values.
"""

HALF_LIFE_DAYS = 180
ALPHA = 0.0003
