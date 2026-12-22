Model architecture and data contract — repaired 4 November 2026

The earlier architecture document described the retired pipeline. Its assumptions about live pressure statistics, market proxies, validation, and neural features were invalidated by `project_audit_2026-11-04.md`.

**Data flow**

Official FPL schedule → canonical fixture identity and gameweek → football-data results/statistics → transactional reconciliation → chronological feature-state replay → verified model bundle → immutable pre-match prediction ledger → eligibility-aware display and evaluation.

`src/features/prematch.py` implements the only feature/state engine. Historical training obtains a vector before applying that match's result. Live serving obtains a vector from the same state representation. The engine retains separate venue histories, uses season-aware rolling weights, records missing observations explicitly, and resets stale top-flight histories for returning/promoted clubs. Elo includes the final match of each prior season and applies regression to the mean once at the season boundary.

**Models**

- Neural Dixon–Coles: 54 explicit pre-match inputs; 64→32 MLP, batch normalization, SiLU and dropout; positive Poisson rates and rate-dependent admissible rho bounds. Training uses scoreline negative log likelihood; early stopping uses a later, disjoint season. The scaler and feature allowlist are persisted. No target-match goals, shots, cards or market proxies enter this model.
- Market-free XGBoost: 17 rating/form/schedule/missingness inputs, shallow regularized boosted trees; unweighted sigmoid calibration on a later season. This is the deployed classifier.
- Market-aware XGBoost: the same 17 inputs plus three genuine normalized bookmaker probabilities; trained and evaluated separately. It is never silently substituted with NDC-derived market inputs.
- Ensemble: scalar NDC/XGBoost mixing weight chosen on 2024/25 validation log loss. Scorelines are explicitly NDC outputs, not an implied XGBoost score distribution.
- Static independent Poisson: attack/defense/home-advantage parameters fitted only through the base-training cutoff with time decay. It is labeled Poisson rather than claiming an estimated Dixon–Coles rho, and is excluded from the locked-forecast race.

**Validation and provenance**

The fixed sequence is base fit through 2022/23, calibration/early stopping in 2023/24, blend selection in 2024/25, historical test in 2025/26. `reports/training_evaluation.json` contains the actual sample counts and metrics. `models/bin/manifest.json` identifies exact artifacts, data, relevant code, and runtime versions. No backward filling, random temporal calibration folds, test-season blend selection, or draw-weighted calibration is used.

Prediction records include exact feature values, their hash, the model manifest/version, blend weight/version, state timestamp and lock timestamp. They cannot overwrite earlier records or be locked after kickoff. Unknown kickoff times use the conservative start of match day; official postponements are handled independently of result completion status.

The original 90 forecasts remain unchanged and are quarantined. Historical scoreline inconsistencies are flagged; displayed reconstructions are labeled and do not count as pre-match success. Current simulations never replace missing historical locks.

**Practical limits**

The current shot proxy is consistent but is not event-derived xG. Rest is EPL-only. Player availability, expected lineups and cross-competition workload are not modeled. Training and calibration sample sizes are modest. A single historical test season does not certify a lasting edge over bookmakers, and prospective performance starts with the new versioned ledger. Model-only and matched-market evaluation are separate because contemporaneous bookmaker prices may be unavailable when early forecasts are locked.
