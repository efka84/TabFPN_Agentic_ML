# Data

This directory keeps datasets out of source control while preserving a predictable layout.

| Directory | Purpose |
| --- | --- |
| `raw/` | Original, immutable data as downloaded or received |
| `interim/` | Partially cleaned or transformed data |
| `processed/` | Final, analysis-ready datasets |

Commit small fixtures or documentation here if needed; ignore everything else. Each subdirectory
is kept in git via a `.gitkeep` file.
