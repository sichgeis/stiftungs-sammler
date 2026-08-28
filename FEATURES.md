# Project status

## Open-source archival release

- Status: Done
- Goal: Publish a sanitized and understandable record of Stiftungs-Sammler.
- Scope: Pipeline source, schemas, fictional input, configuration, and docs.
- Non-goals: Redistributing the historical dataset or running a hosted collector.
- Acceptance: Offline sample import works; all provider calls are documented;
  scans find no secrets or collected personal data.
- Progress: Historical input corpus removed; dependencies pinned; safe
  configuration, schemas, sample input, and archival documentation added.
- Validation: Frozen dependency sync and Python compilation pass; MongoDB accepted
  all three fictional records; Compose parses; Gitleaks reports no leaks.
