# Repository operating guide

Read `README.md`, `docs/data-and-provenance.md`, `technical-report.md`, and
`FEATURES.md` before changing behavior.

- Preserve this as an archived, reproducible data-pipeline case study.
- Never add real credentials, private datasets, personal contact records, scraped
  pages, or provider responses to Git.
- Use fictional fixtures. Keep external-provider calls explicit, bounded, and
  optional; document cost and data-transfer implications.
- Check `git status` before work and preserve unrelated changes.
- Prefer focused sequential changes on `main`; isolate concurrent or risky work.
- Validate the affected stage and state manual gaps honestly.
- Update `FEATURES.md` with progress, evidence, and one next action.
- Publishing, live collection, paid-provider calls, and destructive database
  operations require explicit maintainer approval.
