# Contributing

Focused improvements to reproducibility, provider isolation, validation,
documentation, and responsible collection are welcome.

Never commit credentials, collected personal data, provider responses, or source
material without documented redistribution permission. Tests and examples must
use fictional records. Explain external calls and likely costs before introducing
or changing a provider.

Run `uv run python -m compileall main.py tools` and `docker compose config` for
relevant changes, plus focused tests when present. Contributions are licensed
under Apache-2.0.
