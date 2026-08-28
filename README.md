# Stiftungs-Sammler

Stiftungs-Sammler is the data-collection and transformation pipeline behind the retired [Stiftungskartei](https://github.com/sichgeis/stiftungskartei) project. Starting with foundation names, it can search public sources, rerank results, extract pages and PDFs, compress source material, and produce structured foundation records.

> **Project status:** Archived research software. It is published for learning and reproducibility, not as a maintained data service. Provider APIs can incur costs, and websites, models, and output quality change over time.

## Public data policy

This repository contains schemas and a three-record fictional input sample, but **not the historical production dataset or collected source corpus**. Redistribution rights and personal-data concerns must be reviewed source by source.

Researchers interested in the historical data can contact [Christian Geisler](https://github.com/sichgeis). Access can be discussed case by case and may require a stated research purpose, attribution, privacy safeguards, and compliance with the original sources' terms.

## Pipeline

```text
foundation names
      |
      v
search -> rerank -> extract -> compress -> summarize -> transform
                     |                         |
                     +---- source evidence ----+
                                               v
                                      Stiftungskartei JSON
```

MongoDB stores resumable state between stages. SearXNG is included as a local search option; some historical stages use Serper, OpenAI/Azure OpenAI, Tavily, or Firecrawl.

## Quick start

Requirements:

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Docker with Docker Compose

```bash
cp .env.example .env
docker compose up -d mongodb searxng
uv sync
uv run main.py read-names examples/foundation_names.txt
```

This imports three fictional names into the local MongoDB instance and does not call an external provider. Inspect them with MongoDB Compass at `mongodb://localhost:27017` using the local credentials from `.env.example`.

All subsequent collection stages can contact third-party services or websites:

```bash
# Requires SERPER_API_KEY and performs live searches.
uv run main.py search --missing-only

# See all available stages and flags.
uv run main.py --help
```

Do not run the complete pipeline until you have reviewed provider selection, expected cost, rate limits, source terms, robots directives, and the small sample output.

## Configuration

`.env.example` documents every known setting. Only MongoDB credentials are needed for the offline import smoke test. Provider credentials are optional and should be enabled one stage at a time.

The output schemas are:

- `foundation-factsheet-schema.json`: detailed collection representation
- `foundation-search-schema.json`: condensed semantic-search representation

See [docs/data-and-provenance.md](docs/data-and-provenance.md) before collecting or publishing data and [technical-report.md](technical-report.md) for the historical pipeline design.

## Development and validation

Optional Task aliases remain available:

```bash
task docker:up
task install
task read-names INPUT_FILE=examples/foundation_names.txt
```

Safe local checks:

```bash
uv run python -m compileall main.py tools
docker compose config
```

## License

Code in this repository is licensed under the [Apache License 2.0](LICENSE). Documentation is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No license is granted for an omitted historical dataset or for third-party source material. See [NOTICE](NOTICE).
