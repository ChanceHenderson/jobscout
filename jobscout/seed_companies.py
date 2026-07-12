"""A curated cold-start seed of tech companies known to hire broadly and
commonly run Greenhouse/Lever/Ashby/SmartRecruiters boards. Used by
`jobscout companies probe --seed` to validate slugs against the public
board APIs and register the live ones.

This is a *seed*, not a source of truth — every name is validated by an
API probe before it enters the crawl registry. Extend freely; the
probe cache means re-running is cheap.
"""
from __future__ import annotations

SEED_COMPANIES: list[str] = [
    # payments / fintech
    "Stripe", "Plaid", "Brex", "Ramp", "Mercury", "Chime", "Affirm",
    "Wise", "Robinhood", "Betterment", "Marqeta", "Modern Treasury",
    # data / infra / devtools
    "HashiCorp", "Databricks", "Confluent", "Snowflake", "Datadog",
    "Grafana Labs", "MongoDB", "Cockroach Labs", "Elastic", "dbt Labs",
    "Fivetran", "Airbyte", "Dagster Labs", "Temporal Technologies",
    "PlanetScale", "Neon", "Timescale", "Redpanda Data", "ClickHouse",
    "Vercel", "Netlify", "Render", "Railway", "Fly.io", "Supabase",
    "GitLab", "Sourcegraph", "Replit", "Sentry", "PostHog", "Retool",
    "Linear", "Notion", "Airtable", "Zapier", "Make",
    # security
    "CrowdStrike", "Okta", "Cloudflare", "Snyk", "Wiz", "Tailscale",
    "1Password", "Abnormal Security", "Chainguard", "Material Security",
    # ai / ml
    "OpenAI", "Anthropic", "Scale AI", "Hugging Face", "Cohere",
    "Weights & Biases", "Runway", "Perplexity", "Together AI",
    "Mistral AI", "Contextual AI", "Baseten", "Modal", "OctoAI",
    # broad tech / product
    "Figma", "Canva", "Loom", "Miro", "Webflow", "Asana", "Coda",
    "Discord", "Reddit", "Pinterest", "Twilio", "Segment", "Amplitude",
    "Mixpanel", "Rippling", "Gusto", "Deel", "Remote", "Justworks",
    "Instacart", "DoorDash", "Toast", "Faire", "Flexport", "Samsara",
    "ServiceTitan", "Benchling", "Verkada", "Ironclad", "Gong",
    "Airtable", "Whatnot", "Ro", "Cedar", "Included Health",
    # remote-friendly / distributed
    "Automattic", "Zapier", "Doist", "Buffer", "Ghost", "Oyster",
]
