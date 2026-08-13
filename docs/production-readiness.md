# Production Readiness Checklist

Phase 13 hardening summary for operators and reviewers.

## Architecture

- [x] Provider abstraction (Places / Routes / Weather / LLM)
- [x] Deterministic optimization in `app/algorithms` (no provider imports)
- [x] LLM limited to preference extraction + explanation (not routing)
- [x] Demo adapters for credential-free demos

## Security

- [x] Secrets via environment / `.env` (gitignored); examples use placeholders
- [x] Structured errors never include API keys or raw provider bodies
- [x] Sensitive log keys scrubbed (`api_key`, `token`, …)
- [x] CORS origins configurable
- [x] OpenAPI disabled when `ENVIRONMENT=production`
- [x] `ENVIRONMENT=production` forbids `DEMO_MODE=true` at startup
- [ ] App-level auth / user accounts (not in scope)
- [ ] Global HTTP rate limiting (not in scope)

## Reliability

- [x] Explicit provider timeouts (`PROVIDER_REQUEST_TIMEOUT_SECONDS`, `LLM_TIMEOUT_SECONDS`)
- [x] Bounded HTTP retries for 429 / 5xx / timeout (`PROVIDER_MAX_RETRIES`)
- [x] Rate limits mapped to HTTP 429 (`rate_limited`) without leaking internals
- [x] Weather / LLM degrade gracefully; schedule/planning continue
- [x] Redis failure falls back to in-process TTL cache
- [x] Route provider failure surfaces clean 503 (no fake live routes)

## Performance

- [x] Route + weather caching with mode/location-aware keys
- [x] Matrix reuse for multi-stop
- [x] TSP threshold + hard `MULTI_STOP_MAX_N`
- [x] Explicit DP requests over threshold auto-downgraded
- See [`docs/performance.md`](performance.md)

## Observability

- [x] `X-Request-ID` accepted or generated; echoed on responses
- [x] structlog with request_id context binding
- [x] Stage timings on key algorithm / provider operations
- [x] `/health` (liveness), `/health/ready` (DB required), `/api/v1/health` (detail)

## Deployment

- [x] Docker Compose: Postgres, Redis, backend, frontend
- [x] Alembic migrations on backend start
- [x] Backend image installs runtime deps only (not `[dev]`)
- [x] Backend runs as non-root `appuser`
- [x] Healthchecks on backend container
- [ ] Strong production secrets / private networks (operator responsibility)

## Testing

- [x] Unit (algorithms, domain, providers, cache, config)
- [x] Integration (API flows, MUST integrity, e2e demo pipeline)
- [x] Contract (demo providers)
- [x] Optional benchmarks (`pytest -m benchmark`)
- [x] Frontend Vitest + lint + build

## Known production limitations

1. Live Google Places requires a valid `GOOGLE_PLACES_API_KEY` and enabled
   Geocoding/Places APIs when `DEMO_MODE=false` (mocked in CI; Demo Mode needs no key).
2. No multi-tenant auth or persisted trips yet.
3. Cache stampede protection is best-effort (no distributed lock).
4. Timing metrics are environment-dependent.

## Commands

```bash
# Backend fast suite
cd backend && pytest && ruff check app && mypy app

# Benchmarks (optional)
cd backend && pytest -m benchmark

# Frontend
cd frontend && npm test && npm run lint && npm run build

# Stack
docker compose build && docker compose up
```
