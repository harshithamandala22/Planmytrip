# Release Checklist

## Code
- [x] Tests pass (`pytest`, `npm test`)
- [x] Lint passes (`ruff`, `npm run lint`)
- [x] Type checking passes (`mypy`, `tsc`)
- [x] No known critical TODOs in app code

## Security
- [x] No secrets committed (`.env` gitignored; examples are placeholders)
- [x] `ENVIRONMENT=production` forbids `DEMO_MODE=true`
- [x] API keys never sent to the frontend
- [x] Logs scrub sensitive keys
- [x] OpenAPI disabled in production

## Reliability
- [x] Provider failures mapped to safe errors
- [x] Redis → memory cache fallback
- [x] Bounded retries / timeouts / 429 handling
- [x] Infeasible plans return structured responses
- [x] Weather / LLM degrade without killing the itinerary

## UX
- [x] Planner works in Demo Mode
- [x] Map + timeline sync
- [x] Algorithm Insights works
- [x] Demo Mode banner visible
- [x] Infeasibility UI shows suggestions
- [x] Honest planning progress (single-request pipeline)

## Documentation
- [x] README complete
- [x] Architecture / algorithms / API documented
- [x] Demo script + interview notes
- [x] Performance + production-readiness docs

## Deployment
- [x] `docker compose build && up`
- [x] Migrations on backend start
- [x] `/health/live` and `/health/ready`
- [x] Environment variables documented in `.env.example`

## Known accepted limitations
- [x] Documented: no auth / multi-tenant trips
- [x] Documented: cache stampede is best-effort
- [x] Live Places requires `GOOGLE_PLACES_API_KEY` when `DEMO_MODE=false`
