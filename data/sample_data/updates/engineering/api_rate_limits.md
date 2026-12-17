---
doc_id: ENG-DOC-022
title: Partner API Rate Limits
department: Engineering
doc_type: reference
version: 3.2
effective_date: 2025-11-01
status: current
---

# Partner API Rate Limits

## Limits per API key

| Plan | Requests per minute | Burst (per second) | Daily cap |
|------|--------------------|--------------------|-----------|
| Starter | 120 | 5 | 50,000 |
| Business | 900 | 30 | 750,000 |
| Enterprise | 2,000 | 50 | Unlimited |

Limits apply per API key, not per IP address.

## When a limit is exceeded

The API returns **HTTP 429 Too Many Requests** with a `Retry-After` header giving the number of seconds to wait. Clients must wait at least that long before retrying. Repeated violations within one hour (more than 50 rejected requests) temporarily suspend the key for 10 minutes. (Changed in v3.2: Business limits raised and suspension shortened.)

## Recommended client behaviour

- Use exponential backoff with jitter, starting at 1 second and capping at 60 seconds.
- Cache tracking results for at least 60 seconds; tracking status rarely changes faster.
- Use the `/v2/shipments/batch` endpoint to look up up to 100 shipments in one call. A batch call counts as one request.

## Requesting a higher limit

Business and Enterprise customers can request a temporary increase through their account manager at least 5 working days in advance.
