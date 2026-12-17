---
doc_id: ENG-PM-2025-014
title: "Postmortem: Shipment tracking outage caused by database connection pool exhaustion"
department: Engineering
doc_type: postmortem
incident_date: 2025-03-11
severity: SEV1
services: [tracking-api, postgres-primary]
---

# Postmortem: Shipment tracking outage (11 March 2025)

## Summary

On 11 March 2025, the public shipment tracking page and the `tracking-api` service returned HTTP 503 errors for **47 minutes** (09:12–09:59 UTC). Roughly 38,000 tracking lookups failed. The incident was classified as **SEV1** because customers could not see delivery status.

## Root cause

A deployment of `tracking-api` v4.8.0 removed a `finally` block that returned database connections to the pool. Under the morning traffic peak, every request leaked one connection. The pool (max 100 connections) was exhausted within 6 minutes, after which new requests waited for the 30-second acquire timeout and then failed.

## Detection

The on-call engineer was paged by the `TrackingApi5xxRateHigh` alert at 09:17 UTC, five minutes after impact began. Dashboards showed `pg_stat_activity` idle-in-transaction sessions climbing to 100.

## Resolution

1. 09:31 – Rolled back `tracking-api` to v4.7.3.
2. 09:38 – Restarted pods to release leaked connections.
3. 09:59 – Error rate back to baseline; incident closed.

## What went well

- Alert fired within 5 minutes.
- Rollback runbook worked first time.

## What went wrong

- No integration test covered connection release on the error path.
- Canary deployment was skipped because of a release-day deadline.

## Action items

| ID | Action | Owner | Due |
|----|--------|-------|-----|
| AI-1 | Add a test that fails if connections are not returned to the pool | Platform team | 2025-03-25 |
| AI-2 | Alert when pool usage exceeds 80% for 2 minutes | SRE | 2025-03-20 |
| AI-3 | Make canary stage mandatory; remove the skip flag | Release eng | 2025-04-01 |
| AI-4 | Lower acquire timeout from 30s to 5s so failures surface fast | Platform team | 2025-03-25 |
