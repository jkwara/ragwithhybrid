---
doc_id: ENG-PM-2025-031
title: "Postmortem: Shipping labels printed with the wrong delivery date"
department: Engineering
doc_type: postmortem
incident_date: 2025-07-02
severity: SEV2
services: [label-service]
---

# Postmortem: Wrong delivery dates on shipping labels (2 July 2025)

## Summary

Between 18:30 and 23:55 on 2 July 2025 (Asia/Colombo time), about **2,300 shipping labels** were printed with an expected delivery date one day earlier than the real date. No shipments were lost, but customers received misleading dates. Severity: **SEV2**.

## Root cause

The `label-service` formatted the delivery date with the server's UTC clock instead of the warehouse's local time zone. Labels printed after 18:30 local time (00:00 UTC) used the previous UTC day. The bug was introduced when the service moved to new container images that default to UTC.

## Detection

A warehouse supervisor in Colombo reported the problem by phone at 23:20. There was no automated check comparing label dates with the order system.

## Resolution

A hotfix (`label-service` v2.3.1) set the time zone from each warehouse's configuration. Affected labels were reprinted the next morning and customers were sent corrected notifications.

## Action items

- Store all timestamps in UTC and convert only at display time, using the warehouse time zone.
- Add a nightly job that compares 1% of printed labels with the order database.
- Add the `TZ` setting to the container base-image checklist.
