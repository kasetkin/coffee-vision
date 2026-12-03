---
status: accepted
---

# Serving limits live in one config file

Every limit and timeout on a photo's path through both hosts lives in `webapp/serving.toml`, in the release. That covers the upload cap, the pixel ceilings, the queue's places and heartbeat, the check service's timeouts to the inference host, the front's and the inference host's nginx timeouts and gates, and gunicorn's timeout. The front's check service reads the file at start-up and logs what it read. The deploy renders the front's nginx site, the inference host's nginx site and its unit from it, so a derived value such as `limit_conn` (places + 2) is computed, not typed. `scripts/check.sh` fails when a template or the code disagrees with the file. A change is a new release (ADR 0008). The front's systemd unit takes nothing from it: the owner installs that unit as root, and a limit change must never need a root step.

The owner chose this because the queue made these values depend on each other. The heartbeat must come well inside nginx's read timeout, the gate must be the places plus two, and `Retry-After` must stay between the page's bounds. Until now they lived as constants in `check_service.py` and literals in three templates, kept in step by comments. A file edited on the host was rejected because a value would then not roll back with its release. TOML was chosen over YAML because the front and the deploying machine read it with Python's standard library (`tomllib`), and YAML's implicit types (`off`, `1:30`) are a trap in a file of limits.

## Consequences

- A later ticket that adds or changes a limit on the photo's path puts it in `serving.toml`, not in code or a template.
- The estimate's seed values are measurements, not limits, and they stay constants beside the log they cite.
- `MemoryMax` and the rest of the front's unit stay written by hand; changing them is still the owner's root step (`setup_front.sh`).

Source: [OPS-8](../ops-0008_ticket_webapp_request_queue.html) D17, D24.
