---
status: accepted
---

# The service is two parts: the front, and the inference host

The service runs on two machines with separate jobs. **The front** is always on and well connected but small, with no GPU (today the proxy in front of the domain). It terminates TLS, serves the page, gates and size-caps uploads, checks their format, and holds the visitor-facing logs, and later analytics and the queue. *Noted 2026-11-09, [OPS-3](../ops-0003_ticket_visitor_analytics.html) D2: the front's analytics are its logs, read by a script off the hosts (`coffeecv/timelines.py`), not a service on the front ([.out-of-scope/visitor-analytics-service.md](../../.out-of-scope/visitor-analytics-service.md)).* **The inference host** has the accelerator but a slow link (today `yappy`). It decodes the photo, runs both models and streams the answer. It is reachable only from the front, over the tailnet, in plain HTTP. The front forwards the visitor's bytes unchanged, so every pixel the model sees is still decoded in the code path training uses. *Amended by [ADR 0033](0033-photos-are-canonicalized-once-at-the-front.md) (ML-19): the front forwards the photo's canonical photo, made by the code that made training's, and the inference host reads canonical photos only.* Both parts ship as one release: staged, stopped, flipped and started on both hosts together, and reverted together.

We chose this over keeping everything on the inference host behind a TLS passthrough. With that setup the page went down with the GPU box, and every upload crossed the slow link (2.1 Mbit/s into `yappy`, 2026-11-02) before anything could refuse it. We also chose it over deploying the two parts separately, because the page and the backend must switch together (ADR 0008, and OPS-9's goal).

Amended 2026-11-26 by [ADR 0043](0043-the-front-draws-the-preview.md) ([ML-37](../ml-0037_ticket_linear_canonical_photo.html) D15, D19): the inference host no longer streams the whole answer and the front no longer only relays it. The front opens the visitor's answer once the canonical photo is made and writes its first line, the preview, then relays the host's lines after it; a host refusal from then on becomes an error line.

Amended 2026-12-03 by [ADR 0044](0044-the-front-queues-canonical-photos.md) ([OPS-8](../ops-0008_ticket_webapp_request_queue.html) D1, D6, D13): the front holds the queue, up to 10 canonical photos on disk between two one-at-a-time gates, the canonicalizer and the crossing; the inference host never queues.

## Consequences

- **Amends [ADR 0008](0008-webapp-serves-immutable-releases.md):** a release spans two hosts, with `current` and `previous` on each, and its front site rides in the release, so a rollback restores the site too.
- **[ADR 0023](0023-webapp-answers-a-photo-in-one-streamed-request.md):** the front's check service is one more hop that must relay the answer unbuffered.
- **[ADR 0026](0026-a-deploy-stops-the-live-service.md):** during a deploy the front keeps serving the page and answers "the classifier is offline". The proxy's nginx is never stopped, since it serves other sites.
- **The front gets no ML code and no decoder.** It has the standard library only. *Amended by [ADR 0033](0033-photos-are-canonicalized-once-at-the-front.md) (ML-19): the front canonicalizes every photo, with the decoders and a JPEG XL encoder.* Re-encoding photos there to send fewer bytes would change what the model sees, so it needs its own measurement ([ML-15](../ml-0015_ticket_reencode_at_the_front.html)). Until then the front caps uploads at 10 MB ([OPS-16](../ops-0016_ticket_example_photos.html) D8; it was 5 MB, OPS-15 D15).
- **Moving either machine keeps the structure:** the front and analytics on the small always-on box, the models on the hardware host.

Source: [OPS-15](../ops-0015_ticket_front_and_inference_host.html) D2, D3, D5, D6, D14, D17.
