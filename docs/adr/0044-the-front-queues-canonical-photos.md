---
status: accepted
---

# The front queues canonical photos

When the classifier is busy, a visitor's photo waits in a queue at the front instead of being refused. The front's check service admits a photo while one of the queue's places (10) is free, spools it to its private `/tmp`, canonicalizes it and makes its preview one at a time, opens the answer with the preview, and keeps the canonical photo on disk until its turn. Photos then cross to the inference host one at a time, in the order they arrived. While a photo waits, its answer carries `{"part": "progress", "stage": "queued" | "crossing" | "classifying", "ahead": N, "eta_s": T}` lines between the preview and the host's segmentation, on every change and on a heartbeat. A visitor whose connection closes is dropped and those behind move up, and there is no wait cap. A full queue is refused before the stream with a 503 and `Retry-After`. `GET /queue` tells a caller, statelessly, whether a place is free, the photos ahead and when to ask again. The page asks it before uploading and holds the photo in the browser while the queue is full.

Amended 2026-12-04 by [OPS-30](../ops-0030_ticket_progress_from_upload.html) D3, D6, D7, D9: the answer opens at admission, not after canonicalization. A photo waiting for the canonicalizer gets `progress` lines with the stage `waiting_to_canonicalize` and its photos ahead, then `canonicalizing`, on every change and on the heartbeat, so no admitted photo is silent and the front's 60 s read timeout never meets a silent wait (OPS-8 R1). Only refusals before admission (too large, not an image, a full queue, offline) stay HTTP statuses; canonicalization's (too many pixels, unreadable, failed) become error lines with an `outcome`. The estimate learns a photo's turn as a fixed part and a part per MB of canonical photo, from whole turns, since the crossing's own time ends before the host has the photo (OPS-29), and counts a photo's own canonicalization until it has ended.

The owner chose this over today's immediate 503 (about 5% of November's uploads) and over a second worker, which would not fit on the inference host beside the first (ADR 0026). Gradio, ComfyUI and AUTOMATIC1111 all keep one bounded queue in the app in front of a single worker, and nginx cannot be the queue (`limit_req` delays without telling the client, and the upstream `queue` is NGINX Plus only). Queuing the raw upload was rejected: the visitor would wait without a preview, and canonicalization refusals would come late. Holding queued photos in RAM was rejected because the front already swaps under its memory limit. An ordered waiting room for browsers outside a full queue was rejected because it would be state between requests.

## Consequences

- **Amends [ADR 0023](0023-webapp-answers-a-photo-in-one-streamed-request.md):** the answer gains `progress` lines between the preview and the segmentation, for every caller, the API's included (`openapi.json`, `llms.txt`). `GET /queue` is a second endpoint, but it holds nothing: the photo still waits inside its own request.
- **Amends [ADR 0031](0031-the-front-and-the-inference-host.md):** the front holds the queue, two one-at-a-time gates (the canonicalizer, then the crossing) with the queue between them. The inference host never queues: its one worker and its gate are unchanged.
- **Amends [ADR 0043](0043-the-front-draws-the-preview.md):** a full queue is a refusal before the stream, a 503 with `Retry-After`. A deploy while photos wait sends each one an `offline` error line.
- A photo waiting for the canonicalizer has no open stream and gets no lines, and the front's nginx gives up after 60 s of silence. A burst of 8 or more uploads can hit that limit; it is measured after the release (OPS-8 D21).
- A visitor whose phone goes silent without closing the connection keeps their place until their turn, which costs those behind one turn, never a stall.
- Pipelining (the next photo crossing while one is classified) is the first lever if waits are long; it needs the host's gate at 2.

Source: [OPS-8](../ops-0008_ticket_webapp_request_queue.html) D1, D2, D6–D14, D16, D18, D21, D22, D26.
