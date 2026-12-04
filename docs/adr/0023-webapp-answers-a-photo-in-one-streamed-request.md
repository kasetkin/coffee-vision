# The webapp answers a photo in one streamed request and holds nothing between requests

A photo is uploaded once, to one endpoint, and the answer streams back in parts: first the preview (the thumbnail with the photo's bean-region mask and box), then the classification. The server keeps no photo, token or session between requests, so any later step on the same photo, such as classifying the whole photo instead, is a new upload. We chose this over a first request that returns a token and a second that asks for the classification by it, because that would mean holding visitors' photos on the server between requests. We also chose it over WebSockets or server-sent events, which would add a protocol for what is a single answer.

Amended 2026-11-26 by [ADR 0043](0043-the-front-draws-the-preview.md) ([ML-37](../ml-0037_ticket_linear_canonical_photo.html) D15, D16, D24): the first line is the front's preview, the photo's model picture as a JPEG, sent before the photo crosses to the inference host; the mask and the box follow in the host's segmentation line, then the classification. A host refusal after the preview is an error line with an `outcome`, not a status.

Amended 2026-12-03 by [ADR 0044](0044-the-front-queues-canonical-photos.md) ([OPS-8](../ops-0008_ticket_webapp_request_queue.html) D3, D9, D16): between the preview and the segmentation the answer carries `progress` lines (stage, photos ahead, estimated seconds) while the photo waits in the front's queue; `GET /queue` says statelessly whether a place is free, and the photo still waits inside its own request.

Amended 2026-12-04 by [OPS-30](../ops-0030_ticket_progress_from_upload.html) D3, D8: the answer opens when the front admits the photo, and `progress` lines come from then, before the preview as well as after it.

## Consequences

- Every pick costs a full classification in one request (about 9–11 s on `yappy`'s GPU), even when the visitor would have stopped at the mask. The single worker is busy for that whole time.
- Streaming needs buffering turned off on every proxy along the way. The app sends `X-Accel-Buffering: no` and our nginx passes that header on to the nginx in front of it.
- *Noted 2026-11-09, [OPS-3](../ops-0003_ticket_visitor_analytics.html) D8:* the request ID that joins one request's log lines is made by the front's nginx and kept on every hop; the app answers and logs under it, in place of one of its own, and the page's timeline of the photo names it. The request and its parts are unchanged, and the server still holds nothing between requests: the page sends its timeline itself, once the answer is in.
- A feature that changes the photo's crop before classifying it, such as editing the box (`TODO(crop editing)` in `webapp/static/index.html`), has to be a second upload carrying the edit, not a follow-up on a held photo.

Source: [OPS-7](../ops-0007_ticket_photos_and_answers_optimization.html) D2, D15.
