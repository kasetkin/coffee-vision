# OPS-8: a FIFO queue with place and wait in front of the one inference worker

Research for [OPS-8](../../docs/ops-0008_ticket_webapp_request_queue.html) (stub, §3 questions), 2026-12-03, on the
local checkout at `57b1165` (`main`). A recommendation for the owner, not a decision: nothing in the webapp, its
deploy templates or the ADRs was changed. Sources are primary (source code at a named commit, official docs, specs);
each claim links to the file and lines or section read.

**Revised 2026-12-03 after the owner's OPS-8 D1 and D2.** The first version proposed queueing raw uploads before
canonicalization, at most 3 waiting. The owner chose instead (D1) to canonicalize and preview each photo first and
then hold its canonical JPEG XL in RAM while it waits, with at least 10 places, and (D2) to drop from the queue a
visitor who has left. The short answer, §2.1's ADR 0043 cost, §2.3's leaver check, §2.4, §2.5, §3 and §5 now
follow D1 and D2; §1, §2.2 and §4 are unchanged.

## Question and short answer

**Question.** What is the common, good, low-complexity way to put a FIFO queue in front of a single-worker ML
backend so that a second visitor is told their place in line and an estimated wait instead of an immediate 503, and
how does it fit this project (stdlib `ThreadingHTTPServer` front, ADR 0023's one streamed request, ~200 MB spare)?

**Short answer.**

- The established pattern (Gradio, which Hugging Face Spaces run on; ComfyUI; AUTOMATIC1111) is an **in-process FIFO
  in the app server, one worker slot (concurrency 1), a `max_size` that refuses at once when full, and periodic
  status messages on a long-lived response** carrying the waiter's rank, the queue size and an ETA computed as
  "average process time × places ahead + time left on the job running now" (§1).
- nginx cannot be the queue: `limit_conn` only refuses, `limit_req burst` delays blindly with no position, and the
  upstream `queue` directive is NGINX Plus only (§2.2).
- For this project (D1): **canonicalize first, then queue the canonical photo.** An upload takes one of the
  queue's places (10 waiting behind the photo being answered) before its body is read, is canonicalized one at a
  time as today, and gets its 200 NDJSON stream and preview line at once. Its canonical JPEG XL (1-3 MB at the
  front's settings) then waits in RAM in a FIFO (a `deque` under one `threading.Condition`, replacing the
  non-blocking `crossing` lock), and the visitor gets `{"part": "queue", "position": N, "eta_s": T}` lines every
  ~3 s until their photo crosses. Ten waiting photos are about 10-30 MB. A full queue is a 503 with `Retry-After`
  before anything is read. Refusals stay HTTP statuses (ADR 0043 unchanged). ETA from each waiting photo's known
  canonical size over the measured link rate plus the median inference time (§3).
- A visitor who leaves is dropped (D2): while waiting, the service checks its connection to the front's nginx
  for end-of-file about once a second, as nginx itself checks a client, with a failed queue-line write as the
  backstop; the photo is freed and the next one moves up (§2.3).
- No pipelining of the next crossing behind the current classification, and no cross-visitor batching, for now:
  both add moving parts for gains that matter only under traffic this site does not have (§2.5, §4).

## 1. How established systems do it

### Gradio (read at `gradio@6.33.0`, `main` at [`e68854a`](https://github.com/gradio-app/gradio/tree/e68854a38114e6cc3b02ac8729258fddc0506681), 2026-12-01)

- **One queue per concurrency group, default limit 1.** `Blocks.queue(status_update_rate="auto", api_open, max_size,
  default_concurrency_limit)`; `default_concurrency_limit` "Defaults to 1 if not set otherwise"
  ([`blocks.py` L2942-2980](https://github.com/gradio-app/gradio/blob/e68854a38114e6cc3b02ac8729258fddc0506681/gradio/blocks.py#L2942-L2980)).
  The official guide says the same and explains the queue exists because plain POSTs time out in browsers and SSE
  lets the server send several updates
  ([guide: Setting Up a Demo for Maximum Performance](https://www.gradio.app/guides/setting-up-a-demo-for-maximum-performance)).
- **`max_size` refuses at once.** `push()` returns `"queue_full"` with "Queue is full. Max size is …" when
  `len(self) >= self.max_size` ([`queueing.py` L290-304](https://github.com/gradio-app/gradio/blob/e68854a38114e6cc3b02ac8729258fddc0506681/gradio/queueing.py#L290-L304)).
  Unlimited by default; the guide recommends a `max_size` "reasonable given your expectations of how long users might
  be willing to wait". On ZeroGPU Spaces Gradio defaults `max_size` to 1
  ([`blocks.py` L2970-2971](https://github.com/gradio-app/gradio/blob/e68854a38114e6cc3b02ac8729258fddc0506681/gradio/blocks.py#L2970-L2971)).
- **What the client is told.** `EstimationMessage{msg: "estimation", rank, queue_size, rank_eta}`
  ([`server_messages.py` L34-38](https://github.com/gradio-app/gradio/blob/e68854a38114e6cc3b02ac8729258fddc0506681/gradio/server_messages.py#L34-L38)),
  sent over SSE to every waiter when a job starts/finishes (`"auto"`) or every `status_update_rate` seconds
  ([`queueing.py` L645-653](https://github.com/gradio-app/gradio/blob/e68854a38114e6cc3b02ac8729258fddc0506681/gradio/queueing.py#L645-L653)).
  `rank` is 0-based place in the waiting list.
- **The ETA formula** ([`broadcast_estimations`, L655-719](https://github.com/gradio-app/gradio/blob/e68854a38114e6cc3b02ac8729258fddc0506681/gradio/queueing.py#L655-L719)):
  `rank_eta = avg_process_time + wait_so_far + time_till_available_worker`, where `time_till_available_worker =
  max(min(start_time + avg_process_time over running jobs) − now, 0)` when all slots are busy, and `wait_so_far`
  grows by `avg_process_time / concurrency_limit` per waiter ahead. ETA is `None` until the function has run once.
- **The average is a cumulative all-time mean**, not a moving window: `ProcessTime.add` keeps a running sum and count
  ([L110-119](https://github.com/gradio-app/gradio/blob/e68854a38114e6cc3b02ac8729258fddc0506681/gradio/queueing.py#L110-L119)),
  fed the wall time of each completed job, cached results excluded
  ([L1076-1088](https://github.com/gradio-app/gradio/blob/e68854a38114e6cc3b02ac8729258fddc0506681/gradio/queueing.py#L1076-L1088)).
- **Disconnects.** The SSE loop checks `request.is_disconnected()` and calls `clean_events`, which removes the
  session's events from the queue ([`routes.py` L1843-1860](https://github.com/gradio-app/gradio/blob/e68854a38114e6cc3b02ac8729258fddc0506681/gradio/routes.py#L1843-L1860),
  [`queueing.py` L617-643](https://github.com/gradio-app/gradio/blob/e68854a38114e6cc3b02ac8729258fddc0506681/gradio/queueing.py#L617-L643));
  a heartbeat event goes out every 15 s by default (`GRADIO_HEARTBEAT_INTERVAL`, `utils.get_heartbeat_rate`).
- **Batching** is opt-in per function (`batch=True`, `max_batch_size` default 4): queued requests are grouped into one
  call (guide above).
- Gradio's protocol is two requests (POST `/queue/join` returns an `event_id`, then GET an SSE stream by session):
  the token-and-second-request shape ADR 0023 rejected. Its queue logic transfers; its transport does not.

### Hugging Face Spaces / ZeroGPU ([docs, read 2026-12-03](https://huggingface.co/docs/hub/spaces-zerogpu))

- ZeroGPU Spaces must use the Gradio SDK, so the visible queue is Gradio's. A second, platform-level GPU queue sits
  behind it: "Specifying shorter durations for quicker functions will improve queue priority"; priority also depends
  on account tier and remaining quota. Its position is not documented as exposed.

### ComfyUI (read at `Comfy-Org/ComfyUI` `master` [`9e7bef5`](https://github.com/Comfy-Org/ComfyUI/tree/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac), 2026-12-03)

- `PromptQueue`: a heap under a `threading.RLock` with a `threading.Condition` (`not_empty`); one executor thread
  `get()`s, `put()` notifies ([`execution.py` L1335-1365](https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/execution.py#L1335-L1365)).
- What clients see: only a count, `{"status": {"exec_info": {"queue_remaining": len(queue) + len(running)}}}` over its
  websocket on every change ([`server.py` L1400-1405, L1529-1530](https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/server.py#L1400-L1405);
  [`execution.py` L1426-1428](https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/execution.py#L1426-L1428)).
  No ETA.

### AUTOMATIC1111 (read at `master` [`82a973c`](https://github.com/AUTOMATIC1111/stable-diffusion-webui/tree/82a973c04367123ae98bd9abdf80d9eda9b910e2), 2024-07-27)

- Serialises GPU work with a `queue_lock = FIFOLock()` around every job (`modules/call_queue.py`). `FIFOLock` exists
  because a plain lock is not FIFO: a deque of `threading.Event`s, the releaser sets the oldest
  ([`modules/fifo_lock.py` L6-37](https://github.com/AUTOMATIC1111/stable-diffusion-webui/blob/82a973c04367123ae98bd9abdf80d9eda9b910e2/modules/fifo_lock.py#L6-L37)).
  Position and ETA come from Gradio's queue on top.

### Inference servers (queue, no position)

- **Triton**: per-model queue policy; `max_queue_size`: "A request will be rejected immediately if it can't be
  enqueued because the queue is full" (default 0, unbounded); `timeout_action` REJECT or DELAY
  ([`model_config.proto` L1051-1113, `common` `main` `82f8bc7`, 2026-09-11](https://github.com/triton-inference-server/common/blob/82f8bc7efd8f7d175122eb225ee0fb5c9eb3581d/protobuf/model_config.proto#L1051-L1113)).
  Dynamic batcher holds requests up to `max_queue_delay_microseconds` to form a batch
  ([batcher docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)).
  No per-request position is reported.
- **TorchServe**: `batch_size` and `max_batch_delay` (ms) aggregate requests
  ([docs](https://docs.pytorch.org/serve/batch_inference_with_ts.html)); the page carries a "Limited Maintenance …
  no longer actively maintained" banner.
- **gunicorn** (the inference host): a sync worker serves one request; others wait in the listen `backlog` (default
  2048), invisible to the client; `--timeout` kills a worker silent for that long, not a waiting request
  ([`config.py` `Backlog`, `Timeout`, `master` `5ced50e`](https://github.com/benoitc/gunicorn/blob/5ced50eedef45f46fa77702f6a6c5e3272bb9278/gunicorn/config.py#L735-L752)).

**Common shape across all of them:** one bounded FIFO in the application process, admission refused at once when
full, the worker pulls from the head; position/ETA only where a UI wants it (Gradio), sent as periodic messages on a
held-open response.

## 2. Mechanism options under this project's constraints

### 2.1 Streaming queue lines on the same NDJSON answer (fits ADR 0023)

- **nginx relays them at once.** "When buffering is disabled, the response is passed to a client synchronously,
  immediately as it is received"; the `X-Accel-Buffering: no` response header turns buffering off
  ([`proxy_buffering`](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_buffering)). The check service
  already sends it (`open_stream`, `webapp/front/check_service.py`).
- **Periodic lines keep the connection alive.** `proxy_read_timeout` "is set only between two successive read
  operations, not for the transmission of the whole response"
  ([docs](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_read_timeout)): a line every few seconds
  means the front's 190 s never fires during a wait.
- **The page can read them.** The page uses XHR (OPS-15 D16); `responseText` is readable in the LOADING state ("The
  response body is being received"), with `progress` events throttled to "roughly 50ms"
  ([XHR Standard §3.4 and the response-body steps of `send()`, last updated 2026-11-11](https://xhr.spec.whatwg.org/)); its `timeout` defaults to 0
  (none). `parts()` in `webapp/static/index.html` already yields lines as they complete.
- **The body is close-delimited** today (`close_connection = True`, HTTP/1.0 from `BaseHTTPRequestHandler`), so no
  chunking change is needed.
- **ADR 0043 is kept (D1).** ADR 0043 keeps "too large, not an image, unreadable, busy at its gate" as HTTP
  statuses because they come before the stream opens. With canonicalization before the queue, every refusal
  (`too_many_pixels` and `unreadable` included) still comes before the 200, for a visitor who waits as for one who
  does not. The stream opens at the preview, as today; the queue lines come after the preview and before the host's
  segmentation line. *(Superseded: the first version queued before canonicalization, which turned those refusals
  into error lines for a waiter and needed an amendment to ADR 0043.)* The public line order still gains a line
  type between existing ones (`openapi.json`, `llms.txt`, ADR 0035's callers).

### 2.2 nginx as the queue: no

- `limit_conn`: "When this limit is exceeded, the server will return the error"; default `limit_conn_status 503`; a
  connection is counted once "the whole request header has already been read"
  ([docs](https://nginx.org/en/docs/http/ngx_http_limit_conn_module.html)). No queueing.
- `limit_req … burst`: excessive requests "are delayed until their number exceeds the maximum burst size", then
  refused ([docs](https://nginx.org/en/docs/http/ngx_http_limit_req_module.html)). It meters a *rate* (leaky bucket),
  not "one in flight", so it would release the next request on a timer, not when the worker frees, and tells the
  client nothing.
- `queue number [timeout=time]` in `upstream`: exactly a waiting room (502 when full or timed out), but "available as
  part of our commercial subscription"
  ([docs](https://nginx.org/en/docs/http/ngx_http_upstream_module.html#queue)). Open-source `server … max_conns`
  (since 1.11.5) caps connections but, without `queue`, does not hold the excess.
- Conclusion: nginx stays a coarse outer cap; the queue and its messages live in the check service.

### 2.3 The queue inside `check_service.py`

- **Python's locks are not FIFO.** For `Lock`, "which one of the waiting threads proceeds is not defined"; Condition
  docs promise no wake order ([threading, Python 3.15.2 docs](https://docs.python.org/3/library/threading.html)).
  A FIFO needs explicit order (AUTOMATIC1111's `FIFOLock` above).
- **Shape:** a `collections.deque` of waiter tokens and a `busy` flag under one `threading.Condition`. Enter: refuse if
  `len(deque) >= MAX_WAITING`, else append. Each waiter loops `cond.wait(timeout=3)`; it proceeds when it is
  `deque[0]` and not `busy`; otherwise its position is `deque.index(me) + (1 if busy)`. Leave: pop, `busy=False`,
  `notify_all()`. A waiter that gives up removes itself and `notify_all()`s. A deque beats a ticket counter
  (`my_ticket − now_serving`) here because leavers make the counter's arithmetic wrong without extra bookkeeping.
  `notify_all` to ≤3 waiters is free.
- **Detecting a visitor who left (D2).** Two checks, the first doing the work:
  - **The front's nginx closes its upstream connection when the client goes** (`proxy_ignore_client_abort off`, the
    default: "Determines whether the connection with a proxied server should be closed when a client closes the
    connection without waiting for a response",
    [docs](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_ignore_client_abort)). The visitor's TLS
    session reaches that nginx through the proxy's stream block, and a stream session ends when either side closes
    unless `proxy_half_close` is on (off by default, since 1.21.4,
    [docs](https://nginx.org/en/docs/stream/ngx_stream_proxy_module.html#proxy_half_close)), so a browser's close is
    passed along the chain.
  - **The waiter checks its socket for end-of-file**, about once a second, between queue lines. Once the body is
    read, the front's nginx sends nothing more on that connection (HTTP/1.0 to the upstream by default,
    [`proxy_http_version`](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_http_version)), so a
    readable socket whose `recv(1, MSG_PEEK | MSG_DONTWAIT)` returns `b""` means the peer closed
    ([`socket.recv`](https://docs.python.org/3/library/socket.html#socket.socket.recv),
    [`select.poll` and `POLLRDHUP`](https://docs.python.org/3/library/select.html#poll-objects)). nginx checks its
    own clients the same way: `ngx_http_upstream_check_broken_connection` in
    [`src/http/ngx_http_upstream.c`](https://github.com/nginx/nginx/blob/master/src/http/ngx_http_upstream.c) peeks
    with `recv(..., MSG_PEEK)` or uses `EPOLLRDHUP`. This does not depend on a write failing.
  - **Backstop: a failed queue-line write** raises `BrokenPipeError` or `ConnectionResetError`, both `OSError`s
    ([exceptions docs](https://docs.python.org/3/library/exceptions.html#BrokenPipeError)); on TCP the first write
    after the peer's close can still succeed, so this alone notices a leaver one or two lines late (~3-6 s). The
    existing code already treats a failed write as "visitor gone" (`send_preview`).
  - **A visitor who vanishes without closing** (a phone that loses its network) sends no FIN, and nginx's small
    writes still fit the kernel's send buffer, so nothing fails until TCP gives up (minutes;
    [`send_timeout`](https://nginx.org/en/docs/http/ngx_http_core_module.html#send_timeout) only counts while a write
    is blocked). The waiter's wait cap (§3) bounds it. TCP keepalive on the stream block's `listen 443`
    (`so_keepalive`, [docs](https://nginx.org/en/docs/stream/ngx_stream_core_module.html#listen)) would notice
    sooner, but that listener serves the proxy's other sites too: not proposed.
  - **The same check while the photo crosses.** Today a crossing goes on after its visitor has left. With D2 the
    check runs during the upload to the inference host too: a visitor gone mid-crossing stops the crossing, and the
    host's nginx discards a partial upload before the worker sees it (`proxy_request_buffering on` on the host,
    `webapp/deploy/coffee-cv.nginx.conf.template`). Once the photo has crossed, the host's worker classifies it
    regardless, so the gate is held until its answer, as today (the host's `limit_conn 1` would refuse the next
    photo otherwise).
- **Not verified by test:** how many milliseconds the close takes through the stream hop and the front's nginx; to
  be measured with a curl that disconnects mid-wait.
- **Threads.** `ThreadingHTTPServer` makes one thread per request; a waiter is one blocked thread, cheap.
  `ThreadingMixIn.daemon_threads` decides whether the server waits for its threads
  ([socketserver docs](https://docs.python.org/3/library/socketserver.html)); `ThreadingHTTPServer` sets it `True`
  (checked on Python 3.12.16), so a stop does not wait for waiters.

### 2.4 Where to queue, memory, and a full queue

- **Queue the canonical photo, not the upload (D1).** Canonical photos at the front's settings (kept up to 18 MP,
  over that area-averaged to at most 15 MP, quality 90, effort 3) measured 1.72 MB for a 12.5 MP Pixel photo and
  1.07-3.11 MB for 50 MP ones ([OPS-22 §2](../../docs/ops-0022_ticket_front_fast_canonicalization.html)). Ten
  waiting are about 10-30 MB; allow 5 MB each for an unusual photo, 50 MB. The preview's memory is freed once its
  line has gone out.
- **Canonicalization stays one at a time.** It peaks at about 470 MB at 50 MP under `MemoryMax=600M` (OPS-22 R3:
  409-477 MB). With 50 MB of waiting photos beside it the peak is about 520 MB: under the cap, but the log's
  `peak_mb` is to be read after release.
- **Uploads waiting for canonicalization are spooled to disk.** Today the whole body (≤ 40 MB + form) is read into
  memory before the gate (`analyze`: `body = self.rfile.read(length)`). If several uploads arrive together, each
  waits a few seconds for the canonicalization gate; held in RAM, ten 40 MB bodies would exceed the cap. Leaving the
  body unread in the socket is fragile: the front's nginx writes it to the check service after buffering it
  (`proxy_request_buffering` on by default, "the entire request body is read from the client before sending",
  [docs](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_request_buffering)), and
  `proxy_send_timeout` (60 s between two writes) would cut a body left unread too long. So: read the body in chunks
  to a temporary file (a systemd `CacheDirectory=`, or the unit's `PrivateTmp` if `/tmp` is not tmpfs on the
  proxy), canonicalize from it when the gate is free, delete it.
- **Admission before the body is read.** A place is taken when the request's headers arrive and kept until the
  answer ends or the visitor leaves; places count photos waiting for canonicalization, being canonicalized and
  waiting to cross, not the one being answered. When none is free, the body is read and dropped (as the oversize
  path does today: an upstream that answers without reading risks nginx's write failing into a 502, which the
  front shows as "offline") and the answer is a 503.
- **Full queue:** 503 with `Retry-After: <seconds>`: "When sent with a 503 … Retry-After indicates how long the
  service is expected to be unavailable" ([RFC 9110 §10.2.3](https://www.rfc-editor.org/rfc/rfc9110#section-10.2.3),
  [§15.6.4](https://www.rfc-editor.org/rfc/rfc9110#section-15.6.4)). The page's existing busy retries
  (`BUSY_RETRY_S = [3, 6, 12]`) stay for that case.

### 2.5 Pipelining the next crossing behind the current classification

- Possible in principle: the host's nginx buffers the whole upload before the app sees it
  (`proxy_request_buffering on`, `webapp/deploy/coffee-cv.nginx.conf.template`), and a second request would wait in
  gunicorn's backlog while the worker finishes. It saves up to min(crossing, inference) per queued photo (~5-10 s).
- Costs: the host's `limit_conn 1` must become 2 (it counts a request from its headers, i.e. from the start of the
  crossing), the front's one gate splits into "canonicalize + cross" and "host busy", and the next
  canonicalization would overlap the current preview build, which ADR 0043's consequences keep apart for memory.
  None of the systems in §1 does this; their queue is in front of a local worker. **Not worth it at hobby traffic**;
  revisit if the log shows queues forming often.
- *With D1:* the canonical photos are already made and in RAM, so the overlap with canonicalization is gone and only
  the host's gate is in the way. With 10 places this is the first lever if waits run long: it would cut each
  queued photo's share of the wait from crossing + inference to about max(crossing, inference), roughly a third.
  Still not proposed for the first version.

## 3. Recommended design sketch (after D1, D2)

| Option | Complexity | Memory on the front | ADR 0023/0043 | On disconnect |
| --- | --- | --- | --- | --- |
| Today (503 + page retries 3/6/12 s) | none | 1 photo | fits | nothing held |
| nginx `limit_req burst` | config only | N bodies on nginx disk + N threads | fits, but no position | nginx drops it |
| FIFO gate before canonicalization (first version) | ~80 lines + page handler | 1 photo + spooled bodies | some refusals become lines (amend 0043) | write fails → leaves |
| **Canonicalize, preview, then queue the canonical photo (D1)** | ~120 lines + page handler | ≤ ~50 MB of canonical photos + 1 canonicalization | fits; one new line type after the preview | EOF check → leaves (D2) |
| Gradio-style join + SSE | high | as above | contradicts 0023 (token, SSE) | session cleanup |

- **The path of one upload.** Header arrives → take a place, or 503 `queue_full` (body drained) → read the body to
  a spool file → wait for the canonicalization gate (one at a time; no lines, the stream is not open yet) →
  canonicalize; refusals here are HTTP statuses as today → open the 200 stream, start the preview thread → join the
  crossing FIFO with the canonical photo in RAM → if it is not first and the host is busy, send queue lines until
  it is → cross, relay the host's lines as today → release the place.
- **Two gates.** The canonicalization gate: a plain lock held through canonicalization and the preview build (their
  memory must not overlap). The crossing gate: the FIFO (`deque` of waiters under one `threading.Condition`), held
  from the crossing to the end of the host's answer, as the `crossing` lock is now.
- **Line.** `{"part": "queue", "position": N, "eta_s": T}`, after the preview line and before the host's
  segmentation line: `N` = photos ahead including the one being answered (1 = "next"); `T` = whole seconds until
  this visitor's answer, or `null` until there is history. Sent on joining when the visitor has to wait, every 3 s,
  and at once when `N` changes; never once the visitor's photo starts crossing. A visitor who does not wait gets
  no queue line: their answer is today's.
- **Limits.** `QUEUE_PLACES = 10` beside the photo being answered (D1: "at least 10"). A waiter still waiting at
  **300 s** gets an error line `outcome: "busy"` and is dropped; queue lines keep the front's `proxy_read_timeout
  190s` from firing, so it stays. The refusal when full: 503 `{"error": "the classifier is busy with other
  photos"}` plus `Retry-After` = the current ETA of the last place.
- **ETA.** With D1 each waiting photo's canonical size is known, so the crossing can be estimated per photo:
  `cross(b) = b / R`, with `R` the median link rate of the last ~20 crossings (`canonical_bytes / crossing_ms`,
  seeded at 2.1 Mbit/s), and `I` the median of the last ~20 host times (`to_end_ms`, seeded at 9.4 s). For a waiter:
  `eta = max(left on the current photo, 2) + Σ over photos ahead (cross(b) + I) + cross(own) + I`. Medians, not
  Gradio's all-time mean, so one slow crossing or a cold start does not skew it. Shown rounded up to 5 s; at 10
  ahead it is about 2.5-3.5 minutes.
- **Disconnect (D2).** Every second a waiter checks its socket for end-of-file (§2.3), and every queue-line write
  can fail; either removes it from the FIFO, frees its canonical photo, `notify_all()`s and logs
  `outcome: "left_queue"`. A visitor gone before their turn to canonicalize is dropped there too (its spool file
  deleted, `left_before_canonical`). The same check during the crossing stops an upload whose visitor has gone
  (`left_crossing`); after the crossing the host's answer is waited out, as today.
- **nginx (front).** `limit_conn coffee_cv_front_inflight 12` (10 places + the photo being answered + 1, so the
  check service's 503 with `Retry-After` is the usual refusal, not nginx's own `@busy`); `proxy_read_timeout 190s`
  unchanged. Inference host: unchanged (`limit_conn 1` backstop stays right while the front sends one at a time).
- **Page.** On a `queue` part: keep the preview on screen with the spinner, show "2 photos ahead of yours, answer in
  about 35 s" ("Yours is next" at N=1), update in place; the rest as today. Leaving the page closes the XHR's
  connection, which is all D2 needs from it. Timeline (OPS-3): when the first queue line and the last one came.
- **Log (front's request line).** `queue_position` on joining, `queue_wait_ms`, `eta_first_s` (to measure the ETA
  against the real wait), `queue_lines`, outcomes `queue_full`, `left_queue`, `left_before_canonical`,
  `left_crossing`, and `peak_mb` with the waiting photos' total bytes beside it; OPS-8 §3's traffic question can be
  answered from these after a few weeks.

## 4. Batching across visitors

- The mechanism elsewhere: Triton's dynamic batcher and TorchServe's `batch_size`/`max_batch_delay` hold requests a
  bounded time to fill a batch (§1). Both assume a variable batch dimension and enough concurrent requests.
- Here: DINOv3's LiteRT graph has a fixed batch of 8 (`"batch": 8` in the `models/*.litert/manifest.json` read;
  encoder/decoder batch 1), ADR 0022's exact forms. A photo's 40 patches are already 5 full batches, so a second
  photo adds 5 more full batches: **no throughput gain** at batch 8. A gain would need re-exporting DINOv3 at a
  larger batch (ADR 0022 conversion, more GPU memory on a 7.7 GB host with ~3.6 GB free, measured speed-up unknown),
  and the segmenter runs one photo at a time anyway. With low traffic two photos rarely wait together. **Not worth
  it now**; the owner's "batching only if memory allows" can stay closed until the queue log shows sustained waits.

## 5. Not found, not verified, open questions

- **Not verified by test:** how soon nginx closes the upstream connection when a visitor leaves mid-wait through the
  proxy's stream (SNI) hop, i.e. how fast the waiter's write fails; measure with a disconnecting curl.
- **Not found:** any first-party doc describing a visible queue position for ZeroGPU's own GPU queue; ComfyUI and
  Triton report no ETA. A1111's `FIFOLock` source cites a gist as its origin (not read).
- Whether `/tmp` on the proxy is tmpfs (decides the spool location).
- **Answered by the owner (OPS-8 D1, D2):** the old questions 1 (ADR 0043: kept, refusals stay statuses) and 3
  (limits: 10 places) and the leaver rule.
- **Open for the owner:**
  1. The queue line changes the public API's line order for callers who wait (ADR 0035): acceptable, or should API
     callers without the page get today's immediate 503 (e.g. queue lines only when the request asks for them)?
  2. The 300 s wait cap for a waiter, and whether a newcomer whose ETA is already over it is refused at once.
  3. ETA wording and rounding on the page; whether to show position, time, or both.
  4. Revisit pipelining (§2.5) once the log shows how long queues get; agreed?
