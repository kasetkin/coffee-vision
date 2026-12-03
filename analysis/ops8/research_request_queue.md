# OPS-8: a FIFO queue with place and wait in front of the one inference worker

Research for [OPS-8](../../docs/ops-0008_ticket_webapp_request_queue.html) (stub, §3 questions), 2026-12-03, on the
local checkout at `57b1165` (`main`). A recommendation for the owner, not a decision: nothing in the webapp, its
deploy templates or the ADRs was changed. Sources are primary (source code at a named commit, official docs, specs);
each claim links to the file and lines or section read.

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
- For this project: **a small FIFO gate inside `check_service.py`** (a `deque` of waiters under one
  `threading.Condition`, replacing the non-blocking `crossing` lock), entered after the upload's header checks and
  before canonicalization; a waiting visitor's request opens the 200 NDJSON stream early and gets
  `{"part": "queue", "position": N, "eta_s": T}` lines every ~3 s until their turn, then the usual preview and
  host lines. **At most 3 waiting** (4 in all), refused with a 503 and `Retry-After` when full; waiting bodies
  spooled to disk, not held in memory; ETA = median of the last ~20 gate hold times × places ahead + time left on
  the current one. A failed write of a queue line removes the waiter. Front nginx: `limit_conn` 1 → 4 (§3).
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
- **The cost against ADR 0043.** ADR 0043 keeps "too large, not an image, unreadable, busy at its gate" as HTTP
  statuses because they come before the stream opens. A visitor who must wait gets a 200 before their photo is
  canonicalized, so for them `too_many_pixels`, `unreadable` and a canonicalization `failed` become error lines
  (`{"part": "error", "outcome": ...}`). The cheap header checks (size, format, `upload_check.refusal`) still run
  before the gate and stay statuses. A visitor who does not wait sees today's behaviour exactly, if the stream
  opens early only when there is a wait. `coffeecv/canonical.py` has no public header-only pixel probe (the ceiling
  is checked inside the decode, `_check_size`, L344), so the pixel refusal cannot cheaply move before the gate
  without one. This changes the public line order (`openapi.json`, `llms.txt`, ADR 0035's callers): an ADR
  amendment to 0023/0043.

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
- **Detecting a visitor who left.** The front's nginx closes its upstream connection when the client goes
  (`proxy_ignore_client_abort off`, the default,
  [docs](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_ignore_client_abort)). The waiter's next
  write then fails with `BrokenPipeError` (EPIPE) or `ConnectionResetError` (ECONNRESET), both `OSError`s
  ([exceptions docs](https://docs.python.org/3/library/exceptions.html#BrokenPipeError)); on TCP the first write
  after the peer's close can still succeed and the error shows on the next one, so a leaver is noticed within one
  or two line intervals (~3-6 s). The existing code already treats a failed write as "visitor gone" (`send_preview`).
- **Threads.** `ThreadingHTTPServer` makes one thread per request; a waiter is one blocked thread, cheap.
  `ThreadingMixIn.daemon_threads` decides whether the server waits for its threads
  ([socketserver docs](https://docs.python.org/3/library/socketserver.html)); `ThreadingHTTPServer` sets it `True`
  (checked on Python 3.12.16), so a stop does not wait for waiters.

### 2.4 Where to queue, memory, and a full queue

- Today the whole body (≤ 40 MB + form) is read into Python memory *before* the gate (`analyze`: `body =
  self.rfile.read(length)`), and canonicalization peaks up to ~460 MB inside it under `MemoryMax=600M`. Three
  waiters holding 40 MB each beside a 460 MB peak would reach the cap. **So a waiter's body goes to disk** (read in
  chunks to a temporary file; reread when its turn comes), or the gate is entered before the body is read.
- Entering before reading is fragile: the body sits in nginx's request buffer (on disk, `proxy_request_buffering` on
  by default, "the entire request body is read from the client before sending",
  [docs](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_request_buffering)), but nginx then writes
  it to the check service and `proxy_send_timeout` (default 60 s, between two writes) would cut a waiter whose body
  does not fit the loopback socket buffers. Read first, spool, then wait.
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

## 3. Recommended design sketch

| Option | Complexity | Memory on the front | ADR 0023/0043 | On disconnect |
| --- | --- | --- | --- | --- |
| Today (503 + page retries 3/6/12 s) | none | 1 photo | fits | nothing held |
| nginx `limit_req burst` | config only | N bodies on nginx disk + N threads | fits, but no position | nginx drops it |
| **FIFO gate in check service + queue lines** | ~80 lines + page handler | 1 photo + spooled bodies on disk | one new line type; some refusals become lines for waiters (amend 0043) | write fails → leaves queue |
| Gradio-style join + SSE | high | as above | contradicts 0023 (token, SSE) | session cleanup |

- **Where.** In `check_service.py`, in place of `crossing.acquire(blocking=False)`: header checks → read body →
  if nobody is in or ahead, proceed as today (no queue line, the stream opens at the preview); else spool body to
  disk, open the 200 stream, emit queue lines until first in line, reread the body, then canonicalize and go on as
  today. The gate is held through canonicalize + crossing + answer, as the lock is now.
- **Line.** `{"part": "queue", "position": N, "eta_s": T}`: `N` = photos ahead including the one being answered
  (1 = "next"); `T` = whole seconds until this visitor's *answer*, or `null` until the gate has history. Sent on
  entering and every 3 s, and at once when `N` changes. No queue line once the visitor's turn starts; the preview
  follows.
- **Limits.** `MAX_WAITING = 3` (4 in all, one being answered); a newcomer is refused also when its ETA at
  admission would exceed **120 s**; a waiter still waiting at **150 s** gets an error line `outcome: "busy"` and
  leaves (stays inside the front's `proxy_read_timeout 190s` even if the lines stopped). The refusal: 503
  `{"error": "the classifier is busy with another photo"}` plus `Retry-After` = the current ETA of the last place.
- **ETA.** Keep a `deque(maxlen=20)` of gate hold times (canonicalize + crossing + answer, i.e. what the log line's
  `total_ms` minus `read_ms` measures), seeded at start-up with ~25 s (3 s canonicalize + ~10 s crossing at 2.1
  Mbit/s + 9.4 s inference; replace with the log's real median). `S = median(deque)`. For a waiter with `k` waiting
  ahead: `eta = max(S − elapsed_current, 2) + k·S + S`. A median, not Gradio's all-time mean, so one 40 s crossing
  or a cold start does not skew it; the crossing could later be modelled per photo from `canonical_bytes` / the
  measured link rate, but the photo's canonical size is unknown until its own canonicalization, so the median is the
  honest first version. Show it rounded up to 5 s ("about 35 s").
- **Disconnect.** A failed queue-line write (`OSError`) removes the waiter, deletes its spooled body,
  `notify_all()`s, logs `outcome: "left_queue"`. A visitor who leaves mid-answer is as today (the crossing goes on).
- **nginx (front).** `limit_conn coffee_cv_front_inflight 4` (MAX_WAITING + 1) as the outer cap, so nginx's own
  `@busy` 503 becomes rare and the check service's queue-full answer (with `Retry-After`) is the usual one;
  `proxy_read_timeout 190s` unchanged. `client_body_buffer_size` unchanged (bodies on nginx's disk). Inference host:
  unchanged (`limit_conn 1` backstop stays right while the front sends one at a time).
- **Spool location.** A file under the unit's private `/tmp` (`PrivateTmp=true`) only if `/tmp` is disk on the
  proxy; if it is tmpfs its pages count against the cgroup's memory, so use a systemd `CacheDirectory=` instead.
- **Page.** On a `queue` part: keep the spinner, show "2 photos ahead of yours, answer in about 35 s" (and "Yours is
  next" at N=1), update in place; the preview and the rest as today. Timeline (OPS-3): add when the first queue line
  and the last one came, so `queue_wait_ms` shows in the page's own record.
- **Log (front's request line).** `queue_position` at arrival, `queue_wait_ms`, `eta_first_s` (to measure the ETA's
  error against the real wait), `queue_lines`, outcomes `queue_full` and `left_queue`, and the gate's hold time; the
  OPS-8 §3 traffic question (rate of 503s and overlaps) can be answered from these after a few weeks.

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
- **Open for the owner:**
  1. Accept that for a *waiting* visitor, "too many pixels" and "unreadable" arrive as error lines after a 200, not as
     statuses (an amendment to ADR 0043), or add a header-only pixel probe in `coffeecv/canonical.py` so only
     "unreadable" moves?
  2. The new first line changes the public API's line order for callers who wait (ADR 0035): acceptable, or should
     API callers without the page get today's immediate 503 (e.g. queue lines only when the request asks for them)?
  3. Limits: 3 waiting, 120 s admission cap, 150 s give-up: right for this site?
  4. ETA wording and rounding on the page; whether to show position, time, or both.
  5. Revisit pipelining (§2.5) only if the log shows queues forming; agreed?
