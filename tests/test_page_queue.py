"""The page waits in the front's queue (ticket OPS-8 P4; ADR 0044; D16, D26, D27). Plain unittest, stdlib only.

    python -m unittest tests.test_page_queue

webapp/static/index.html asks GET /queue before each upload and holds the photo in the browser while no place is
free, shows each progress line numbered by stage (OPS-31 D1, D2) with the result's countdown between them, and
offers Cancel before and after the upload. Its words come from elsewhere, so these tests hold them, as text, to where
they come from: the check service's stage words and busy answer; its waits are the server's answers' (D17), with no
copy of serving.toml's retry bounds. What runs is checked in a browser (the plan's P4 checks); the timeline it sends
is held to the schema by tests/test_timeline_schema.py.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INDEX = (REPO / "webapp" / "static" / "index.html").read_text()
SCRIPT = INDEX.split("<script>")[1].split("</script>")[0]
sys.path.insert(0, str(REPO / "webapp" / "front"))
import photo_queue  # noqa: E402


def js_function(name: str) -> str:
    found = re.search(rf"(?:async )?function {name}\(.*?\n\}}", SCRIPT, re.S)
    assert found, f"the page has no {name}()"
    return found[0]


class ThePageAsksBeforeItUploads(unittest.TestCase):   # D16
    def test_its_waits_are_the_servers(self):   # D17: the page gets its timings from the server's answers
        """No copy of serving.toml's retry bounds: GET /queue's retry_s and a 503's or a 429's Retry-After are already
        kept between them by the check service and the front's nginx."""
        self.assertNotIn("QUEUE_RETRY_S_MIN", SCRIPT)
        self.assertNotIn("QUEUE_RETRY_S_MAX", SCRIPT)
        self.assertIn("retryS(q.retry_s, ", js_function("askQueue"))
        self.assertIn("retryS(Number(res.header('Retry-After')), ", js_function("postAnalyze"))

    def test_each_upload_waits_for_a_place_first(self):
        post = js_function("postAnalyze")
        self.assertLess(post.index("await waitForPlace("), post.index("await send("))
        self.assertIn("fetch('/queue', {cache: 'no-store'})", js_function("askQueue"))

    def test_a_429_waits_its_retry_after(self):   # D25: the front's nginx names retry_s_max
        self.assertRegex(js_function("askQueue"), r"(?s)status === 429\) \{\s*return \{go: false, retryS: retryS\("
                                                  r"Number\(res\.headers\.get\('Retry-After'\)\), ")

    def test_a_wait_the_server_names_is_taken_as_it_is(self):   # its fallback only when it names none
        retry = js_function("retryS")
        self.assertNotIn("Math.min", retry)
        self.assertNotIn("Math.max", retry)

    def test_a_lost_race_goes_back_to_waiting_and_offline_does_not(self):   # R2: any 503 but offline
        post = js_function("postAnalyze")
        self.assertIn("=== OFFLINE_ERROR) return res;", post)
        self.assertIn("res.header('Retry-After')", post)

    def test_the_fixed_busy_retries_are_gone(self):
        self.assertNotIn("BUSY_RETRY_S", SCRIPT)


class ThePageShowsTheLine(unittest.TestCase):   # D27
    def test_in_d27s_words(self):
        """The stages' words are OPS-31's since (ThePageNumbersTheStages); stage 4's are D27's, lower case (D11)."""
        for words in ("const ANY_MOMENT = 'any moment now';", "` · about ${left} s`"):
            with self.subTest(words=words):
                self.assertIn(words, SCRIPT)

    def test_the_full_line_in_d16s_words(self):
        self.assertIn("const LINE_FULL = 'The line is full: your photo will be sent as soon as a place frees up';",
                      SCRIPT)


class ThePageShowsTheWaitFromAdmission(unittest.TestCase):   # OPS-30 P2, D5, D6, D7
    """The answer opens at admission: the page shows its first progress line in place of a note of its own between
    the upload and the answer, and a refusal that comes as an error line as it shows the same refusal as a status.
    D7's words for a photo waiting for the canonicalizer, the queued ones, are superseded on the page by OPS-31 D9
    (ThePageNumbersTheStages)."""

    def test_no_note_of_its_own_between_the_upload_and_the_first_line(self):   # D5
        self.assertNotIn("Sending to the classifier...", SCRIPT)
        self.assertNotIn("SENDING", SCRIPT)
        self.assertNotIn("showSending", SCRIPT)

    def test_a_refusal_error_line_is_shown_as_the_same_refusal_as_a_status(self):   # D6
        """Its words, the format list opened for an unreadable photo, and the timeline's outcome refused, as a 400 or
        413 before the stream gave them."""
        line = js_function("showErrorLine")
        self.assertIn("renderRefused(errorLineMessage(part));", line)
        self.assertIn("opensFormats(part.message)", line)
        self.assertIn("opensFormats(data.error)", js_function("analyze"))
        self.assertRegex(js_function("errorLineOutcome"), r"\['offline', 'busy', 'refused'\]\.includes\(part\.outcome\)")
        self.assertIn("showErrorLine(part, r);", js_function("analyze"))


class ThePageNumbersTheStages(unittest.TestCase):   # OPS-31 P2, D1-D5, D9-D11
    """The note reads "Stage N of M: <stage> · Result ETA: T s" (D1): the page's stages are one ordered list, the
    upload first, then the check service's in their order; a stage's number is its place in the list and M the
    list's length, so a skipped stage keeps its number (D2, D5)."""

    def stages(self) -> list[tuple[str, str]]:
        found = re.search(r"const STAGES = \[(.*?)\n\];", SCRIPT, re.S)
        self.assertIsNotNone(found, "the page has no STAGES")
        return re.findall(r"^\s*\{name: '([a-z_]+)', words: (.*?)\},?$", found[1], re.M)

    def test_the_upload_then_the_check_services_stages_in_order(self):
        self.assertEqual([stage for stage, _ in self.stages()],
                         ["uploading", photo_queue.WAITING_TO_CANONICALIZE, photo_queue.CANONICALIZING,
                          photo_queue.QUEUED, photo_queue.CROSSING, photo_queue.CLASSIFYING])

    def test_numbered_from_the_list_m_its_length(self):   # D2: M computed, not written in the words
        note = js_function("stageNote")
        self.assertIn("STAGES.findIndex(s => s.name === stage)", note)
        self.assertIn("`Stage ${i + 1} of ${STAGES.length}: ${STAGES[i].words(ahead)}`", note)
        self.assertNotRegex(re.sub(r"^\s*//.*$", "", SCRIPT, flags=re.M), r"Stage \d|of \d+:")   # code, not comments

    def test_each_stage_in_d2s_words(self):   # D2, D10, D11; the plan's table
        words = dict(self.stages())
        self.assertEqual(words, {"uploading": "() => 'uploading'",
                                 photo_queue.WAITING_TO_CANONICALIZE: "() => 'waiting to be prepared'",
                                 photo_queue.CANONICALIZING: "() => 'preparing photo'",
                                 photo_queue.QUEUED: "inLine",
                                 photo_queue.CROSSING: "() => 'sending to the classifier'",
                                 photo_queue.CLASSIFYING: "() => 'classifying'"})
        self.assertIn("const inLine = n => `waiting in line: ${n} photo${n === 1 ? '' : 's'} ahead of yours`;",
                      SCRIPT)   # D11: OPS-8 D27's words, lower case, with its singular

    def test_the_time_is_the_results(self):   # D1, D3: "· Result ETA: 19 s", at 0 "· Result ETA: any moment now"
        self.assertIn("const RESULT_ETA = left => ` · Result ETA: ${left > 0 ? `${left} s` : ANY_MOMENT}`;", SCRIPT)
        self.assertIn("showNote(words, {etaS: Math.max(0, part.eta_s), words: RESULT_ETA});",
                      js_function("showProgress"))

    def test_the_full_lines_note_as_it_was(self):   # D4: not a stage; its time the wait before asking again
        self.assertIn("const ABOUT = left => left > 0 ? ` · about ${left} s` : ` · ${ANY_MOMENT}`;", SCRIPT)
        self.assertIn("showNote(LINE_FULL, {etaS: ms / 1000, words: ABOUT});", js_function("waitForPlace"))

    def test_a_time_comes_with_its_words(self):   # one argument, so no estimate can be passed without its words
        note = js_function("showNote")
        self.assertEqual(note.splitlines()[0], "function showNote(text, time = null) {")
        self.assertIn("time.words(left)", note)
        for call in re.findall(r"showNote\((.*)\);", SCRIPT):
            with self.subTest(call=call):
                self.assertRegex(call, r"^(?:[^,()]|\([^()]*\))*(?:, \{etaS: [^{}]+, words: [A-Z_]+\})?$")

    def test_the_time_is_not_read_aloud(self):   # only the stage's words are in the aria-live text
        self.assertIn('<div id="progress-note" aria-live="polite"><span id="progress-text"></span>'
                      '<span id="progress-eta" aria-live="off"></span></div>', INDEX)
        note = js_function("showNote")
        self.assertIn("progressEta.textContent = time.words(left);", note)
        self.assertEqual(note.count("progressText.textContent = "), 1)
        self.assertIn("progressText.textContent = text;", note)

    def test_the_two_waits_apart(self):   # D9, superseding OPS-30 D7 on the page; D10: no count in stage 2
        words = dict(self.stages())
        self.assertNotEqual(words[photo_queue.WAITING_TO_CANONICALIZE], words[photo_queue.QUEUED])
        self.assertEqual(words[photo_queue.WAITING_TO_CANONICALIZE], "() => 'waiting to be prepared'")   # no count


class ThePageCancels(unittest.TestCase):   # D26, D35
    def test_a_cancel_button_beside_the_note(self):
        self.assertRegex(INDEX, r'<div id="progress-note"[^>]*>.*?</div>\s*<button id="cancel-btn" type="button" '
                                r'hidden>Cancel</button>')

    def test_cancel_aborts_the_upload_and_ends_the_photo_as_cancelled(self):
        handler = re.search(r"cancelBtn\.addEventListener\('click', \(\) => \{.*?\n\}\);", SCRIPT, re.S)
        self.assertIsNotNone(handler, "the page has no Cancel handler")
        for step in ("clearPhoto();", "inFlight.abort();", "setBusy(false);", "endRun('cancelled', r);"):
            with self.subTest(step=step):
                self.assertIn(step, handler[0])

    def test_a_photo_that_never_got_a_place_has_its_wait_measured(self):   # D19: cancelled or left while held
        """Each wait, before the first upload (place_wait_ms) or after a lost race (that attempt's wait_ms), is
        measured when it ends, or when the photo ends during it: a Cancel or the page left."""
        post = js_function("postAnalyze")
        self.assertIn("r.waiting = {from: performance.now(), after: lost};", post)
        self.assertLess(post.index("await waitForPlace("), post.index("endWait(r);"))
        self.assertIn("endWait(r);", js_function("endRun"))
        end_wait = js_function("endWait")
        self.assertIn("w.after.waitMs = performance.now() - w.from;", end_wait)
        self.assertIn("mark(r, 'place_wait_ms', w.from);", end_wait)

    def test_an_abandoned_photo_aborts_its_upload_as_cancel_does(self):   # D35: the front drops it (D2, D11)
        """Another photo picked, or the page left: the photo in flight ends as abandoned and its open upload is
        aborted, so the check service does not answer it to nobody while the visitor's next photo waits behind it."""
        abandon = js_function("abandonRun")
        self.assertLess(abandon.index("inFlight.abort();"), abandon.index("endRun('abandoned');"))
        self.assertIn("abandonRun();", js_function("startRun"))
        pagehide = re.search(r"addEventListener\('pagehide', \(\) => \{.*?\n\}\);", SCRIPT, re.S)
        self.assertIsNotNone(pagehide, "the page has no pagehide handler")
        self.assertIn("abandonRun();", pagehide[0])
        self.assertNotIn("endRun('abandoned')", js_function("startRun") + pagehide[0])

    def test_cancel_shows_while_a_photo_is_in_flight(self):
        self.assertIn("cancelBtn.hidden = !busy;", js_function("setBusy"))


class ThePageShowsTheUpload(unittest.TestCase):   # OPS-30 P1, D4, R3; OPS-31 D1, D3
    """While the photo uploads the note says "Stage 1 of 6: uploading" (OPS-31 D1, D3) and the whole percentage
    uploaded, from the upload's own progress events: bytes sent over the total, no rate and no time left (D4), no
    photos ahead (D1)."""

    def test_in_d4s_words(self):   # OPS-31 D3: "Stage 1 of 6: uploading · 37%"
        self.assertIn("const UPLOADING = stageNote('uploading');", SCRIPT)
        self.assertIn("`${UPLOADING} · ${", js_function("uploadNote"))

    def test_no_events_leave_it_at_uploading(self):   # R3: a browser that sends none
        """Each attempt's note says "Stage 1 of 6: uploading" before its upload starts, so a browser that sends no
        progress event leaves it there until the upload has left."""
        post = js_function("postAnalyze")
        self.assertNotIn("showNote('');", post)
        self.assertLess(post.index("showNote(UPLOADING);"), post.index("await send("))

    def test_several_events_show_the_whole_percentage(self):
        """Each progress event of the upload, not the answer's, gives the note its share sent, rounded down so that
        100% means all of it; the note is only rewritten when the words change (showNote)."""
        send = js_function("send")
        self.assertIn("xhr.upload.addEventListener('progress', ", send)
        note = js_function("uploadNote")
        self.assertIn("Math.floor(100 * ", note)
        self.assertNotIn("Math.round", note)
        self.assertIn("showNote(uploadNote(", js_function("postAnalyze"))

    def test_a_total_not_computable_leaves_it_at_uploading(self):
        self.assertRegex(SCRIPT, r"(?s)function uploadNote\(sent, total\) \{\s*if \(!\(total > 0\)\) return UPLOADING;")
        self.assertIn("e.lengthComputable ? e.total : null", js_function("send"))

    def test_a_stale_photo_leaves_the_note_alone(self):
        post = js_function("postAnalyze")
        self.assertRegex(post, r"if \(!isStale\(\)\) showNote\(uploadNote\(")

    def test_no_photos_ahead_and_no_time_left(self):   # D1, D4: the photo holds no place while it uploads
        note = js_function("uploadNote")
        for word in ("ahead", "eta", "about"):
            with self.subTest(word=word):
                self.assertNotIn(word, note)


if __name__ == "__main__":
    unittest.main()
