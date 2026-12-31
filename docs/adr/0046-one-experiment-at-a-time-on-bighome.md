---
status: accepted
---

# One experiment at a time on bighome

`bighome` runs one experiment at a time. A fit, a sweep, a segmenter run, an evaluation or an embedding job starts only when the one before it has ended, on the card or on the CPU alike. Several are queued in one detached payload, each step starting after the last. The owner decided this on 2026-12-31, after the machine went down that morning with two running.

The two were exp316, a head fit with its embedding on the card, and an OOD probe's embedding on the CPU in three processes of three threads. They ran together from 10:25 to the crash at about 11:25 (+05), with no clean shutdown. The warmer's log (`~/warmer/temps-2026-12.jsonl`, one line a minute) has the hour:

| | CPU (Tdie), mean / max | Card, mean / max | DIMM, max |
|---|---|---|---|
| Six fits, one after another, overnight | 49 / 62 C | 65 / 73 C | 42 C |
| The probe's embedding alone | 61 / 64 C | 36 / 39 C | 39 C |
| Both together | 80 / 84 C | 78 / 81 C | 57 C |

The CPU sat at 83 to 84 C for the last seven minutes, up to the last line before the crash; AMD's limit for this processor is 85 C. It had not read above 77 C in the log's nine days before. So the owner's explanation, overheating, fits, but it is not proven. The owner read the journal as root: it stops in the middle of normal work at 11:25:46, with no thermal message, machine check, graphics card fault, out-of-memory kill or panic, and the next boot, at 11:34, reports no hardware error. The owner had to press the reset button, so the machine was on and hung: not a power cut, not a protective power-off, and not an ordinary kernel panic, after which it restarts by itself in 10 s (`kernel.panic = 10`). A hang with nothing logged fits a CPU or memory that became unstable. Both run above their stock speed there, the CPU held at 4.0 GHz and the memory at 3,466 MT/s by DOCP, and both were hotter than in any earlier hour logged; the board's supply under the CPU's and the card's load together cannot be excluded. The rule avoids all of these.

Running two at once was tried to finish sooner. It saves little: the CPU job slowed beside the fit, two embedding jobs at once gained at most about 5% when measured (OPS-39 P5), and the crash cost more than the overlap could have saved.

## Consequences

- One job may still use several processes, as ML-50's two `segcrop` stages at a time did. What is ruled out is a second job beside it.
- The warmer, a DVC transfer and reading logs are not experiments and may run beside one. The night's six fits ran beside a DVC push.
- The warmer's log already records every sensor, so a run needs no temperature logger of its own; read it after a crash or a slow run.
- A wait for a job is written into the queue (`first && second`, or a loop on its status file), never left to a guess at when it will end.
- An experiment that must finish sooner goes to another machine, with the owner's word, not beside the one running here.

Source: [ML-51](../ml-0051_ticket_classifier_xl0v10_crops.html) D14, the owner, 2026-12-31.
