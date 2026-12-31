---
status: accepted
---

# One experiment at a time on bighome

`bighome` runs one experiment at a time. A fit, a sweep, a segmenter run, an evaluation or an embedding job starts only when the one before it has ended, on the card or on the CPU alike. Several are queued in one detached payload, each step starting after the last. The owner decided this on 2026-12-31, after the machine went down that morning with two running.

The two were exp316, a head fit with its embedding on the card, and an OOD probe's embedding on the CPU in three processes of three threads. They ran together from 10:25 to the crash at about 11:25 (+05), with no clean shutdown. In that hour the card's checks read 78 to 80 C, against at most 73 C over the night's six fits run one after another, and about 3 GB of memory was free. Overheating is the owner's likely explanation and is not proven: the kernel's log needs root and has not been read, and nothing recorded the CPU's temperature. The rule does not depend on which it was, since either way it was the two together that the machine had not been shown to stand.

Running two at once was tried to finish sooner. It saves little: the CPU job slowed beside the fit, two embedding jobs at once gained at most about 5% when measured (OPS-39 P5), and the crash cost more than the overlap could have saved.

## Consequences

- One job may still use several processes, as ML-50's two `segcrop` stages at a time did. What is ruled out is a second job beside it.
- The warmer, a DVC transfer and reading logs are not experiments and may run beside one. The night's six fits ran beside a DVC push.
- A wait for a job is written into the queue (`first && second`, or a loop on its status file), never left to a guess at when it will end.
- An experiment that must finish sooner goes to another machine, with the owner's word, not beside the one running here.

Source: [ML-51](../ml-0051_ticket_classifier_xl0v10_crops.html), the owner, 2026-12-31.
