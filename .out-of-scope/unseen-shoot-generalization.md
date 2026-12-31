# Unseen-shoot generalization by software alone

The classifier is weak on shoots it did not train on. The problem is real and stays recorded in [docs/status.md](../docs/status.md), but no split by shoot, evaluation on held-out shoots, or training lever aimed at it is proposed on the present dataset.

## Why this is out of scope

The owner's judgment, 2026-12-31: "it is an existing problem, but we still need more photos to solve this problem. I think that with existing dataset it is impossible for us to resolve this generalization problem from software perspective only."

The pool of 2,129 photos has 1 dated shoot of Rwanda, 3 of Indonesia, 3 of Nicaragua, and 5 each of Peru, Vietnam and Kenya (ML-52, Background).

Deferred until there are more photos, not rejected for good. What would reopen it: new shoots, on other days and of other bags, in the countries that have few. ML-52 holds the design and its undecided questions.

## Prior requests

- [ML-52](../docs/ml-0052_ticket_unseen_shoots.html), closed by the owner 2026-12-31: test the classifier on shoots it never trained on.
