# Running work on a remote machine

Read before starting, watching or syncing a run on a machine other than this one. The remote machine now is `bighome` (below); the VM (`powervpsssh`) that ran sweeps and served the live site before it was shut down for good on 2026-10-12. Ask the owner before starting work on a remote machine; the rest of this page holds for any of them.

## `bighome`

A desktop on the owner's home LAN, added 2026-12-20. SSH alias `bighome` (in `.private_ssh/config`), user `coffee-cv`, key `coffee-vision-devcontainer`; the user has no password and no sudo, so anything that needs root is the owner's, by hand.

- **CPU:** AMD Ryzen 7 2700X, 8 cores / 16 threads, 15 GiB RAM, about 110 GB free disk. Per core it is about 30% slower than this machine on single-threaded Python. On all 16 threads, in a 2-minute pure-Python test after a 1-minute warm-up (2026-12-20), it held about 1.55x this laptop's throughput: flat at 4.0 GHz and 76 C, while the laptop sat at 100 C and throttled from 3.6 to 3.1 GHz, losing about 4% during the test and still falling. So it is the place for long parallel CPU work. An earlier quick test that showed 4.6x was skewed by other load on the laptop.
- **GPU: not usable for training.** A GeForce GTX 770 (Kepler, compute capability 3.0, 2 GB) on the 470 legacy driver; current PyTorch builds do not support it. Treat `bighome` as CPU-only.
- **Network: slow.** It reaches the LAN through a 2.4 GHz-only USB Wi-Fi dongle (RTL8188EUS); its Ethernet port is unplugged. Over SSH from this machine: about 3 MiB/s up, 3.5 MiB/s down, so about 6 minutes per GB sent. Move data to it once and keep it there, and bring back results, not caches. Whether it can reach the DVC remote directly is untested (it holds no key for it). Re-measure if the owner changes the link.
- **Not set up yet (2026-12-20):** no checkout at `~/coffee-vision`, no `~/coffee-vision-venv`, no `uv`, no `dvc`; it has `git` and Python 3.12. `scripts/remote_launch.sh` defaults to those paths, so set them up before the first launch.
- **Being set up in OPS-39 (2026-12-20):** `~/coffee-vision` is a repository pushed from here (git remote `bighome` here), with `core.hooksPath=.githooks` and the owner's identity in its local config; `~/coffee-vision-venv` is built by `UV_PROJECT_ENVIRONMENT=~/coffee-vision-venv uv sync --locked --python 3.12.16`, with uv 0.12.19 and a uv-managed CPython 3.12.16 under `~/.local` (uv 0.12.19 offers no 3.12.16 download; it was installed with `uvx --from uv@latest uv python install 3.12.16`). The system `/usr/local/bin/exiftool` is broken (its Perl library is missing), so exiftool 13.25, this laptop's version, is in `~/.local/bin`, which is not on the SSH `PATH`: a command there that commits, or runs `leak_check`, starts with `export PATH=$HOME/.local/bin:$PATH` after activating the venv. Without it the hook fails on any staged photo, loudly, and the commit is refused.

## Launching and waiting

- Launch with `scripts/remote_launch.sh '<payload>' <ssh_host>`, which detaches the job from the SSH session so a dropped connection cannot kill it. Pass **only the payload and the host**: a `~/...` path argument is expanded by the local shell into this container's home before the script sees it, the remote `cd` fails, and the script still prints `LAUNCHED`. Its defaults are expanded on the remote machine, which is right.
- Get the completion notice by running `scripts/remote_wait.sh <ssh_host>` as a background command here: it blocks on the job's status file and returns when the job ends. `scripts/remote_watch.sh` tails the filtered log; `scripts/remote_log.sh` fetches a readable copy.
- To confirm new code actually ran, set `PYTHONUNBUFFERED=1` and look early for a line only the new code prints: a stale checkout once ran a whole benchmark without the change, and block-buffered stdout hides that for a long time.
- After a code sync, refresh the remote environment with `uv sync --locked` ([ADR 0007](../adr/0007-uv-for-every-environment.md)).

## Keeping the remote history and local history together

- **Before a run**, sync the remote checkout to local `main`; **after it**, bring its experiment commits home promptly. The longer both sides commit, the harder the merge.
- Sync by simple merges only ([ADR 0009](../adr/0009-simple-merges-only.md)), the procedure in OPS-1 §7 (`docs/ops-0001_ticket_webapp_release_isolation.html`): `git fetch <host> main:tmp/vm-sweep`, merge on a `tmp/merge-sweep` branch, check, `git merge --ff-only` into `main`; then push `main` to the remote's `tmp/from-local` and `git merge --ff-only` there.
- **At every code sync, copy the owner's private patterns too** (OPS-39 D5): `scp .private_claude/leak_patterns.txt <host>:coffee-vision/.private_claude/` (gitignored there, mode 600), so the remote's pre-commit hook checks what this one does. `python -m coffeecv.leak_check` there must report the pattern count, not "not found".
- `git reset --hard` discards every uncommitted tracked change in the tree, not only the commit being undone; it once wiped a day's uncommitted code on the VM. Commit or stash first, or undo with `git checkout <commit> -- <paths>`.
- Before trusting a remote run, check `git log` there matches what you meant to run.
