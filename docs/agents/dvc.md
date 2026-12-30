# DVC: moving data and trusting what it says

Read before moving data between machines, pushing to the remote, or committing after a DVC command. The remote's setup is in docs/development.md, "Dataset & DVC".

## Moving data

- **Use `dvc push` here and `dvc pull` (or `dvc fetch`) on the other machine.** Both verify hashes. Copying `.dvc/cache` objects with rsync or scp is retired: an interrupted `rsync --partial --ignore-existing` once left a truncated object under its final name, the retry skipped it, and a VM run failed with "image file is truncated".
- **Push explicit targets** (`dvc push models/<name>.pt.dvc`) and verify the objects. `dvc push --all-commits` has reported "Everything is up to date" while an object it collected was missing from the remote.
- **After the host reboots**, the remote (`dvcnewremote`, `webappremote`: yappy's Tailscale name) may not resolve here: Docker regenerates the container's `/etc/resolv.conf` with the LAN's resolver only, which knows no `*.ts.net` name ("Name or service not known"). Put Tailscale's resolver first, in place (the file is bind-mounted): `{ echo nameserver 100.100.100.100; cat /etc/resolv.conf; } > /tmp/r && sudo tee /etc/resolv.conf < /tmp/r > /dev/null`. Seen 2026-10-22 and 2026-10-27.
- `--all-commits` reads `.dvc/config` as of each commit. A remote declared in `.dvc/config.local` without a `url` makes every older commit fail with `ConfigError: expected 'url'`, logged as a WARNING with exit 0 (323 commits silently skipped once). Keep a local override self-sufficient: `dvc remote modify --local <remote> url ...`.

## The training host `bighome`

Two routes reach `bighome`, the second much faster:

- **Directly to the store, since 2026-12-22** (OPS-39 D2, changed by the owner). `dvcnewremote` is an SSH alias in `bighome`'s own `~/.ssh/config`, with its own key (`~/.ssh/dvc-store`), so `dvc pull` and `dvc push` there use the default remote as here. On the store's host the key is limited to SFTP (`restrict,command="internal-sftp"` in `sun`'s `authorized_keys`): no shell, but it can read and write whatever `sun` can. So anything that runs a command on the store (`dvc_inventory`'s remote `find`, the object check) runs from this laptop. Tested that day: a fetch of 301 files from the store and a push of 21 to a scratch folder beside it, every object matching its hash; no push to the store itself yet. The store is across the internet: about 0.9 MB/s down and 0.2-0.3 MB/s up, from this laptop too.
- **Through this laptop**, at 8-9 MB/s, for bulk data.

For the second route, `bighome`'s cache is a DVC remote here: `bighome`, in `.dvc/config.local` only, `url = ssh://coffee-cv@bighome/home/coffee-cv/coffee-vision/.dvc/cache` (a DVC 3 cache has a remote's `files/md5` layout). Since 2026-12-21 the `bighome` SSH alias goes over Tailscale and pins the host key with `HostKeyAlias`. Tested that day (OPS-39): DVC's SSH client (asyncssh) honours `HostKeyAlias`, and a fetch from `bighome`'s cache into an empty scratch cache and a push to a scratch remote there both moved 8.5 MB in 7 s on the Wi-Fi of the time, every object matching its hash. asyncssh, unlike OpenSSH, refuses an SSH config with a comment after a value on the same line (`Extra data at end`), so keep comments in `.private_ssh/config` on lines of their own. A `dvc status -c` against a cache that holds none of the target's objects prints "in sync" without connecting, so it proves nothing about the route. The link's speed, and when to check it before a bulk move, is in [remote-sweeps.md](remote-sweeps.md).

- **In:** `dvc push -r bighome <targets>` here, by explicit targets as always, then `dvc checkout <targets>` there (copies, OPS-39 D3), then the object check below, run against `bighome`'s cache. What a fit needs, about 37 GB, is every `canonicalize@` stage the crops read, `segcrop`, `merge_segpool`, `seg_ml40_adopt` (the segmenter), the weights `models_pretrained/verify.py` checks and EfficientViT-SAM XL0; `tests/test_dino_backbone.py` also needs the 15 originals in `coffeecv_dino/reference_photos.txt`, pushed file by file (`dvc push -r bighome <photo path>` works inside a tracked folder). An intake afterwards is a small push of the same targets: only new objects go.
- **A folder partly there is skipped, with "Everything is up to date" and exit 0.** If the target cache already has a folder's `.dir` object, DVC takes every file in it as present. Seven folders' `.dir` were on `bighome` without most of their photos (most likely taken along when the 15 reference photos were pushed one by one), so on 2026-12-22 a push of `dataset/` left out 443 of their files; pushing them by name, and with an empty `DVC_SITE_CACHE_DIR` (DVC's index of the remote), skipped them again. What worked: on `bighome`, move those `.dir` objects out of `.dvc/cache/files/md5`, then push the folders from here with `DVC_SITE_CACHE_DIR` set to an empty directory. The object check finds the gap; DVC's message does not.
- **Out (untested, OPS-39 D13):** a run's head is not in DVC until `--ship` copies it to `models/<name>.pt`, and `--ship` reads the run directory on the host that trained it, so a `bighome` run is shipped and `dvc add`-ed there. Its `.dvc` file comes home by git (`remote-sweeps.md`), and the object goes to `dvcnewremote` by `dvc push models/<name>.pt.dvc` there (or by `dvc fetch -r bighome` and `dvc push` here), then is checked on the store from here. Tested with the first real candidate shipped there.
- From a second worktree here, `dvc cache dir --local /workspace/.dvc/cache` shares this checkout's cache; a push reads only the cache and that worktree's `dvc.lock`.

## Trusting the result

DVC's last line is not the verdict. `dvc status --cloud` has printed "Cache and remote are in sync" after three warnings that objects were missing, and exited 0. Read the warnings; to verify, expand every `.dir` in `dvc.lock` and test each object:

```python
import yaml, json, pathlib
cache = pathlib.Path('.dvc/cache/files/md5')   # or the remote store's files/md5
lock = yaml.safe_load(open('dvc.lock'))
want = set()
for st in lock['stages'].values():
    for o in st.get('outs') or []:
        h = o.get('md5')
        if not h: continue
        want.add(h)
        if h.endswith('.dir') and (p := cache / h[:2] / h[2:]).exists():
            want |= {e['md5'] for e in json.load(open(p))}
print(sorted(h for h in want if not (cache / h[:2] / h[2:]).exists()))
```

Only `cache: false` outputs may come back missing, today each fine-tune's `models/seg/<name>.json` (eleven on 2026-10-29, `xl0_v3` to `xl0_v6_s42`): they live in git.

`dvc repro --dry` has said "cached, skipping" for a stage `dvc status` correctly reported as changed. Check `dvc status`, and after a run check that `outputs/config.json` holds the intended values.

## Keeping git and DVC apart

- Every DVC-tracked output stays gitignored (DVC writes a sibling `.gitignore`; if one goes missing, `git add -A` commits the data). Read what `git add -A` stages after DVC has touched the tree, and never `git add` a `dataset/` directory by name: that overrides `.gitignore`, and photos once landed in git history that way, permanently.
- `dvc exp run` can leave HEAD detached, and commits made afterwards land off-branch with no warning. Run `git rev-parse --abbrev-ref HEAD` after any `dvc exp` command; `HEAD` means check out the branch first. Recorded runs go through `dvc repro` (or the drivers that call it), not `dvc exp`.
- If a `.dir` hash differs between machines, compare the two listings entry by entry before assuming the data drifted; re-running the stage on one machine only mints a third hash. Precedent: an absolute path in a crop report (`5d0e9fd`).

## What `dvc status` shows on a clean checkout

No stage is frozen. From 2026-10-20 a stage whose recipe had moved on was frozen as the record of its run; by 2026-12-07 thirteen were, 31 instances, all segmenter fine-tunes and test-mask predictions. On 2026-12-09 ticket OPS-38 removed them all (D1, D2): the six fine-tunes still read, `xl0_v3`, `xl0_v4`, `xl0_v5` (`litert_export`'s older items and `NAMED_SEGMENTERS`), `xl0_v6_s42` (the same), `xl0_v7r_s123` (`seg_ml19_predict`, `litert_export`, `params.yaml`'s `seg_decoder`) and `xl0_v8_s42` (`seg_ml40_adopt`), are plain `.dvc` files under `models/seg`, each naming the stage that made it; their recipes are in their cards and in `dvc.lock` at `616f0eb`. ML-46's `xl0_v9_s42`, trained on `bighome`'s card and not for release, joined them on 2026-12-24 (`dvc.lock` at `8aef280`), and ML-47's `xl0_v10_s1`, adopted as `xl0_v10` by the stage `seg_ml47_adopt`, on 2026-12-30 (`dvc.lock` at `948f6ea`), after its seeds 42 and 123 of both sides on 2026-12-26. The other outputs, the masks and the fine-tunes nothing reads, leave both stores in OPS-38 P3. A stage frozen again would be listed here. ML-2's segmenter stages and ML-5's XL0-v1 and v2 were removed on 2026-10-21, and the ResNet trainer's `train` stage on 2026-10-20, each with its code; they are in git history, and their outputs in the DVC cache but for the encoder caches lost before (`data/seg_cache`, `data/seg_cache_ml5`, below). A clean checkout reports "Data and pipelines are up to date": anything else it reports is real.

## Cleaning the cache

Nothing leaves the cache until the remote holds it, and nothing leaves the remote, unless the owner names the set ([ADR 0028](../adr/0028-the-dvc-cache-is-never-the-last-copy.md), amended by OPS-37 D4). Every check reads the stores' files, through `python -m coffeecv.dvc_inventory`, never DVC's verdict. The tool is read-only: it parses every commit's `dvc.lock` and `.dvc` files and the working tree's, expands each `.dir` from the local cache, walks `.dvc/cache/files/md5`, and lists the remote with one `find` over SSH (or reads `--remote-listing FILE`, `<path> <size>` per line). It writes only into `--out`. Kept is every object a local branch's tip or the working tree names, as an output or a stage dependency. Every other object is in a category (A to G by output path, O for orphans that no commit names), with its objects and its local, remote and local-only sizes. "Local only" means no copy on the remote.

### Old data, by named set

`dvc gc --all-commits` keeps whatever any commit names, and history is kept (ADR 0009), so `gc` cannot remove old data. Old data goes by named set, in this order (OPS-37 D5):

1. **A fresh inventory, right before.** Run `python -m coffeecv.dvc_inventory --out /tmp/inv`. A branch made since the last inventory can name a candidate again (OPS-37 R7). Read `inventory.txt`: the table (per category its objects, sizes, the commits naming it and the newest), whether HEAD names a candidate, the commits it could not read, the `.dir` objects neither store expands, and the kept objects absent from each store. A `.dir` the local cache lacks is read from the remote, so the inventory after the local deletion still categorises the remote's objects. A DVC-stored kept object absent from a store is fixed first (`dvc push` or `dvc fetch` it).
2. **The owner's go**, per set, on these numbers, local and remote separately. A set's local-only part is deleted for good.
3. **The exact list.** Run it again with `--list A,B,...` naming the approved categories. It writes `list-local.txt` and `list-remote.txt`, one `files/md5/xx/yyyy` path per line, and never a kept object. It refuses to write a list while a commit cannot be read, or while a kept `.dir` is on the remote but neither store's copy could be read: the kept set would be incomplete (OPS-37 R2, R4). Never delete by pattern, by `gc` on the remote, or by a list from an older inventory.
4. **The local cache first.** `rm` exactly the files in `list-local.txt` under `.dvc/cache/`, logging every path to a file outside the repo. The workspace holds copies, not links, so no workspace file changes.
5. **Then the remote.** Take a fresh inventory and get the owner's go on the remote's numbers. Send `list-remote.txt` to the remote and delete exactly those files under the store (`/home/sun/dvc-store/`), in batches, logging each.
6. **List both stores again.** Run the inventory once more. Every listed object must be gone, and the report must show 0 DVC-stored kept objects absent from either store. `dvc status` must say "Data and pipelines are up to date".
7. **Record it.** Add an entry under "Objects deleted on the owner's go" below: the set, its size, the date, and the older checkouts that now fail.

### Routine `dvc gc`

Use `dvc gc --all-commits`, never `--workspace`. `--workspace` deletes what older commits' `dvc.lock` names: on 2026-10-20 that was 26.5 GB, 7,990 of 8,572 objects, most never pushed. `gc` deletes objects only this cache holds, and nothing warns about that. Before it runs, read each warning with `--dry`:

- **"Output ... is missing version info. Cache for it will not be collected."** The output is *not* counted as in use, so its objects are deleted if nothing else names them. Here it was raised for frozen stages' outputs whose working copy was missing. On 2026-10-20 it cost `data/seg_cache_ml5/pass1` and `pass2` (7.5 GB, never pushed), read as "kept". Push such an output, or `dvc checkout` it, before collecting.
- **A commit DVC cannot read** is skipped, and the objects only it uses are deleted.

Then take the inventory. Category O is what `gc --all-commits` removes, and its local-only part has no other copy: it stays unless the owner names it. An orphan cannot be pushed by target, so keeping it means not running `gc`. The outputs a warning names are in another category, so handle each one as the warning says.

## Objects lost with the VM

The VM (`powervpsssh`) was shut down for good on 2026-10-12 and took the objects only it held: `data/seg_cache` (ML-2's stage `seg_embed_cache`, removed on 2026-10-21, 5.8 GB) and the checkpoints, `history.json` and prediction CSVs of exp106-exp239 (their metrics stay in git). A `dvc pull` or `dvc checkout` that names them fails.

## Objects deleted on the owner's go

On 2026-10-21 the owner had the tray heuristic's `data/cropped` pools (retired in ML-3 P2b; nothing at HEAD reads them) deleted from the cache without a push, the exception ADR 0028 allows: the 790 objects (0.71 GB) that only `data/cropped` outputs name, in any commit. The objects they share with `dataset/` photos and `data/segcropped` stay. A `dvc checkout` of `data/cropped` at an older commit fails.

On 2026-12-09 the owner had OPS-37's nine categories deleted from the cache (P4) and then the remote (P5), by the exact lists of `coffeecv.dvc_inventory` taken right before each (OPS-37 D4 to D14). Kept were the objects the tips of `main`, `ml41-intake-2026-12-07`, `ml43-classifier-xl0v8` and `ops37-dvc-cleanup` and the working tree named; both stores now hold the same 42.66 GiB: every object `main` names is on the remote with an `md5sum` equal to its name (OPS-37 D17), and `dvc status` is clean. Local and remote sizes are each store's own, before the deletion; "local only" had no copy on the remote and is gone everywhere. A `dvc checkout` or `dvc pull` of a category's paths at an older commit that names a deleted version fails; the commits that name each category, and the newest of them, are:

| Category | Paths | Local GiB | Remote GiB | Local only | Commits naming it, newest |
|---|---|---|---|---|---|
| A | superseded `data/segcropped/*` crops, and the retired `cam_*` pools | 41.82 | 35.47 | 6.35 | 1,341, `a1f116e` 2026-12-07 |
| B | superseded `data/canonical/*` photos | 10.00 | 8.11 | 1.71 | 632, `a1f116e` 2026-12-07 |
| C | `outputs/`: the ResNet trainer's checkpoints, history, metrics and predictions (2026-07-30 to 2026-10-20), and `outputs/ml2_p2`; their metrics stay in `experiments/` | 6.06 | 0.08 | 5.97 | 834, `9de8590` 2026-10-21 |
| D1 | `dataset/` sessions' pre-strip originals, with GPS (before `c0bf070`, ADR 0013) | 2.86 | 0.00 | 2.86 | 1,752, `a1f116e` 2026-12-07 |
| D2 | removed `dataset/` folders: `2026-07-24__first_pictures`, `ood_positives`, `ood_positives_2026-09-11`, `2026-09__user_realworld`, old `*.crop.yaml` and `classes.txt` | 1.59 | 0.72 | 0.87 | 1,113, `5f82313` 2026-11-11 |
| E | superseded `analysis/ml7_gpu/artifacts` | 0.53 | 0.00 | 0.53 | 51, `6be79d6` 2026-10-15 |
| F | retired `models/` checkpoints: seven ResNet, five early DINO heads, `models/seg`'s L0 fine-tunes and XL0-v1, v2 | 0.16 | 0.08 | 0.08 | 840, `a2cc46b` 2026-12-03 |
| G | small retired outputs: `data/seg_masks`, `seg_masks_ml5`, `seg_labels`, `ml5_labels/pass1`, `pass2`, `data/cropped`'s leftovers, older code and labels files stages depended on | 0.06 | 0.06 | 0.00 | 1,782, `a1f116e` 2026-12-07 |
| O | orphans no commit names | 0.21 | 0.61 | 0.07 | none |
| All | 32,238 objects | 63.29 | 45.14 | 18.45 | |

B and O on the remote are as P5's inventory counted them: once P4 removed the old `.dir` listings that only the cache held, 0.18 GiB of B's remote objects were named by no listing either store still had and counted as O. The remote's list was the same, file for file, as before P4. The cache went from 107 to 43 GB, the remote's store from 88 to 43 GB. The per-path logs were written to `/tmp` and are not kept; with the old `.dir` listings gone, the exact lists cannot be rebuilt, only the categories and sizes above.

On 2026-12-30 the owner had `xl0_v7r_s123`'s crops deleted from the laptop's cache only (ML-50): 2,861 objects, 9.49 GB, of category A, whose newest naming commit is `b6a49b4`. Each was on the remote with an `md5sum` equal to its name, and the remote keeps them, so an older checkout of `data/segcropped` fetches them again. The cache shrank by all of it, the disk by 0.6 GB: `outputs/ml43/v7r_crops` hard-links most of the files. Check the link counts (`find .dvc/cache -links +1`) before promising space.
