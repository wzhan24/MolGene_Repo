"""Progress reporting that behaves in both interactive and log-file contexts.

tqdm always draws its bar with carriage returns (`\\r`), even when stdout is
redirected to a file (e.g. `nohup ... > run.out`) -- the file ends up as one
giant line of concatenated bar frames, unreadable in a normal editor/`cat`.
`progress()` uses a real tqdm bar when stdout is a terminal, and falls back
to plain, infrequent, newline-terminated status lines otherwise.
"""
import sys

from tqdm import tqdm as _tqdm

_IS_TTY = sys.stdout.isatty()


def progress(iterable, total=None, desc=""):
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None

    if _IS_TTY:
        yield from _tqdm(iterable, total=total, desc=desc, dynamic_ncols=True, leave=False)
        return

    step = max(1, total // 20) if total else 1000  # ~20 updates over the run
    print(f"{desc}: starting ({total if total is not None else '?'} items) ...", flush=True)
    count = 0
    for item in iterable:
        yield item
        count += 1
        if count % step == 0 or count == total:
            pct = f"{100 * count / total:.0f}%" if total else str(count)
            print(f"{desc}: {pct} ({count}/{total if total is not None else '?'})", flush=True)
