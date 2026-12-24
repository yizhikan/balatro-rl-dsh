"""Print non-per-update log lines, with the update number of the preceding upd= line."""
import re
import sys

path = sys.argv[1]
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
pat = re.compile(r"upd=\s*(\d+)")
last = 0
for line in open(path, encoding="utf-8", errors="replace"):
    m = pat.search(line)
    if m:
        last = int(m.group(1))
        continue
    if not line.strip():
        continue
    if last < start:
        continue
    print("[after upd=%d] %s" % (last, line.rstrip()[:220]))
