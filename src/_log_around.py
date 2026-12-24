"""Show the training-log lines around the most recent startup banner."""
import sys

path = sys.argv[1]
n_after = int(sys.argv[2]) if len(sys.argv) > 2 else 60
lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
marks = [i for i, l in enumerate(lines) if ("resume" in l.lower() or "加载" in l or "restart" in l.lower())]
if not marks:
    print("no resume banner found; tail only")
    print("\n".join(lines[-n_after:]))
    sys.exit(0)
i = marks[-1]
start = max(0, i - 25)
end = min(len(lines), i + n_after)
print("banner at line", i, "of", len(lines))
print("\n".join(lines[start:end]))
