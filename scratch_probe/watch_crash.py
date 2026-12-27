import glob, os, time
logdir = os.path.join(os.environ["APPDATA"], "Balatro", "Mods", "lovely", "log")
seen = set()
end = time.time() + 40 * 60
keys = ("Oops! The game crashed", "attempt to index", "cash_out() waiting", "Return cash_out()", "stack traceback", "Lua error")
print("watch start", time.strftime("%H:%M:%S"), flush=True)
while time.time() < end:
    files = sorted(glob.glob(os.path.join(logdir, "*.log")), key=os.path.getmtime)
    if not files:
        time.sleep(5); continue
    f = files[-1]
    try:
        raw = open(f, "rb").read().decode("utf-8", "replace").replace("\x00", "")
    except OSError:
        time.sleep(5); continue
    for line in raw.splitlines():
        s = line.strip()
        if any(k in s for k in keys) and s not in seen:
            seen.add(s)
            print(time.strftime("%H:%M:%S"), "|", s[:200], flush=True)
    time.sleep(4)
print("watch end", flush=True)
