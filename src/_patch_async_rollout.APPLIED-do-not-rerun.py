"""One-off patcher: add [v3] async rollout (采集/更新重叠) to prnt/train.py."""

from __future__ import annotations

import re
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "external" / "PRNT" / "src" / "prnt" / "train.py"
text = P.read_text(encoding="utf-8")

# ---- 1) imports ----
if "\nimport copy\n" not in text:
    text = text.replace("\nimport argparse\n", "\nimport argparse\nimport copy\n", 1)
if "\nimport threading\n" not in text:
    text = text.replace("\nimport signal\n", "\nimport signal\nimport threading\n", 1)

# ---- 2) TrainConfig field ----
if "async_rollout: bool = False" not in text:
    text = text.replace(
        "    save_every: int = 20\n    resume: str | None = None\n    compile: bool = False\n",
        "    save_every: int = 20\n    resume: str | None = None\n    compile: bool = False\n"
        "    # [v3 · 吞吐] 采样与更新异步重叠：后台线程收下一批 rollout，主线程同时做 PPO 更新\n"
        "    async_rollout: bool = False\n",
        1,
    )

# ---- 3) CLI flag + wiring ----
if '--async-rollout' not in text:
    text = text.replace(
        '    p.add_argument("--compile", action="store_true")\n',
        '    p.add_argument("--compile", action="store_true")\n'
        '    p.add_argument("--async-rollout", action="store_true")\n',
        1,
    )
    text = text.replace(
        "        compile=args.compile,\n",
        "        compile=args.compile,\n        async_rollout=args.async_rollout,\n",
        1,
    )

# ---- 4) extract the rollout block into a nested function ----
lines = text.splitlines()


def find_line(pred, start=0):
    for i in range(start, len(lines)):
        if pred(lines[i]):
            return i
    raise AssertionError("marker not found")


i_start = find_line(lambda l: l == "            ep_wins: list[float] = []")
i_end = find_line(lambda l: l == "            t_roll = time.perf_counter() - t_roll_start")
block = lines[i_start:i_end]
ded = [l[4:] if l.startswith("    ") else l for l in block]
body = "\n".join(ded)
body = body.replace("buf.", "buf_in.").replace("model(", "model_in(").replace("model.eval()", "model_in.eval()")

func_lines = (
    "    def _collect(buf_in: Any, model_in: Any) -> dict:\n"
    "        \"\"\"[v3] 一次 rollout 采集（可放进后台线程跑，与 PPO 更新重叠）。\"\"\"\n"
    "        nonlocal batch, prev_phase\n"
    + body
    + "\n        return {\n"
    "            \"ep_wins\": ep_wins, \"ep_antes\": ep_antes, \"ep_rounds\": ep_rounds,\n"
    "            \"practice_wins\": practice_wins, \"retry_wins\": retry_wins,\n"
    "            \"fail_antes\": fail_antes, \"ladder_hits\": ladder_hits,\n"
    "            \"reroll_practice_hits\": reroll_practice_hits,\n"
    "            \"next_v_tac_cpu\": next_v_tac_cpu, \"next_v_mac_cpu\": next_v_mac_cpu,\n"
    "            \"next_is_macro_cpu\": next_is_macro_cpu,\n"
    "        }\n"
)

# async infrastructure: second buffer + frozen-ish rollout model + thread harness
infra_lines = [
    "    # [v3 · 吞吐] 采样 / 更新异步重叠：另一份 model 副本 + 第二块 RolloutBuffer，",
    "    # 后台线程收下一批 rollout 的同时主线程做本轮的 PPO 更新。",
    "    _roll_buf_next: RolloutBuffer | None = None",
    "    _roll_model: Any = None",
    "    _roll_thread: threading.Thread | None = None",
    "    _roll_box: dict[str, Any] = {}",
    "    _roll_err: list[BaseException] = []",
    "    if cfg.async_rollout:",
    "        _roll_buf_next = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, pin_memory=(device.type == \"cuda\"))",
    "        _roll_model = copy.deepcopy(raw_model)",
    "        if cfg.compile:",
    "            _roll_model = torch.compile(_roll_model)",
    "        _roll_model.eval()",
    "",
    "    def _roll_start_next() -> None:",
    "        def _bg() -> None:",
    "            try:",
    "                _roll_box[\"seg\"] = _collect(_roll_buf_next, _roll_model)",
    "            except BaseException as exc:  # noqa: BLE001",
    "                _roll_err.append(exc)",
    "        _roll_box.pop(\"seg\", None)",
    "        _roll_thread_local = threading.Thread(target=_bg, daemon=True)",
    "        _roll_thread_local.start()",
    "        _roll_box[\"thread\"] = _roll_thread_local",
    "",
]

dispatch = [
    "            if cfg.async_rollout and _roll_buf_next is not None:",
    "                # [v3] 上一轮在后台收好：取指标 + 把当前策略快照给下一批采集 + 交换两块 buffer",
    "                while \"seg\" not in _roll_box:",
    "                    time.sleep(0.05)",
    "                if _roll_err:",
    "                    raise _roll_err[0]",
    "                _th = _roll_box.pop(\"thread\", None)",
    "                if _th is not None:",
    "                    _th.join()",
    "                _seg = _roll_box.pop(\"seg\")",
    "                ep_wins = _seg[\"ep_wins\"]",
    "                ep_antes = _seg[\"ep_antes\"]",
    "                ep_rounds = _seg[\"ep_rounds\"]",
    "                practice_wins = _seg[\"practice_wins\"]",
    "                retry_wins = _seg[\"retry_wins\"]",
    "                fail_antes = _seg[\"fail_antes\"]",
    "                ladder_hits = _seg[\"ladder_hits\"]",
    "                reroll_practice_hits = _seg[\"reroll_practice_hits\"]",
    "                next_v_tac_cpu = _seg[\"next_v_tac_cpu\"]",
    "                next_v_mac_cpu = _seg[\"next_v_mac_cpu\"]",
    "                next_is_macro_cpu = _seg[\"next_is_macro_cpu\"]",
    "                t_roll = 0.0",

    "            else:",
    "                _seg = _collect(buf, model)",
    "                ep_wins = _seg[\"ep_wins\"]",
    "                ep_antes = _seg[\"ep_antes\"]",
    "                ep_rounds = _seg[\"ep_rounds\"]",
    "                practice_wins = _seg[\"practice_wins\"]",
    "                retry_wins = _seg[\"retry_wins\"]",
    "                fail_antes = _seg[\"fail_antes\"]",
    "                ladder_hits = _seg[\"ladder_hits\"]",
    "                reroll_practice_hits = _seg[\"reroll_practice_hits\"]",
    "                next_v_tac_cpu = _seg[\"next_v_tac_cpu\"]",
    "                next_v_mac_cpu = _seg[\"next_v_mac_cpu\"]",
    "                next_is_macro_cpu = _seg[\"next_is_macro_cpu\"]",
    "                t_roll = time.perf_counter() - t_roll_start",
]

new_lines = lines[:i_start] + dispatch + lines[i_end + 1:]

# find where env.reset() / buf creation is to insert infra + _collect definition:
i_buf = find_line(lambda l: l.startswith("    buf = RolloutBuffer("), 0)
# locate `    try:` after i_buf
i_try = find_line(lambda l: l == "    try:", i_buf)
new_lines = new_lines[:i_try] + infra_lines + new_lines[i_try:] if False else new_lines

# insert func + infra right before `    try:` (in new_lines coordinates) -> recompute
i_try2 = next(i for i, l in enumerate(new_lines) if l == "    try:" and i > i_buf)
# first-time async: prime the first rollout with the initial weights
prime = [
    "    if cfg.async_rollout:",
    "        try:",
    "            _roll_model.load_state_dict(raw_model.state_dict())",
    "        except Exception:  # noqa: BLE001",
    "            pass",
]
new_lines = (
    new_lines[:i_try2]
    + func_lines.splitlines()
    + [""]
    + infra_lines
    + new_lines[i_try2:]
)

# prime: right after `    try:` line, before the while: need the first rollout available when loop enters.
i_try3 = next(i for i, l in enumerate(new_lines) if l == "    try:" and i > i_buf)
# insert prime block just before `        while global_step < cfg.total_steps and not stop_requested:`
i_while = next(i for i, l in enumerate(new_lines) if l == "        while global_step < cfg.total_steps and not stop_requested:")
prime_block = [
    "        if cfg.async_rollout:",
    "            # 先同步收一份，之后每轮都是「后台收下一批 + 主线程更新本批」",
    "            _roll_box[\"seg\"] = _collect(buf, _roll_model)",
    "            _roll_model.load_state_dict(raw_model.state_dict())",
]
new_lines = new_lines[:i_while] + prime_block + new_lines[i_while:]

# after the async branch used the collected seg (exchange buffers + start next collection)
# we do it right after the dispatch assignments: i.e., inside the async branch after t_roll=0.0 we need
# swap buffers & start next thread. The dispatch block ends at "                t_roll = 0.0".
# Then `else:` follows. We'll append swap lines right after t_roll = 0.0.
i_dispatch_troll = None
for i, l in enumerate(new_lines):
    if l == "                t_roll = 0.0":
        i_dispatch_troll = i
        break
assert i_dispatch_troll is not None
swap = [
    "                # 交换两块 buffer + 用刚取到的权重启动下一次采集（后台）",
    "                buf, _roll_buf_next = _roll_buf_next, buf",
    "                _roll_model.load_state_dict(raw_model.state_dict())",
    "                _roll_start_next()",
]
new_lines = new_lines[: i_dispatch_troll + 1] + swap + new_lines[i_dispatch_troll + 1:]

P.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
print("patched, lines =", len(new_lines))
