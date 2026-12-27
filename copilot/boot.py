"""一键把环境准备好：开 mod（注入器）→ 开游戏 → 等 BalatroBot 就绪。

目的：用户只做一件事——双击 `scripts\\run_copilot.bat`。剩下的都在这里做：
  1. 找 Balatro 装在哪：先读 Steam 的注册表 → `libraryfolders.vdf`（每个库都扫一遍），
     再退到几个常见路径；也可以用环境变量 `BALATRO_DIR` 直接指定。
  2. 检查那个目录里的 `winmm.dll`（Lovely 注入器）。关着就把 `winmm.dll.off` 改回来。
  3. 检查游戏进程；没开就用 Steam 协议（`steam://rungameid/2379780`，只看 AppID，
     **跟装在哪无关**）启动，退路是直接跑 `Balatro.exe`。
  4. 轮询 BalatroBot 的 `health` 直到就绪（新开游戏要十几秒）。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

#: Balatro 的 Steam AppID（用于 steam://rungameid/… 和 appmanifest）
STEAM_APPID = 2379780

#: 找不到 Steam 信息时的兜底（常见路径）
GAME_DIRS = (
    Path(r"D:\SteamLibrary\steamapps\common\Balatro"),
    Path(r"C:\Program Files (x86)\Steam\steamapps\common\Balatro"),
    Path(r"C:\Program Files\Steam\steamapps\common\Balatro"),
    Path(r"E:\SteamLibrary\steamapps\common\Balatro"),
    Path(r"F:\SteamLibrary\steamapps\common\Balatro"),
)

_CACHE: dict[str, Path | None] = {}


def _steam_root() -> Path | None:
    """Steam 装在哪（读注册表；读不到就看常见位置）。"""
    try:
        import winreg

        for hive, key in (
            (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam"),
        ):
            for name in ("SteamPath", "InstallPath"):
                try:
                    with winreg.OpenKey(hive, key) as k:
                        val, _ = winreg.QueryValueEx(k, name)
                except OSError:
                    continue
                if val:
                    p = Path(str(val))
                    if p.is_dir():
                        return p
    except Exception:  # noqa: BLE001  （非 Windows / 没权限）
        pass
    for p in (
        Path(r"C:\Program Files (x86)\Steam"),
        Path(r"C:\Program Files\Steam"),
        Path(r"D:\SteamLibrary"),
    ):
        if (p / "steamapps").is_dir():
            return p
    return None


def _steam_libraries() -> list[Path]:
    """Steam 的所有库目录（读 `libraryfolders.vdf`；读不到就只给根目录）。"""
    root = _steam_root()
    libs: list[Path] = []
    if root is None:
        return libs
    if (root / "steamapps").is_dir():
        libs.append(root)
    vdf = root / "steamapps" / "libraryfolders.vdf"
    try:
        text = vdf.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    for m in re.finditer(r'"path"\s+"([^"]+)"', text):
        p = Path(m.group(1).replace("\\\\", "\\"))
        if p.is_dir() and p not in libs:
            libs.append(p)
    return libs


def _game_dir_candidates() -> list[Path]:
    """按「最可能」排的 Balatro 目录候选：环境变量 → Steam 库 → 兜底列表。"""
    out: list[Path] = []
    env = os.environ.get("BALATRO_DIR")
    if env:
        out.append(Path(env))
    for lib in _steam_libraries():
        # 先看 appmanifest（里面写 installdir），再看默认目录
        manifest = lib / "steamapps" / f"appmanifest_{STEAM_APPID}.acf"
        try:
            text = manifest.read_text(encoding="utf-8", errors="replace")
            m = re.search(r'"installdir"\s+"([^"]+)"', text)
            if m:
                out.append(lib / "steamapps" / "common" / m.group(1).replace("\\\\", "\\"))
        except OSError:
            pass
        out.append(lib / "steamapps" / "common" / "Balatro")
    out.extend(GAME_DIRS)
    seen: list[Path] = []
    for p in out:
        if p not in seen:
            seen.append(p)
    return seen


def find_game_dir(*, fresh: bool = False) -> Path | None:
    """Balatro 装在哪 —— 自动找（Steam 注册表/库目录/清单/常见路径），找不到返回 None。"""
    if not fresh and "dir" in _CACHE:
        return _CACHE["dir"]
    found: Path | None = None
    for d in _game_dir_candidates():
        if (d / "Balatro.exe").is_file() or (d / "winmm.dll").is_file() or (d / "winmm.dll.off").is_file():
            found = d
            break
    _CACHE["dir"] = found
    return found


def bot_mod_dir() -> Path:
    """BalatroBot 这个 mod 该装在哪（`%APPDATA%\\Balatro\\Mods\\balatrobot`）。"""
    base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(base) / "Balatro" / "Mods" / "balatrobot"


def mod_installed() -> bool:
    """BalatroBot 的 Lua mod 装了没。"""
    d = bot_mod_dir()
    return (d / "src" / "lua" / "endpoints" / "gamestate.lua").is_file() or (d / "balatrobot.lua").is_file()


#: 随仓库/安装包带的三件套（一键包就靠它：缺什么装什么，不用用户手动拷）。
#: 源码跑时在 `<仓库>/tools/mods`；打包后（PyInstaller）在 `<exe 旁边>/tools/mods` 或 `_internal/tools/mods`。
def _mods_src() -> Path:
    import sys

    cands = [Path(__file__).resolve().parent.parent / "tools" / "mods"]
    try:
        cands.append(Path(sys.executable).resolve().parent / "tools" / "mods")
        cands.append(Path(sys.executable).resolve().parent / "_internal" / "tools" / "mods")
    except Exception:  # noqa: BLE001
        pass
    for c in cands:
        if c.is_dir():
            return c
    return cands[0]


MODS_SRC = _mods_src()
#: Steamodded 的 mod 目录名（Lovely 会加载 %APPDATA%\Balatro\Mods 下所有文件夹）
SMODS_DIRNAME = "smods"


def _extract_lovely_dll() -> Path | None:
    """从 tools\\mods\\lovely-windows.zip（或 tools\\mods\\lovely\\）里取 winmm.dll。"""
    direct = MODS_SRC / "lovely" / "winmm.dll"
    if direct.is_file():
        return direct
    zpath = MODS_SRC / "lovely-windows.zip"
    if zpath.is_file():
        import zipfile

        try:
            with zipfile.ZipFile(zpath) as z:
                name = next((n for n in z.namelist() if n.lower().endswith("winmm.dll")), None)
                if name:
                    out = MODS_SRC / "lovely"
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "winmm.dll").write_bytes(z.read(name))
                    return out / "winmm.dll"
        except Exception:  # noqa: BLE001
            return None
    return None


def install_mods() -> list[str]:
    """**一键把 mod 装好**：缺什么补什么（不用用户手拷文件夹）。返回做了哪些事。

    三件套（都在仓库的 `tools\\mods\\` 里）：
      1. Lovely 注入器  → 游戏目录 `winmm.dll`
      2. Steamodded     → `%APPDATA%\\Balatro\\Mods\\smods`
      3. BalatroBot     → `%APPDATA%\\Balatro\\Mods\\balatrobot`（只拷 `src/` + 两个 lua/json）
    """
    import shutil

    done: list[str] = []
    mods_root = bot_mod_dir().parent
    mods_root.mkdir(parents=True, exist_ok=True)

    # 1) 注入器（游戏目录里的 winmm.dll / winmm.dll.off）
    game = find_game_dir()
    if game is not None and not (game / "winmm.dll").is_file() and not (game / "winmm.dll.off").is_file():
        dll = _extract_lovely_dll()
        if dll is not None:
            try:
                shutil.copy2(dll, game / "winmm.dll")
                done.append(f"装了 Lovely 注入器 → {game / 'winmm.dll'}")
            except OSError as exc:
                done.append(f"注入器复制失败：{exc}")

    # 2) Steamodded
    if not (mods_root / SMODS_DIRNAME).is_dir():
        src = MODS_SRC / "smods-26.1002.0"
        if src.is_dir():
            try:
                shutil.copytree(src, mods_root / SMODS_DIRNAME)
                done.append(f"装了 Steamodded → {mods_root / SMODS_DIRNAME}")
            except OSError as exc:
                done.append(f"Steamodded 复制失败：{exc}")

    # 3) BalatroBot
    if not mod_installed():
        src = MODS_SRC / "balatrobot-1.5.2"
        if src.is_dir():
            dst = bot_mod_dir()
            try:
                dst.mkdir(parents=True, exist_ok=True)
                if (src / "src").is_dir():
                    shutil.copytree(src / "src", dst / "src", dirs_exist_ok=True)
                for f in ("balatrobot.lua", "balatrobot.json"):
                    if (src / f).is_file():
                        shutil.copy2(src / f, dst / f)
                done.append(f"装了 BalatroBot → {dst}")
            except OSError as exc:
                done.append(f"BalatroBot 复制失败：{exc}")

    # 4) 已经装好的 mod 也要刷一遍补丁端点（老机器升级助手时用得上）
    done.extend(patch_mod_endpoints())
    return done


#: 助手改过的 mod 端点（随仓库/安装包一起带，装的时候原文件留 `.bak-copilot`）：
#:   start.lua    —— 主菜单时 `G.GAME.viewed_back` 可能是 nil，原版直接索引会抛错 → 一键开新局失败
#:   cash_out.lua —— 结算画面还在播动画就兑现 → `G.round_eval` 被提前置 nil，事件队列里
#:                   还排着 `add_round_eval_row` 的动画事件 → 游戏 OOPS（现等 blind1 行 + 当前兑现按钮）
#:   play.lua     —— 同一处的另一半：等 `cash_out_button` 时只认挂在当前 `G.round_eval` 上的那个
PATCHED_ENDPOINTS = (
    "src/lua/endpoints/start.lua",
    "src/lua/endpoints/cash_out.lua",
    "src/lua/endpoints/play.lua",
)


def patch_mod_endpoints() -> list[str]:
    """把改过的端点补丁刷到**已装好**的 BalatroBot 上（不只是新装的时候）。"""
    import shutil

    src = MODS_SRC / "balatrobot-1.5.2"
    dst = bot_mod_dir()
    if not src.is_dir() or not dst.is_dir():
        return []
    done: list[str] = []
    for rel in PATCHED_ENDPOINTS:
        s = src / rel
        d = dst / rel
        if not s.is_file():
            continue
        try:
            if d.is_file() and d.read_bytes() == s.read_bytes():
                continue
            if d.is_file():
                bak = d.with_name(d.name + ".bak-copilot")
                if not bak.is_file():
                    shutil.copy2(d, bak)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
            done.append(f"更新了 mod 端点补丁 → {d}")
        except OSError as exc:
            done.append(f"mod 端点补丁复制失败：{exc}")
    return done


def mod_state() -> str:
    """'on' | 'off' | 'unknown'"""
    d = find_game_dir()
    if d is None:
        return "unknown"
    if (d / "winmm.dll").is_file():
        return "on"
    if (d / "winmm.dll.off").is_file():
        return "off"
    return "unknown"


def ensure_mod_enabled() -> str:
    """关着就打开（把 winmm.dll.off 改回 winmm.dll）。返回一句可显示的话。"""
    d = find_game_dir()
    if d is None:
        return (
            "找不到 Balatro 安装目录（Steam 注册表 / 库目录都扫过了）。"
            "如果游戏装在别的地方：设环境变量 BALATRO_DIR=<Balatro 目录> 再启动；"
            "不设也能玩——游戏还是能通过 Steam 协议打开，只是 mod 开关检查不了"
        )
    if not mod_installed():
        return (
            f"找到了游戏目录（{d}），但 BalatroBot 的 mod 没装："
            f"把 tools\\mods\\balatrobot-1.5.2 放到 {bot_mod_dir()}（或跑 scripts\\game_mods.ps1 -On）"
        )
    on, off = d / "winmm.dll", d / "winmm.dll.off"
    if on.is_file():
        return f"mod 注入器已开启（{on}）"
    if off.is_file():
        try:
            off.rename(on)
        except OSError as exc:
            return f"想把 winmm.dll.off 改回 winmm.dll 失败：{exc}（可能要管理员权限）"
        return f"已自动开启 mod 注入器（{on}）"
    return "Balatro 目录里既没有 winmm.dll 也没有 winmm.dll.off（mod 没装？）"


def game_running() -> bool:
    """Balatro 进程是否在跑（用 tasklist，最省事）。"""
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq Balatro.exe", "/NH"],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
    except Exception:  # noqa: BLE001
        return False
    return "Balatro.exe" in out


def launch_game() -> str:
    """启动 Balatro：先试 Steam 协议，再退到直接跑 exe。"""
    try:
        subprocess.run(
            ["cmd", "/c", "start", "", f"steam://rungameid/{STEAM_APPID}"],
            timeout=20,
        )
        return "已通过 Steam 启动 Balatro"
    except Exception:  # noqa: BLE001
        pass
    d = find_game_dir()
    if d is not None and (d / "Balatro.exe").is_file():
        try:
            subprocess.Popen([str(d / "Balatro.exe")], cwd=str(d))
            return f"已直接启动 {d / 'Balatro.exe'}"
        except Exception as exc:  # noqa: BLE001
            return f"启动 Balatro.exe 失败：{exc}"
    return "没找到 Balatro.exe，也没能通过 Steam 启动"


def bot_ready(host: str = "127.0.0.1", port: int = 12346, timeout: float = 3.0) -> bool:
    """BalatroBot 是否已就绪（打一次 JSON-RPC health）。"""
    body = json.dumps({"jsonrpc": "2.0", "method": "health", "id": 1}).encode()
    req = urllib.request.Request(
        f"http://{host}:{port}", data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
        return isinstance(data, dict) and ("result" in data or "id" in data) and "error" not in data
    except Exception:  # noqa: BLE001
        return False


def wait_ready(
    host: str = "127.0.0.1",
    port: int = 12346,
    timeout: float = 180.0,
    poll: float = 2.0,
    say=print,
) -> bool:
    """把「mod + 游戏 + BalatroBot」都弄好。返回 True 表示就绪。

    - mod 关着 → 打开；游戏没开 → 启动；然后等 `health` 通（最多 timeout 秒）。
    - 游戏开着但一直不就绪 → 说明它是用原版方式启动的：提示用户关掉即可（关掉后这里会
      自动重新启动一次）。
    """
    for line in install_mods():  # 缺 mod 就自己装（一键包：不用用户手拷）
        say(f"[boot] {line}")
    say(f"[boot] {ensure_mod_enabled()}")
    deadline = time.monotonic() + max(1.0, timeout)
    launched_by_us = False
    warned = False
    grace_until = 0.0  # 刚点过「启动游戏」后的一段时间里别重复启动（Steam 拉起要十几秒）
    while time.monotonic() < deadline:
        if bot_ready(host, port):
            say("[boot] BalatroBot 就绪 ✓")
            return True
        now = time.monotonic()
        running = game_running()
        if not running and now >= grace_until:
            if launched_by_us:
                say("[boot] Balatro 还没起来…再帮你启动一次")
            say(f"[boot] {launch_game()}")
            launched_by_us = True
            warned = False
            grace_until = now + 30.0
            time.sleep(3.0)
            continue
        if running and not warned and now > deadline - timeout + 30.0:
            say(
                "[boot] 游戏开着但 BalatroBot 还没响应 —— 可能是「开游戏时 mod 还关着」。\n"
                "       把游戏关掉即可（我会自动重新启动它）。"
            )
            warned = True
        time.sleep(poll)
    say("[boot] 等了很久还没就绪。可以手动检查：游戏是否启动在带 mod 的模式、主菜单是否已进。")
    return False
