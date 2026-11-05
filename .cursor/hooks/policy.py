#!/usr/bin/env python3
"""OFC Cursor agent policy dispatcher.

Modes: edit | shell-done | shell-fail | stop | user-prompt | guard-write | guard-shell

Fail open on unexpected errors so hooks never hard-break the agent.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Budgets / thresholds (keep in sync with verify-after-changes.mdc)
# ---------------------------------------------------------------------------
REPAIR_LIMIT = 3
BUDGET_SECONDS = 10 * 60
COMMAND_TIMEOUT_SECONDS = 170  # under 3 minutes
MODERATE_CHARS = 500
MODERATE_FILES = 2
FOLLOWUP_MARK = "[verify-hook]"

PACKAGE_PREFIX = "ofc/"
WATCHED_PREFIXES = ("ofc/", "scripts/")
IGNORE_PREFIXES = (
    ".cursor/",
    ".git/",
    "ofc.egg-info/",
    "results/",
    "resources/",
    "__pycache__/",
    ".pytest_cache/",
    "vendor/",
    "build/",
    "dist/",
)

EXISTING_MODULES = [
    "ofc/grid.py — OFC lattice simulation core (BaseGrid, friction grids, run loop, cache, plotting)",
    "ofc/grid_updaters.py — site/toppling update rules (Coulomb friction, neighbor redistribution)",
    "ofc/output_statistics.py — avalanche size and timing from failure-count series",
    "ofc/__init__.py — package surface / exports",
]

MODULE_TESTS: dict[str, list[str]] = {
    "ofc/grid.py": ["ofc/grid_test.py"],
    "ofc/grid_updaters.py": ["ofc/grid_test.py"],
    "ofc/output_statistics.py": ["ofc/grid_test.py"],
    "ofc/grid_test.py": ["ofc/grid_test.py"],
    "ofc/__init__.py": ["ofc/grid_test.py"],
}

CREATE_VERBS = re.compile(
    r"(?:^|[;&|]\s*|\n\s*)(?:touch|tee|mkdir|cp|mv|install|ln|open)\b"
    r"|(?:^|[;&|]\s*|\n\s*)(?:cat|echo|printf)\b[^\n]*?>"
    r"|>>?\s*[\"']?(?:ofc/|\.?/?ofc/)",
    re.IGNORECASE,
)

APPROVE_WORDS = re.compile(
    r"\b(?:yes|y|approve|approved|go\s*ahead|ok|okay|proceed|do\s*it|lgtm|ship\s*it)\b",
    re.IGNORECASE,
)
REJECT_WORDS = re.compile(
    r"\b(?:no|n|don'?t|do\s+not|wait|stop|cancel|reject|denied|nope)\b",
    re.IGNORECASE,
)
PROPOSE_CREATE = re.compile(
    r"(?:create|add|new\s+file|write|introduce|make).{0,80}?"
    r"|approval|approve\s+(?:creating|adding)|exact\s+path",
    re.IGNORECASE,
)

HOOKS_DIR = Path(__file__).resolve().parent
STATE_DIR = HOOKS_DIR / "state"
INTERPRETERS_CACHE = STATE_DIR / "interpreters.json"


def _repo_root() -> Path:
    env = os.environ.get("CURSOR_PROJECT_DIR")
    if env:
        return Path(env).resolve()
    return HOOKS_DIR.parents[1]


def _emit(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")


def _read_stdin() -> dict[str, Any]:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    return json.loads(raw)


def _rel_path(path: str | Path, root: Path | None = None) -> str:
    root = root or _repo_root()
    p = Path(path)
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except Exception:
        return Path(path).as_posix().lstrip("./")


def _is_ignored(rel: str) -> bool:
    if any(rel == p.rstrip("/") or rel.startswith(p) for p in IGNORE_PREFIXES):
        return True
    parts = rel.split("/")
    return any(part == "__pycache__" or part.endswith(".egg-info") for part in parts)


def _is_watched(rel: str) -> bool:
    if _is_ignored(rel):
        return False
    return any(rel == p.rstrip("/") or rel.startswith(p) for p in WATCHED_PREFIXES)


def _is_package_py(rel: str) -> bool:
    return rel.startswith(PACKAGE_PREFIX) and rel.endswith(".py") and not _is_ignored(rel)


def _state_path(conversation_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", conversation_id or "unknown")
    return STATE_DIR / f"{safe}.json"


def _default_state() -> dict[str, Any]:
    return {
        "files": {},
        "verified": False,
        "repairs": 0,
        "budget_started_at": None,
        "gave_up": False,
        "last_failure": None,
        "verify_command": None,
    }


def _load_state(conversation_id: str) -> dict[str, Any]:
    path = _state_path(conversation_id)
    if not path.is_file():
        return _default_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        base = _default_state()
        base.update(data)
        if not isinstance(base.get("files"), dict):
            base["files"] = {}
        return base
    except Exception:
        return _default_state()


def _save_state(conversation_id: str, state: dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = _state_path(conversation_id)
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _is_moderate(state: dict[str, Any]) -> bool:
    files = {k: v for k, v in state.get("files", {}).items() if _is_watched(k)}
    if len(files) >= MODERATE_FILES:
        return True
    return sum(int(v) for v in files.values()) >= MODERATE_CHARS


def _edit_size(edits: list[Any]) -> int:
    total = 0
    for edit in edits or []:
        if not isinstance(edit, dict):
            continue
        for key in ("new_string", "old_string", "new_line", "old_line"):
            val = edit.get(key)
            if isinstance(val, str):
                total += len(val)
    return total


def _candidate_pythons(root: Path) -> list[Path]:
    home = Path.home()
    names = [
        root / ".venv" / "bin" / "python",
        home / "anaconda3" / "envs" / "ofc" / "bin" / "python",
        Path("/a/home/cc/students/csguests/neriberman/anaconda3/envs/ofc/bin/python"),
        home / "anaconda3" / "bin" / "python",
        Path("/usr/bin/python3"),
        Path(sys.executable),
    ]
    out: list[Path] = []
    seen: set[str] = set()
    for p in names:
        try:
            key = str(p.resolve()) if p.exists() else str(p)
        except Exception:
            key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if p.exists():
            out.append(p)
    return out


def _can_import(python: Path, module: str) -> bool:
    try:
        r = subprocess.run(
            [str(python), "-c", f"import {module}"],
            capture_output=True,
            timeout=20,
            check=False,
        )
        return r.returncode == 0
    except Exception:
        return False


def _load_interpreter_cache() -> dict[str, str]:
    try:
        if INTERPRETERS_CACHE.is_file():
            data = json.loads(INTERPRETERS_CACHE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def _save_interpreter_cache(cache: dict[str, str]) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        INTERPRETERS_CACHE.write_text(
            json.dumps(cache, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except Exception:
        pass


def _python_for(module: str) -> str:
    cache = _load_interpreter_cache()
    cached = cache.get(module)
    if cached and Path(cached).exists() and _can_import(Path(cached), module):
        return cached
    for py in _candidate_pythons(_repo_root()):
        if _can_import(py, module):
            cache[module] = str(py)
            _save_interpreter_cache(cache)
            return str(py)
    for py in _candidate_pythons(_repo_root()):
        cache[module] = str(py)
        _save_interpreter_cache(cache)
        return str(py)
    return sys.executable


def _ofc_python() -> str:
    cache = _load_interpreter_cache()
    key = "ofc_pkg"
    cached = cache.get(key)
    if cached and Path(cached).exists():
        try:
            r = subprocess.run(
                [cached, "-c", "import ofc"],
                capture_output=True,
                timeout=20,
                cwd=str(_repo_root()),
                check=False,
            )
            if r.returncode == 0:
                return cached
        except Exception:
            pass
    for py in _candidate_pythons(_repo_root()):
        try:
            r = subprocess.run(
                [str(py), "-c", "import ofc"],
                capture_output=True,
                timeout=20,
                cwd=str(_repo_root()),
                check=False,
            )
            if r.returncode == 0:
                cache[key] = str(py)
                _save_interpreter_cache(cache)
                return str(py)
        except Exception:
            continue
    return _python_for("unittest")


def _looks_like_verify_command(command: str) -> bool:
    c = command or ""
    patterns = (
        r"\bpytest\b",
        r"\bunittest\b",
        r"\bnbconvert\b[^\n]*--execute",
        r"\bpapermill\b",
        r"run_grid_and_save\.py",
        r"jupyter\s+nbconvert",
        r"py_compile\s+scripts/",
    )
    return any(re.search(p, c) for p in patterns)


def _shell_exit_ok(payload: dict[str, Any]) -> bool | None:
    out = payload.get("tool_output")
    if isinstance(out, str):
        try:
            parsed = json.loads(out)
            if isinstance(parsed, dict):
                for key in ("exitCode", "exit_code", "code"):
                    if key in parsed:
                        return int(parsed[key]) == 0
        except Exception:
            pass
        if re.search(r"\bexit(?:\s*code)?\s*[:=]\s*0\b", out, re.I):
            return True
        if re.search(r"\bexit(?:\s*code)?\s*[:=]\s*[1-9]\d*\b", out, re.I):
            return False
    if "exit_code" in payload:
        try:
            return int(payload["exit_code"]) == 0
        except Exception:
            pass
    return None


def _map_checks(changed_files: list[str]) -> list[list[str]]:
    test_targets: list[str] = []
    notebook_cmds: list[list[str]] = []
    cli_cmds: list[list[str]] = []
    seen_tests: set[str] = set()

    py_ofc = _ofc_python()
    py_nb = _python_for("nbconvert")

    for rel in changed_files:
        if not _is_watched(rel):
            continue
        if rel in MODULE_TESTS:
            for t in MODULE_TESTS[rel]:
                if t not in seen_tests:
                    seen_tests.add(t)
                    test_targets.append(t)
        elif rel.endswith("_test.py") and rel.startswith(PACKAGE_PREFIX):
            if rel not in seen_tests:
                seen_tests.add(rel)
                test_targets.append(rel)
        elif rel.endswith(".ipynb") and rel.startswith("scripts/"):
            notebook_cmds.append(
                [
                    py_nb,
                    "-m",
                    "jupyter",
                    "nbconvert",
                    "--execute",
                    "--to",
                    "notebook",
                    "--stdout",
                    rel,
                ]
            )
        elif rel == "scripts/run_grid_and_save.py":
            cli_cmds.append(
                [
                    py_ofc,
                    "scripts/run_grid_and_save.py",
                    "--grid_height=3",
                    "--running_steps=2",
                    "--transient_steps=0",
                ]
            )
        elif rel == "scripts/pin_ofc_jupyter_kernel.py":
            cli_cmds.append([py_ofc, "-m", "py_compile", rel])
        elif rel.startswith(PACKAGE_PREFIX) and rel.endswith(".py"):
            t = "ofc/grid_test.py"
            if t not in seen_tests:
                seen_tests.add(t)
                test_targets.append(t)

    cmds: list[list[str]] = []
    if test_targets:
        module_names: list[str] = []
        for t in test_targets:
            if t.endswith(".py"):
                module_names.append(t[:-3].replace("/", "."))
            else:
                module_names.append(t)
        cmds.append([py_ofc, "-m", "unittest", *module_names])
    cmds.extend(notebook_cmds)
    cmds.extend(cli_cmds)

    if not cmds and changed_files:
        cmds.append([py_ofc, "-m", "unittest", "ofc.grid_test"])
    return cmds


def _run_check(argv: list[str]) -> tuple[bool, str, str]:
    root = _repo_root()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
            check=False,
            env={
                **os.environ,
                "PYTHONPATH": str(root)
                + os.pathsep
                + os.environ.get("PYTHONPATH", ""),
            },
        )
        ok = proc.returncode == 0
        out = (proc.stdout or "")[-4000:]
        err = (proc.stderr or "")[-4000:]
        return ok, " ".join(shlex.quote(a) for a in argv), (err or out)[-2000:]
    except subprocess.TimeoutExpired:
        cmd = " ".join(shlex.quote(a) for a in argv)
        return (
            False,
            cmd,
            f"Timed out after {COMMAND_TIMEOUT_SECONDS}s. Narrow the slice and rerun a smaller check.",
        )
    except Exception as exc:
        cmd = " ".join(shlex.quote(a) for a in argv)
        return False, cmd, f"Check runner error: {exc}"


def _read_transcript(path: str | None) -> str:
    if not path:
        return ""
    try:
        p = Path(path)
        if not p.is_file():
            return ""
        data = p.read_bytes()
        if len(data) > 2_000_000:
            data = data[-2_000_000:]
        return data.decode("utf-8", errors="replace")
    except Exception:
        return ""


def _path_mentioned(text: str, rel: str) -> bool:
    variants = {rel, rel.lstrip("./"), str(Path(rel)), "`" + rel + "`"}
    lower = text.lower()
    return any(v.lower() in lower for v in variants if v)


def _path_approved_in_transcript(transcript: str, rel: str) -> bool:
    if not transcript or not rel:
        return False
    assistant_proposed = False
    chunks: list[tuple[str, str]] = []
    for line in transcript.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            chunks.append(("unknown", line))
            continue
        role = (obj.get("role") or "").lower()
        msg = obj.get("message") or obj.get("content") or obj
        text = ""
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, list):
                parts = []
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "text":
                        parts.append(str(c.get("text", "")))
                    elif isinstance(c, str):
                        parts.append(c)
                text = "\n".join(parts)
            elif isinstance(content, str):
                text = content
            else:
                text = json.dumps(msg)
        elif isinstance(msg, str):
            text = msg
        else:
            text = json.dumps(obj)
        chunks.append((role or "unknown", text))

    for role, text in chunks:
        if role in ("assistant", "unknown"):
            if _path_mentioned(text, rel) and PROPOSE_CREATE.search(text):
                assistant_proposed = True
            elif _path_mentioned(text, rel) and re.search(
                r"(?:create|add|new).{0,40}" + re.escape(rel), text, re.I
            ):
                assistant_proposed = True
        if role == "user" and assistant_proposed:
            short = text.strip()
            if REJECT_WORDS.search(short) and not APPROVE_WORDS.search(short):
                assistant_proposed = False
                continue
            if APPROVE_WORDS.search(short) and (
                len(short) < 200 or _path_mentioned(short, rel)
            ):
                return True
            if _path_mentioned(short, rel) and APPROVE_WORDS.search(short):
                return True
    return False


def _extract_created_package_targets(command: str, cwd: str) -> list[str]:
    root = _repo_root()
    if not CREATE_VERBS.search(command or ""):
        if not re.search(r">\s*['\"]?ofc/", command or ""):
            return []

    try:
        tokens = shlex.split(command, posix=True)
    except Exception:
        tokens = (command or "").split()

    candidates: list[str] = []
    for i, tok in enumerate(tokens):
        t = tok.strip("'\"")
        if t.startswith("ofc/") or "/ofc/" in t:
            candidates.append(t)
        if i > 0 and tokens[i - 1] in ("mkdir", "touch", "install"):
            candidates.append(t)
        if re.match(r"^>?ofc/", t):
            candidates.append(t.lstrip(">"))

    for m in re.finditer(r">>?\s*([^\s;&|]+)", command or ""):
        candidates.append(m.group(1).strip("'\""))

    rels: list[str] = []
    for c in candidates:
        p = Path(c)
        if not p.is_absolute():
            base = Path(cwd) if cwd else root
            p = (base / c).resolve()
        try:
            rel = p.resolve().relative_to(root.resolve()).as_posix()
        except Exception:
            rel = c.lstrip("./")
            if not rel.startswith("ofc/"):
                continue
        if rel.startswith("ofc/") and (
            rel.endswith(".py") or not Path(root / rel).exists()
        ):
            if rel.endswith(".py") or rel.rstrip("/").count("/") >= 1:
                rels.append(rel.rstrip("/"))
    out: list[str] = []
    for r in rels:
        if r not in out:
            out.append(r)
    return out


def mode_edit(payload: dict[str, Any]) -> dict[str, Any]:
    cid = payload.get("conversation_id") or "unknown"
    state = _load_state(cid)
    file_path = payload.get("file_path") or ""
    rel = _rel_path(file_path)
    if _is_watched(rel):
        size = _edit_size(payload.get("edits") or [])
        files = state.setdefault("files", {})
        files[rel] = int(files.get(rel, 0)) + max(size, 1)
        if state.get("verified"):
            state["verified"] = False
            state["repairs"] = 0
            state["budget_started_at"] = None
            state["gave_up"] = False
            state["last_failure"] = None
        else:
            state["verified"] = False
    _save_state(cid, state)
    return {}


def mode_shell_done(payload: dict[str, Any]) -> dict[str, Any]:
    cid = payload.get("conversation_id") or "unknown"
    state = _load_state(cid)
    tool_input = payload.get("tool_input") or {}
    command = ""
    if isinstance(tool_input, dict):
        command = tool_input.get("command") or ""
    elif isinstance(tool_input, str):
        try:
            command = json.loads(tool_input).get("command") or ""
        except Exception:
            command = tool_input
    if not _looks_like_verify_command(command):
        return {}
    if not _is_moderate(state):
        return {}
    ok = _shell_exit_ok(payload)
    if ok is True:
        state["verified"] = True
        state["last_failure"] = None
        state["verify_command"] = command
    elif ok is False:
        state["verified"] = False
        state["last_failure"] = f"Verify command failed: {command}"
        state["verify_command"] = command
        if state.get("budget_started_at") is None:
            state["budget_started_at"] = time.time()
    else:
        state["verified"] = True
        state["verify_command"] = command
    _save_state(cid, state)
    return {}


def mode_shell_fail(payload: dict[str, Any]) -> dict[str, Any]:
    cid = payload.get("conversation_id") or "unknown"
    state = _load_state(cid)
    tool_input = payload.get("tool_input") or {}
    command = ""
    if isinstance(tool_input, dict):
        command = tool_input.get("command") or ""
    elif isinstance(tool_input, str):
        try:
            command = json.loads(tool_input).get("command") or ""
        except Exception:
            command = tool_input
    if not _looks_like_verify_command(command):
        return {}
    if not _is_moderate(state):
        return {}
    err = payload.get("error_message") or "shell failure"
    state["verified"] = False
    state["last_failure"] = f"{command}\n{err}"
    state["verify_command"] = command
    if state.get("budget_started_at") is None:
        state["budget_started_at"] = time.time()
    _save_state(cid, state)
    return {}


def mode_user_prompt(payload: dict[str, Any]) -> dict[str, Any]:
    cid = payload.get("conversation_id") or "unknown"
    state = _load_state(cid)
    prompt = payload.get("prompt") or ""
    if FOLLOWUP_MARK not in prompt:
        state["repairs"] = 0
        state["budget_started_at"] = None
        state["gave_up"] = False
        _save_state(cid, state)
    return {"continue": True}


def mode_stop(payload: dict[str, Any]) -> dict[str, Any]:
    cid = payload.get("conversation_id") or "unknown"
    state = _load_state(cid)
    status = (payload.get("status") or "").lower()

    if status == "aborted":
        return {}
    if not _is_moderate(state):
        return {}
    if state.get("verified"):
        return {}
    if state.get("gave_up"):
        return {}

    started = state.get("budget_started_at")
    if started is not None and (time.time() - float(started)) >= BUDGET_SECONDS:
        state["gave_up"] = True
        _save_state(cid, state)
        return {
            "followup_message": (
                f"{FOLLOWUP_MARK} Repair budget exhausted (10 minutes). "
                "Stop editing. Report the verify command, the error, and what you already tried."
            )
        }

    changed = sorted(state.get("files") or {})
    cmds = _map_checks(changed)
    if not cmds:
        state["verified"] = True
        _save_state(cid, state)
        return {}

    failures: list[str] = []
    last_cmd = ""
    for argv in cmds:
        ok, cmd, detail = _run_check(argv)
        last_cmd = cmd
        state["verify_command"] = cmd
        if ok:
            continue
        failures.append(f"$ {cmd}\n{detail}")
        break

    if not failures:
        state["verified"] = True
        state["last_failure"] = None
        _save_state(cid, state)
        return {}

    if state.get("budget_started_at") is None:
        state["budget_started_at"] = time.time()
    state["verified"] = False
    state["last_failure"] = failures[0]
    repairs = int(state.get("repairs") or 0)

    if repairs >= REPAIR_LIMIT:
        state["gave_up"] = True
        _save_state(cid, state)
        return {
            "followup_message": (
                f"{FOLLOWUP_MARK} Repair budget exhausted ({REPAIR_LIMIT} rounds). "
                "Stop editing. Report the verify command, the error, and what you already tried.\n\n"
                f"{failures[0]}"
            )
        }

    state["repairs"] = repairs + 1
    _save_state(cid, state)
    round_no = state["repairs"]
    return {
        "followup_message": (
            f"{FOLLOWUP_MARK} Verification failed (repair {round_no}/{REPAIR_LIMIT}). "
            "Fix the failure and rerun the same check without asking the user whether to continue. "
            f"Keep each automatic command under ~3 minutes.\n\n{failures[0]}"
            + (f"\n\nLast verify command: {last_cmd}" if last_cmd else "")
        )
    }


def mode_guard_write(payload: dict[str, Any]) -> dict[str, Any]:
    tool_input = payload.get("tool_input") or {}
    if isinstance(tool_input, str):
        try:
            tool_input = json.loads(tool_input)
        except Exception:
            tool_input = {}
    path = (
        (tool_input or {}).get("path")
        or (tool_input or {}).get("file_path")
        or (tool_input or {}).get("target")
        or ""
    )
    if not path:
        return {"permission": "allow"}
    rel = _rel_path(path)
    if not _is_package_py(rel):
        return {"permission": "allow"}
    root = _repo_root()
    abs_path = (root / rel).resolve()
    if abs_path.exists():
        return {"permission": "allow"}
    transcript = _read_transcript(payload.get("transcript_path"))
    if _path_approved_in_transcript(transcript, rel):
        return {"permission": "allow"}
    modules = "\n".join(f"- {m}" for m in EXISTING_MODULES)
    msg = (
        f"Refusing to create new package file `{rel}` without user approval. "
        "Prefer extending an existing module:\n"
        f"{modules}\n"
        f"If none fit, ask the user to approve the exact path `{rel}` before creating it."
    )
    return {
        "permission": "deny",
        "user_message": msg,
        "agent_message": msg,
    }


def mode_guard_shell(payload: dict[str, Any]) -> dict[str, Any]:
    command = payload.get("command") or ""
    cwd = payload.get("cwd") or str(_repo_root())
    targets = _extract_created_package_targets(command, cwd)
    if not targets:
        return {"permission": "allow"}
    transcript = _read_transcript(payload.get("transcript_path"))
    blocked: list[str] = []
    for rel in targets:
        abs_path = (_repo_root() / rel).resolve()
        if abs_path.exists():
            continue
        if not rel.startswith("ofc/"):
            continue
        if _path_approved_in_transcript(transcript, rel):
            continue
        blocked.append(rel)
    if not blocked:
        return {"permission": "allow"}
    paths = ", ".join(f"`{p}`" for p in blocked)
    modules = "; ".join(EXISTING_MODULES)
    user_msg = (
        f"This shell command would create new package path(s) {paths}. "
        "Approve only if you intentionally want a new ofc module/directory."
    )
    agent_msg = (
        f"Creating new package path(s) {paths} requires user approval. "
        f"Prefer existing modules: {modules}. "
        "Ask the user to approve the exact path if nothing fits."
    )
    return {
        "permission": "ask",
        "user_message": user_msg,
        "agent_message": agent_msg,
    }


MODES = {
    "edit": mode_edit,
    "shell-done": mode_shell_done,
    "shell-fail": mode_shell_fail,
    "stop": mode_stop,
    "user-prompt": mode_user_prompt,
    "guard-write": mode_guard_write,
    "guard-shell": mode_guard_shell,
}


def main(argv: list[str]) -> int:
    mode = argv[1] if len(argv) > 1 else ""
    try:
        payload = _read_stdin()
        handler = MODES.get(mode)
        if handler is None:
            if mode in ("guard-write", "guard-shell"):
                _emit({"permission": "allow"})
            elif mode == "user-prompt":
                _emit({"continue": True})
            else:
                _emit({})
            return 0
        result = handler(payload) or {}
        _emit(result)
        return 0
    except Exception as exc:
        sys.stderr.write(f"policy.py error ({mode}): {exc}\n")
        if mode in ("guard-write", "guard-shell"):
            _emit({"permission": "allow"})
        elif mode == "user-prompt":
            _emit({"continue": True})
        else:
            _emit({})
        return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
