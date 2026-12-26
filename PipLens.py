#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["PyQt6>=6.5,<7", "packaging>=23"]
# ///
"""PipLens 2.0 — Review and upgrade Python packages and uv tools.

Run with an isolated GUI environment managed by uv:
    uv run PipLens_2_0.py /path/to/a/venv-or-project
    uv run PipLens_2_0.py --tools

Alternatively, install the GUI once outside the environments you maintain:
    python -m pip install PyQt6 packaging
    python PipLens_2_0.py
    python PipLens_2_0.py /path/to/a/venv-or-project
    python PipLens_2_0.py --backend uv /path/to/.venv
    python PipLens_2_0.py --tools

Python 3.10+ is required for the GUI. The target does not need PyQt6,
packaging or pip-review. Install uv separately for uv features. Project
mode uses the JSON preview of "uv sync --dry-run" (tested on uv 0.13.x).
If that interface is unavailable the project stays untouched.

Auto chooses a locked uv project, uv pip for a uv-created or pip-less
environment, and python -m pip for a standard venv. Outside a venv only
the current interpreter's user site is considered. Open a trusted folder
to switch targets. Python startup files and project builds can run code.

Checks never request an installation or rewrite a lockfile. A uv project
uses its default dependency groups and the existing pyproject constraints.
An explicit sync can restore a missing or out-of-sync project environment.
Inexact sync retains unrelated packages unless they conflict. Unselected
dependencies can change during resolution. Review commands before applying.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path

try:
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import InvalidVersion, Version
    from PyQt6.QtCore import QLocale, QPointF, QRectF, Qt, QThread, QTimer, pyqtSignal
    from PyQt6.QtGui import (
        QColor,
        QFont,
        QIcon,
        QKeySequence,
        QPainter,
        QPen,
        QPixmap,
        QShortcut,
        QTextCharFormat,
        QTextCursor,
    )
    from PyQt6.QtWidgets import (
        QAbstractItemView,
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFrame,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QSizePolicy,
        QSplitter,
        QStyle,
        QStyledItemDelegate,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    raise SystemExit(f"{exc}\nInstall the GUI dependencies with:\n"
                     f"{sys.executable} -m pip install PyQt6 packaging") from None

# Keep presentation strings out of package names, interpreter paths and arguments.
NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
DASH = "—"
UNKNOWN = "Unknown"
CHANGES = ("Major", "Minor", "Patch", "Revision")
PIP, UV, PROJECT, TOOLS = "pip", "uv pip", "uv sync", "uv tool"
AUTO = "Auto"


def key(name: str) -> str:
    """Return the normalized distribution name used for comparisons and lookups."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError(f"Invalid package name: {str(name)[:100]}")
    return re.sub(r"[-_.]+", "-", name).lower()


def bump(old: str, new: str) -> str:
    """Classify a PEP 440 version change, including epochs and pre/post releases."""
    try:
        a, b = Version(old), Version(new)
    except InvalidVersion:
        return UNKNOWN
    if b == a:
        return "Unchanged"
    if b < a:
        return "Downgrade"
    if a.epoch != b.epoch or a.major != b.major:
        return "Major"
    if a.minor != b.minor:
        return "Minor"
    return "Patch" if a.micro != b.micro else "Revision"


@dataclass(frozen=True)
class Package:
    """One installed distribution or tool, with its reviewed update if available."""

    name: str
    current: str
    source: str
    target: str = DASH
    kind: str = "Installed"
    note: str = ""

    @property
    def eligible(self) -> bool:
        """Whether this row has a concrete newer target that can be requested."""
        return self.kind in CHANGES

    @property
    def requirement(self) -> str:
        """An exact, validated requirement safe to pass as one command argument."""
        if not self.eligible or bump(self.current, self.target) not in CHANGES:
            raise ValueError(f"Cannot upgrade {self.name}. Check for updates again.")
        return f"{key(self.name)}=={Version(self.target)}"


@dataclass(frozen=True)
class Target:
    """A fixed target independent of the interpreter that runs the GUI."""

    root: Path
    kind: str = "venv"
    interpreter: Path | None = None

    @property
    def env(self) -> Path:
        """The environment directory used for discovery and project synchronization."""
        return self.root / ".venv" if self.kind == "project" else self.root

    @property
    def python(self) -> Path:
        """The exact interpreter path, preserving a venv's symlink to its base Python."""
        return self.interpreter or self.env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    @property
    def title(self) -> str:
        """A human-readable description of the selected scope."""
        return {"venv": "Virtual environment", "project": "uv project",
                "user": "User packages", "tools": "Installed tools",
                "choose": "Select an environment"}[self.kind]

    def snapshot(self) -> tuple:
        """Capture target identity and project inputs to detect changes before an upgrade."""
        if self.kind == "tools":
            return (self.kind, os.environ.get("UV_TOOL_DIR"), os.environ.get("UV_TOOL_BIN_DIR"))
        paths = [self.python, self.env / "pyvenv.cfg"]
        if self.kind == "project":
            paths += [self.root / name for name in ("uv.lock", "pyproject.toml", "uv.toml", ".python-version")]
        result = []
        for path in paths:
            try:
                info = path.stat()
                result.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns))
            except FileNotFoundError:
                result.append(None)
        return tuple(result)


def locked(root: Path) -> bool:
    """Identify projects that must be handled through the uv resolver."""
    return (root / "pyproject.toml").is_file() and (root / "uv.lock").is_file()


def target_at(path: Path) -> Target:
    """Accept a venv, its interpreter, or a project folder and preserve lockfile ownership."""
    path = Path(path).expanduser().absolute()
    if path.is_file():
        if path.name in ("uv.lock", "pyproject.toml", "pyvenv.cfg"):
            path = path.parent
        elif path.parent.name.lower() in ("bin", "scripts") and path.name.lower().startswith("python"):
            path = path.parent.parent
        else:
            raise ValueError("Choose a virtual environment or a project folder.")
    if locked(path):
        return Target(path, "project")
    if path.name == ".venv" and locked(path.parent):
        return Target(path.parent, "project")
    if (path / "pyvenv.cfg").is_file():
        return Target(path)
    for name in (".venv", "venv"):
        if (path / name / "pyvenv.cfg").is_file():
            return Target(path / name)
    raise ValueError(f"No virtual environment or locked uv project found in {path}. "
                     "Choose a venv directory or a folder containing .venv or uv.lock.")


def isolated_launcher() -> bool:
    """Recognize uv's cached script interpreter so it never becomes an implicit update target."""
    prefix = Path(sys.prefix)
    if prefix.parent.name.startswith("environments-v"):
        return True
    if not os.environ.get("UV_RUN_RECURSION_DEPTH"):
        return False
    cfg = prefix / "pyvenv.cfg"
    if cfg.is_file():
        return any(line.partition("=")[2].strip() == Path(__file__).name
                   for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines()
                   if line.partition("=")[0].strip() == "prompt")
    return False


def initial_target() -> Target:
    """Prefer activated environments, skip uv's script cache and discover nearby projects."""
    isolated = isolated_launcher()
    active = os.environ.get("VIRTUAL_ENV")
    if not isolated and active and (Path(active) / "pyvenv.cfg").is_file():
        return target_at(Path(active))
    here = Path.cwd()
    for root in (here, *here.parents):
        if locked(root) or (root / ".venv/pyvenv.cfg").is_file():
            return target_at(root)
        if root == here and (root / "venv/pyvenv.cfg").is_file():
            return target_at(root / "venv")
    if isolated:
        return Target(here, "choose")
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        return target_at(Path(sys.prefix))
    return Target(Path(sys.prefix), "user", Path(sys.executable))


def child_env(target: Target) -> dict[str, str]:
    """Isolate child commands from GUI import paths and ambient installation targets."""
    env = os.environ.copy()
    for name in (
        "PYTHONHOME", "PYTHONPATH", "__PYVENV_LAUNCHER__", "VIRTUAL_ENV", "CONDA_PREFIX",
        "UV_PROJECT", "UV_PROJECT_ENVIRONMENT", "UV_PYTHON", "UV_SYSTEM_PYTHON",
        "UV_WORKING_DIR", "UV_TARGET", "UV_PREFIX", "UV_UPGRADE", "UV_UPGRADE_PACKAGE",
        "UV_ACTIVE", "UV_FROZEN", "UV_LOCKED", "UV_NO_INSTALL_PROJECT", "UV_NO_INSTALL_WORKSPACE",
        "PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER", "PIP_PYTHON", "PIP_REQUIRE_VIRTUALENV",
        "PIP_BREAK_SYSTEM_PACKAGES", "PIP_REQUIREMENT", "PIP_EDITABLE", "PIP_DRY_RUN",
    ):
        env.pop(name, None)
    env.update(LANGUAGE="en", LC_MESSAGES="C", NO_COLOR="1", UV_NO_PROGRESS="1",
               PIP_NO_INPUT="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_PROGRESS_BAR="off",
               PYTHONIOENCODING="utf-8", UV_PYTHON_DOWNLOADS="never", GIT_TERMINAL_PROMPT="0")
    bins = [env.get("PATH", os.defpath), str(Path.home() / ".local/bin"), str(Path.home() / ".cargo/bin")]
    if target.kind in ("venv", "project"):
        env["VIRTUAL_ENV"] = str(target.env)
        bins.insert(0, str(target.python.parent))
    if target.kind == "project":
        env["UV_PROJECT_ENVIRONMENT"] = str(target.env)
    env["PATH"] = os.pathsep.join(bins)
    return env


# Executed by the target Python. Keep this small and independent of GUI packages.
PROBE = r"""
import importlib.metadata as md
import importlib.util, json, os, site, sys, sysconfig
from pathlib import Path
is_venv = sys.prefix != getattr(sys, 'base_prefix', sys.prefix)
root = Path(sys.prefix if is_venv else site.getusersitepackages()).resolve()
items = []
for package in md.distributions():
    name = package.metadata.get('Name')
    if not name or not package.version:
        continue
    location = Path(package.locate_file('')).resolve()
    if root != location and root not in location.parents:
        continue
    origin = ''
    raw = package.read_text('direct_url.json')
    if raw:
        origin = 'Direct URL'
        try:
            url = json.loads(raw)
            if url.get('dir_info', {}).get('editable'):
                origin = 'Editable'
            elif 'vcs_info' in url:
                origin = 'VCS'
            elif url.get('url','').startswith('file:'):
                origin = 'Local'
        except (ValueError, AttributeError):
            pass
    items.append([name, package.version, origin])
print(json.dumps(dict(version=sys.version.split()[0], prefix=sys.prefix,
    venv=is_venv, site=str(root), packages=items,
    pip=importlib.util.find_spec('pip') is not None,
    external=not is_venv and (Path(sysconfig.get_path('stdlib'))/'EXTERNALLY-MANAGED').exists())))
"""


def clean_log(text: str) -> str:
    """Remove terminal escapes and mask credentials embedded in index URLs."""
    text = ANSI.sub("", text)
    return re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1***@", text).strip()


def command_text(argv: list[str]) -> str:
    """Render a command for review without invoking a shell."""
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def inventory(probe: dict, source: str) -> dict[str, Package]:
    """Map target metadata by name and keep direct or duplicate installations read-only."""
    items = {}
    for name, version, origin in probe["packages"]:
        normalized = key(name)
        if normalized in items:
            origin = "Duplicate"
        items[normalized] = Package(name, version, origin or source,
            kind="Excluded" if origin else "Installed",
            note="This installation is not a unique registry package." if origin else "")
    return items


def candidate(row: Package, new: str) -> Package:
    """Add a target only after comparing it with the original distribution version."""
    if row.kind == "Excluded":
        return row
    return replace(row, target=new, kind=bump(row.current, new))


def read_outdated(items: dict[str, Package], output: str) -> None:
    """Join pip or uv pip JSON to the local inventory, rejecting ambiguous or stale entries."""
    records = json.loads(output)
    if not isinstance(records, list):
        raise TypeError("Expected a JSON package list. Check the selected manager version.")
    seen = set()
    for entry in records:
        name = key(entry["name"])
        row = items.get(name)
        if row is None or row.kind == "Excluded" or entry.get("editable_project_location"):
            continue
        if name in seen or Version(entry["version"]) != Version(row.current):
            raise ValueError(f"The installation of {name} changed. Check for updates again.")
        seen.add(name)
        items[name] = candidate(row, str(entry["latest_version"]))


TOOL_LINE = re.compile(r"^(\S+) v(\S+)(.*)$")


def read_tools(output: str) -> dict[str, Package]:
    """Read uv tool headers, ignoring executable lines and respecting stored version limits."""
    tools = {}
    for raw in output.splitlines():
        line = raw.strip()
        if not line or line.startswith("- "):
            continue
        match = TOOL_LINE.fullmatch(line)
        if not match:
            raise ValueError(f"Unrecognized uv tool output: {line[:120]}")
        name, installed, tail = match.groups()
        required = re.search(r"\[required: ([^\]]+)\]", tail)
        latest = re.search(r"\[latest: ([^\]]+)\]", tail)
        row = Package(name, installed, TOOLS, note=("Requires " + required[1]) if required else "")
        if latest:
            row = candidate(row, latest[1])
        if required:
            try:
                constraint = SpecifierSet(required[1])
                if latest and not constraint.contains(latest[1], prereleases=True):
                    row = replace(row, kind="Constrained", note=f"Latest release is outside {required[1]}.")
            except (InvalidSpecifier, InvalidVersion):
                row = replace(row, kind="Excluded", note="Non-registry or unsupported tool requirement.")
        tools[key(name)] = row
    return tools


@dataclass(frozen=True)
class Plan:
    """A validated read-only uv sync result tied to the chosen project environment."""

    changes: tuple[tuple[str, str, str], ...]
    action: str
    version: str

    @classmethod
    def parse(cls, text: str, target: Target) -> Plan:
        """Check the dry-run contract and project paths before trusting uv's preview schema."""
        data = json.loads(text)
        sync = data["sync"]
        environment = sync["environment"]
        if (data.get("dry_run") is not True
                or Path(data["lock"]["path"]).resolve() != (target.root / "uv.lock").resolve()
                or Path(environment["path"]).resolve() != target.env.resolve()):
            raise ValueError("uv selected another lockfile or environment. Open the workspace root.")
        if sync["action"] not in ("check", "update", "create", "install"):
            raise ValueError("uv would replace the environment. Resolve the Python version with uv first.")
        changes = []
        for change in sync["changes"]:
            action = change["action"]
            if action not in ("installed", "uninstalled"):
                raise ValueError("Unsupported uv sync action. Check the installed uv version.")
            changes.append((action, key(change["name"]), str(change.get("version") or DASH)))
        return cls(tuple(sorted(changes)), sync["action"], environment["python"]["version"])

    def upgrades(self, rows: dict[str, Package]) -> None:
        """Pair removals and additions to identify compatible upgrades of installed packages."""
        removed = {n: v for action, n, v in self.changes if action == "uninstalled"}
        for action, name, new in self.changes:
            if action == "installed" and name in rows and name in removed:
                row = rows[name]
                if removed[name] != row.current:
                    raise ValueError(f"uv reported a different version of {name}. Refresh the project.")
                if bump(row.current, new) in CHANGES:
                    rows[name] = candidate(row, new)

    def describe(self) -> list[str]:
        """Show every planned install, removal or version change for confirmation."""
        before = {n: v for a, n, v in self.changes if a == "uninstalled"}
        after = {n: v for a, n, v in self.changes if a == "installed"}
        return [f"{name}   {before.get(name, DASH)} → {after.get(name, DASH)}"
                for name in sorted(before.keys() | after.keys())]


@dataclass(frozen=True)
class Scan:
    """The environment identity, selected manager and package list from one check."""

    target: Target
    manager: str
    executable: str
    version: str
    location: str
    rows: tuple[Package, ...]
    signature: tuple
    baseline: Plan | None = None
    warning: str = ""


class Cancelled(Exception):
    """An explicit stop request during a read-only command."""


def update_command(scan: Scan, selected: tuple[Package, ...]) -> list[str]:
    """Bind the reviewed requirements to the manager and interpreter that produced them."""
    target = scan.target
    args = [p.requirement for p in selected]
    if scan.baseline is not None and scan.manager == PROJECT and not args:
        return [scan.executable, "sync", "--inexact", "--locked"]
    if not args:
        raise ValueError("Select one or more updates.")
    if scan.manager == PROJECT:
        pins = [part for spec in args for part in ("--upgrade-package", spec)]
        return [scan.executable, "sync", "--inexact", *pins]
    if scan.manager == TOOLS:
        return [scan.executable, "tool", "upgrade", *args]
    if scan.manager == UV:
        return [scan.executable, "pip", "install", "--python", str(target.python), "--upgrade", *args]
    scope = ["--user"] if target.kind == "user" else []
    return [str(target.python), "-m", "pip", "install", "--upgrade", *scope, *args]


def terminate(proc: subprocess.Popen) -> None:
    """Stop a read-only command and wait for its subprocesses to release their pipes."""
    if os.name == "posix":
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(0.2)
            os.killpg(proc.pid, signal.SIGKILL)
    elif os.name == "nt":
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], check=False, timeout=5,
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    if proc.poll() is None:
        proc.kill()
    proc.wait()


class Job(QThread):
    """Run one scan, project preview or confirmed upgrade away from the GUI thread."""

    log = pyqtSignal(str, str)
    phase = pyqtSignal(str)
    progress = pyqtSignal(int, int)

    def __init__(self, target: Target, preference=AUTO, *, mode="scan", scan=None, selected=(), plan=None):
        """Snapshot all choices so later UI changes cannot redirect a running job."""
        super().__init__()
        self.target, self.preference, self.mode = target, preference, mode
        self.scan, self.selected, self.plan = scan, tuple(selected), plan
        self.env = child_env(target)
        self.cwd = target.root if target.kind == "project" else (
            target.root.parent if target.kind == "venv" else Path.home())
        launcher = os.environ.get("UV", "") if os.environ.get("UV_RUN_RECURSION_DEPTH") else ""
        self.uv = (launcher if launcher and Path(launcher).is_absolute() and Path(launcher).is_file()
                   else shutil.which("uv", path=self.env["PATH"]))
        self.error = ""
        self.cancelled = False
        self.updated = set()
        self.failed = set()
        self.writing = False

    def command(self, argv, *, live=False, quiet=False, timeout=240) -> str:
        """Execute without a shell, stream writes and poll read-only work for cancellation.

        Once a package manager starts writing, let it finish. The stop request
        is honored between operations to avoid damaging an environment.
        """
        if not self.writing and self.isInterruptionRequested():
            raise Cancelled
        if not quiet:
            self.log.emit("$ " + command_text(argv), "cmd")
        with subprocess.Popen(
            argv, cwd=self.cwd, env=self.env, shell=False, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT if live else subprocess.PIPE,
            encoding="utf-8", errors="replace", text=True, start_new_session=(os.name == "posix"),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        ) as proc:
            if live:
                for line in proc.stdout:
                    if text := clean_log(line):
                        self.log.emit(text, "raw")
                proc.wait()
                output, err = "", ""
            else:
                deadline = time.monotonic() + timeout
                while True:
                    try:
                        output, err = proc.communicate(timeout=0.15)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= deadline or (not self.writing and self.isInterruptionRequested()):
                            terminate(proc)
                            if self.isInterruptionRequested():
                                raise Cancelled
                            raise RuntimeError("The package manager timed out. Check the network and retry.") from None
            if proc.returncode:
                detail = clean_log(err or output)
                if detail:
                    self.log.emit(detail, "bad")
                raise RuntimeError(f"{Path(argv[0]).name} exited with code {proc.returncode}."
                                   + (" " + detail.splitlines()[-1][:230] if detail else " See the activity log."))
            if err.strip() and not quiet:
                self.log.emit(clean_log(err), "warn" if "warning" in err.lower() else "raw")
            if re.search(r"(?i)could not fetch url|failed to fetch|retrying \(retry|connection (?:error|broken)", err):
                raise RuntimeError("The package index was unreachable. Results may be incomplete.")
            return output

    def require_uv(self) -> str:
        """Return the located uv binary or give the user an actionable error."""
        if not self.uv:
            raise RuntimeError("uv was not found. Install uv or add it to PATH, then press F5.")
        return self.uv

    def probe(self) -> dict:
        """Inspect the exact interpreter and verify that it belongs to the requested environment."""
        t = self.target
        if not t.python.is_file():
            raise RuntimeError(f"Python was not found at {t.python}. Choose another environment.")
        args = [str(t.python), "-E" if t.kind == "user" else "-I", "-c", PROBE]
        data = json.loads(self.command(args, quiet=True, timeout=45).strip().splitlines()[-1])
        if bool(data["venv"]) != (t.kind != "user") or Path(data["prefix"]).resolve() != t.env.resolve():
            raise RuntimeError("The Python interpreter does not belong to this environment. Select its venv folder.")
        return data

    def environment_manager(self, data: dict) -> str:
        """Prefer the creator's manager in Auto mode and never bootstrap pip silently."""
        if self.target.kind == "user":
            if self.preference == UV:
                raise ValueError("uv pip needs a virtual environment here. Open a venv folder.")
            manager = PIP
        elif self.preference != AUTO:
            manager = self.preference
        else:
            cfg = (self.target.env / "pyvenv.cfg").read_text(encoding="utf-8", errors="replace")
            made_by_uv = re.search(r"^\s*uv\s*=", cfg, re.MULTILINE)
            manager = UV if not data["pip"] or (made_by_uv and self.uv) else PIP
        if manager == PIP and not data["pip"]:
            raise RuntimeError("This Python has no pip. Select Auto or uv pip with uv installed.")
        if manager == UV:
            self.require_uv()
        return manager

    def list_packages(self, data: dict, manager: str) -> dict[str, Package]:
        """Fetch registry updates only for packages inside the selected interpreter's scope."""
        items = inventory(data, manager)
        if not any(p.kind != "Excluded" for p in items.values()):
            return items
        args = ["list", "--outdated", "--format", "json", "--exclude-editable"]
        if manager == PIP:
            argv = [str(self.target.python), "-m", "pip", *args,
                    "--user" if self.target.kind == "user" else "--local"]
        else:
            argv = [self.require_uv(), "pip", *args, "--python", str(self.target.python)]
        for p in items.values():
            if p.kind == "Excluded":
                argv.extend(["--exclude", p.name])
        read_outdated(items, self.command(argv))
        return items

    def tool_inventory(self, check=False) -> dict[str, Package]:
        """Match outdated uv tools to installed tools and retain version restrictions."""
        args = [self.require_uv(), "tool", "list", "--show-version-specifiers"]
        items = read_tools(self.command(args, quiet=not check))
        if check and items:
            newer = read_tools(self.command([*args, "--outdated"]))
            for name, row in newer.items():
                if name not in items or items[name].current != row.current:
                    raise ValueError("The installed tools changed. Check again.")
                if row.target == DASH:
                    raise ValueError("Cannot read the latest tool version. Check your uv version.")
                items[name] = row
        return items

    def preview(self, argv: list[str]) -> Plan:
        """Use uv's dry run to resolve changes without syncing the venv or writing uv.lock."""
        args = [*argv, "--dry-run", "--output-format", "json", "--quiet"]
        try:
            return Plan.parse(self.command(args), self.target)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Unsupported uv sync JSON. Check the installed uv version.") from exc

    def project_scan(self) -> tuple[dict, str, Plan | None]:
        """Detect drift first, then ask uv for compatible upgrades to the default project set."""
        uv = self.require_uv()
        if self.target.env.exists() and not (self.target.env / "pyvenv.cfg").is_file():
            raise ValueError("The project's .venv is not a virtual environment. Check the folder.")
        base = [uv, "sync", "--inexact"]
        baseline = self.preview([*base, "--locked"])
        if baseline.action == "create" or baseline.changes:
            return {}, baseline.version, baseline
        data = self.probe()
        items = inventory(data, PROJECT)
        self.phase.emit("Resolving compatible versions…")
        self.preview([*base, "--upgrade"]).upgrades(items)
        return items, data["version"], None

    def fetch(self) -> Scan:
        """Collect results from a single backend and reject target changes during the scan."""
        t = self.target
        signature = t.snapshot()
        location, version, warning, baseline = str(t.env), "", "", None
        if t.kind == "tools":
            manager = TOOLS
            location = self.command([self.require_uv(), "tool", "dir"], quiet=True).strip()
            items = self.tool_inventory(check=True)
        elif t.kind == "project":
            manager = PROJECT
            items, version, baseline = self.project_scan()
        else:
            data = self.probe()
            manager = self.environment_manager(data)
            version = data["version"]
            if t.kind == "user":
                location = data["site"]
                if data["external"]:
                    warning = "This Python is externally managed. Open a virtual environment to upgrade packages."
            items = self.list_packages(data, manager)
        if manager != PIP:
            executable = self.require_uv()
            tool_version = self.command([executable, "--version"], quiet=True).strip().split()
            manager_version = " ".join(tool_version[:2])
            if self.env.get("UV_OFFLINE", "").lower() in ("1", "true", "yes"):
                self.log.emit("Offline mode is enabled. Results depend on cached metadata.", "warn")
        else:
            executable = str(t.python)
            manager_version = " ".join(self.command([executable, "-m", "pip", "--version"], quiet=True).split()[:2])
        if version:
            version = f"Python {version}   ·   {manager_version}"
        else:
            version = manager_version
        if t.snapshot() != signature:
            raise RuntimeError("Environment files changed during the check. Press F5 to retry.")
        rows = tuple(sorted(items.values(), key=lambda p: (not p.eligible, key(p.name))))
        return Scan(t, manager, executable, version, location, rows, signature, baseline, warning)

    def installed(self) -> dict[str, Package]:
        """Read actual versions without asking the package index for newer releases."""
        if self.scan.manager == TOOLS:
            return self.tool_inventory()
        return inventory(self.probe(), self.scan.manager)

    def validate(self) -> None:
        """Reject stale selections or changes of interpreter, executable or lockfile."""
        scan = self.scan
        if scan.warning or self.target != scan.target or scan.signature != self.target.snapshot():
            raise RuntimeError("This target has changed or is read-only. Refresh before continuing.")
        if scan.manager != PIP and self.require_uv() != scan.executable:
            raise RuntimeError("The uv executable changed. Refresh before continuing.")
        if self.target.kind == "venv" and self.target.root.name == ".venv" and locked(self.target.root.parent):
            raise RuntimeError("A uv lockfile was added. Reopen the project folder.")
        if scan.baseline is None:
            current = self.installed()
            for row in self.selected:
                actual = current.get(key(row.name))
                if row not in scan.rows or not actual or actual.current != row.current or actual.kind == "Excluded":
                    raise RuntimeError(f"{row.name} changed since the check. Refresh before continuing.")

    def project_plan(self) -> Plan:
        """Resolve the selected pins together and require the proposed versions to match."""
        plan = self.preview(update_command(self.scan, self.selected))
        if self.scan.baseline is not None:
            if plan != self.scan.baseline:
                raise RuntimeError("The proposed sync has changed. Refresh before continuing.")
        else:
            for row in self.selected:
                if ("installed", key(row.name), row.target) not in plan.changes:
                    raise RuntimeError(f"uv cannot apply the displayed version of {row.name}. Check again.")
        return plan

    def verify(self, selected: tuple[Package, ...]) -> None:
        """Check installed versions after a successful command and account for each selected row."""
        installed = self.installed()
        for p in selected:
            actual = installed.get(key(p.name))
            if actual and Version(actual.current) == Version(p.target):
                self.updated.add(p.name)
                self.log.emit(f"{p.name}   {p.current} → {actual.current}", "ok")
            else:
                self.failed.add(p.name)
                version = actual.current if actual else "missing"
                self.log.emit(f"{p.name}: expected {p.target}, found {version}.", "bad")

    def apply(self) -> None:
        """Commit the approved plan, then verify the resulting environment before reporting success.

        Resolve project dependencies together. For standalone packages and
        tools, allow stopping between commands and leave completed work intact.
        """
        project = self.scan.manager == PROJECT
        if project and self.project_plan() != self.plan:
            raise RuntimeError("The proposed project changes differ from the preview. Check again.")
        groups = [self.selected] if project else [(p,) for p in self.selected]
        for i, group in enumerate(groups):
            if self.isInterruptionRequested():
                raise Cancelled
            self.writing = True
            try:
                self.phase.emit("Syncing project…" if project else f"Upgrading {group[0].name}…")
                if not project and i:
                    actual = self.installed().get(key(group[0].name))
                    if not actual or actual.kind == "Excluded":
                        raise RuntimeError("The installation changed during this upgrade.")
                    if actual.current != group[0].current:
                        self.verify(group)
                        continue
                self.command(update_command(self.scan, group), live=True)
                if project:
                    self.command([self.scan.executable, "sync", "--locked", "--inexact", "--check"], timeout=120)
                self.verify(group)
            except (RuntimeError, OSError, ValueError) as exc:
                if project:
                    raise
                self.failed.add(group[0].name)
                self.log.emit(f"{group[0].name}: {exc}", "bad")
            finally:
                self.writing = False
                self.progress.emit(i+1, len(groups))
        if len(groups) > 1 and not project:
            self.verify_final()

    def verify_final(self) -> None:
        """Catch dependency changes made to an earlier package by a later installation."""
        installed = self.installed()
        for p in self.selected:
            if p.name in self.updated:
                row = installed.get(key(p.name))
                if not row or Version(row.current) != Version(p.target):
                    self.updated.discard(p.name)
                    self.failed.add(p.name)
                    self.log.emit(f"Another upgrade changed {p.name}. Review its dependencies.", "warn")

    def run(self) -> None:
        """Capture exceptions and cancellation at the thread boundary for the window."""
        try:
            if self.mode == "scan":
                self.scan = self.fetch()
            else:
                self.validate()
                if self.mode == "preview":
                    self.plan = self.project_plan()
                elif self.mode == "apply":
                    self.apply()
                else:
                    raise ValueError("Unknown job type.")
        except Cancelled:
            self.cancelled = True
        except Exception as exc:  # noqa: BLE001 -- Report all worker exceptions to the GUI thread.
            self.error = clean_log(str(exc)) or type(exc).__name__
            self.log.emit(self.error, "bad")


# ---- Visual components shared in style with CargoLens ----
INK, MUTED, BORDER, ACCENT = "#202c3b", "#5f6d7e", "#d9dfe6", "#2763c4"
COLORS = {  # Text and background colors for each change
    "Major": ("#b23440", "#fce8ea"), "Minor": ("#965500", "#fff0d6"),
    "Patch": ("#205eae", "#e5f0ff"), "Revision": ("#6f45ad", "#f1eaff"),
    "Updated": ("#23715e", "#dff5ee"), "Failed": ("#b23440", "#fce8ea"),
    "Running": ("#a84417", "#ffeadf"), UNKNOWN: ("#975300", "#fff0d6")
}
CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
STYLE = """
QMainWindow, QWidget#page { background:#f4f6f9; }
QWidget { color:#202c3b; }
QFrame#bar { background:white; border-bottom:1px solid #dce2e8; }
QFrame#targetPanel, QFrame#panel { background:white; border:1px solid #d8dfe6; border-radius:11px; }
QFrame#rule { background:#e2e7ed; border:0; }
QLabel#muted { color:#617084; }
QPushButton { color:#324153; background:white; border:1px solid #cdd5df;
    border-radius:7px; padding:0 14px; min-height:34px; font-weight:600; }
QPushButton:hover { background:#f3f6fa; border-color:#aab8c7; }
QPushButton:pressed { background:#e9edf3; }
QPushButton:disabled { color:#98a2af; background:#f7f8fa; border-color:#e2e6eb; }
QPushButton#main { background:#2563c6; color:white; border:1px solid #225abb;
    min-height:38px; padding:0 18px; }
QPushButton#main:hover { background:#1f53aa; }
QPushButton#main:pressed { background:#194683; }
QPushButton#main:disabled { background:#bec6d0; border-color:#bec6d0; }
QPushButton#stop:enabled { color:#b52835; border-color:#e8b0b4; }
QPushButton#stop:enabled:hover { background:#fff0f1; }
QPushButton#flat { border:0; padding:0 9px; min-height:30px; }
QPushButton#tab { border-radius:0; border:0; border-bottom:3px solid transparent;
    color:#697689; padding:0 8px; min-height:48px; }
QPushButton#tab:checked { color:#1f58b7; border-bottom:3px solid #255fc3; }
QPushButton:focus { border:1px solid #3874d3; }
QCheckBox { spacing:8px; }
QCheckBox:disabled { color:#94a0af; }
QTableWidget { border:0; background:white; outline:0; }
QHeaderView::section { background:#f1f4f8; border:0; color:#566578;
    border-bottom:1px solid #e1e7ee; padding:0; }
QSplitter::handle { background:transparent; }
QSplitter::handle:hover { background:#d9dfe8; border-radius:4px; }
QProgressBar { background:#e6ebf1; border:0; }
QProgressBar::chunk { background:#2f69cd; }
QFrame#terminal { background:#182330; border-radius:10px; }
QLabel#logTitle { color:#f0f5fa; }
QLabel#logInfo { color:#acbed1; }
QPushButton#logBtn { background:transparent; color:#c8d5e5; border:0;
    padding:0 9px; min-height:25px; font-weight:400; border-radius:4px; }
QPushButton#logBtn:hover { color:white; background:#354354; }
QPlainTextEdit { background:#182330; color:#dce6f0; border:0;
    selection-background-color:#406188; selection-color:white; }
QLineEdit, QComboBox { border:1px solid #d2dae5; border-radius:6px; background:#fff;
    padding:0 9px; min-height:30px; color:#2b3e54; }
QComboBox { min-height:34px; padding-right:16px; font-weight:600; }
QComboBox::drop-down { border:0; width:24px; background:transparent; }
QComboBox:disabled { background:#f5f7fa; color:#475b74; }
QComboBox QAbstractItemView { background:white; selection-color:#1f53aa; selection-background-color:#e5efff; }
QLineEdit:focus, QComboBox:focus { border-color:#6798e8; }
QLabel#badge { color:#2457a8; background:#e9f2ff; border-radius:6px; padding:6px 10px; }
QPushButton#scope { padding:0 14px; background:transparent; color:#54677f; border:0; }
QPushButton#scope:checked { color:#215ab4; background:#e9f2ff; }
QPushButton#scope:hover { background:#f1f5fc; }
QToolTip { background:white; color:#233145; border:1px solid #ccd4de; padding:5px; }
"""


def font(pixels, bold=False, mono=False):
    """Derive a font from application defaults with optional fixed-width families."""
    f = QFont(QApplication.font())
    if mono:
        f.setFamilies(["JetBrains Mono", "Cascadia Mono", "Menlo", "Noto Sans Mono",
                       "DejaVu Sans Mono", "Consolas"] + f.families())
    f.setPixelSize(pixels)
    f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return f


def stroke(p, color, width):
    """Set a solid pen with rounded ends and joins on the supplied painter."""
    p.setPen(QPen(QColor(color), width, Qt.PenStyle.SolidLine,
                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))


def glyph(name, color=INK):
    """Render a built-in toolbar icon on a transparent high-resolution pixmap."""
    pix = QPixmap(96, 96)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(4, 4)
    stroke(p, color, 2)
    if name == "box":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(ACCENT))
        p.drawRoundedRect(QRectF(0, 0, 24, 24), 5.5, 5.5)
        stroke(p, "#ffffff", 1.28)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolyline([QPointF(x, y) for x, y in
                        [(12, 3.5), (19.5, 7.5), (19.5, 16.4), (12, 20.5),
                         (4.5, 16.4), (4.5, 7.5), (12, 3.5)]])
        p.drawPolyline([QPointF(4.5, 7.5), QPointF(12, 11.5), QPointF(19.5, 7.5)])
        p.drawLine(QPointF(12, 11.5), QPointF(12, 20.5))
        p.drawLine(QPointF(8.25, 5.5), QPointF(15.75, 9.5))
    elif name == "refresh":
        p.drawArc(QRectF(4, 4, 16, 16), 32*16, 293*16)
        p.drawPolyline([QPointF(20, 3), QPointF(20, 9), QPointF(14, 9)])
    elif name == "up":
        p.drawLine(12, 4, 12, 16)
        p.drawPolyline([QPointF(6, 10), QPointF(12, 4), QPointF(18, 10)])
        p.drawLine(5, 20, 19, 20)
    elif name == "terminal":
        p.drawPolyline([QPointF(3, 5), QPointF(10, 12), QPointF(3, 19)])
        p.drawLine(12, 19, 21, 19)
    elif name == "stop":
        p.setBrush(QColor(color))
        p.drawRoundedRect(QRectF(6, 6, 12, 12), 1, 1)
    p.end()
    return QIcon(pix)


def checkmark(p, x, y, state, enabled=True):
    """Draw a three-state checkbox at the given origin and restore the painter state."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    checked = state != Qt.CheckState.Unchecked
    fill = ACCENT if enabled else "#b4bfcb"
    stroke(p, fill if checked else ("#97a5b6" if enabled else "#c0cad4"), 1.35)
    p.setBrush(QColor(fill if checked else "#ffffff"))
    p.drawRoundedRect(QRectF(x + .5, y + .5, 15, 15), 3.5, 3.5)
    stroke(p, "#ffffff", 1.8)
    if state == Qt.CheckState.Checked:
        p.drawPolyline([QPointF(x+3.8, y+8), QPointF(x+6.7, y+11), QPointF(x+12.1, y+5.3)])
    elif checked:
        p.drawLine(x+4, y+8, x+12, y+8)
    p.restore()


class Check(QCheckBox):
    """A checkbox with consistent drawing and select-all behavior across platforms."""

    def nextCheckState(self):
        """Treat a click on a partially selected group as a request to select all."""
        self.setChecked(self.checkState() != Qt.CheckState.Checked)

    def paintEvent(self, event):
        """Draw the checkbox, its label and the keyboard focus indicator."""
        p = QPainter(self)
        checkmark(p, 1, (self.height()-16)//2, self.checkState(), self.isEnabled())
        p.setPen(QColor(INK if self.isEnabled() else "#8693a4"))
        p.drawText(self.rect().adjusted(24, 0, 0, 0), LEFT, self.text())
        if self.hasFocus():
            stroke(p, "#6597ec", 1)
            p.drawLine(1, self.height()-1, self.width()-2, self.height()-1)

    def sizeHint(self):
        """Allow space for the custom checkmark and the full label in the current font."""
        sz = super().sizeHint()
        sz.setWidth(26+self.fontMetrics().horizontalAdvance(self.text()))
        sz.setHeight(max(24, sz.height()))
        return sz

    def hitButton(self, point):
        """Make the entire widget, including its label, respond to clicks."""
        return self.rect().contains(point)


class RowDelegate(QStyledItemDelegate):
    """Left-align package names and label each change with text as well as color."""

    def __init__(self, win):
        """Attach to the table and retain the window that owns the row and selection state."""
        super().__init__(win.table)
        self.win = win

    def paint(self, p, opt, index):
        """Draw one cell using the latest job status, selection, hover and keyboard focus."""
        w, col = self.win, index.column()
        entry = w.rows[index.row()]
        rect = opt.rect
        state = w.states.get(entry.name, entry.kind)
        checked = entry.name in w.selected
        dim = entry.eligible and not checked and state == entry.kind
        hover = opt.state & QStyle.StateFlag.State_MouseOver
        p.save()
        p.fillRect(rect, QColor("#eff6ff" if hover and entry.eligible else
                               "#f5f7f9" if dim else "#ffffff"))
        p.setPen(QColor("#e9edf1"))
        p.drawLine(rect.bottomLeft(), rect.bottomRight())
        fg, bg = COLORS.get(state, (MUTED, "#eef1f5"))
        if entry.kind == "Constrained":
            fg, bg = "#a04417", "#ffeadf"
        if dim:
            fg, bg = "#7a8899", "#e7ebf0"
        if col == 0:
            if entry.eligible and state not in ("Updated", "Failed", "Stopped"):
                s = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                checkmark(p, rect.center().x()-7, rect.center().y()-7, s,
                          bool(w.scan and not w.busy() and not w.scan.warning))
        elif col == 3:
            if entry.target != DASH and entry.current != entry.target:
                x, y = rect.center().x(), rect.center().y()
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                stroke(p, "#bbc3ce" if dim else "#8c9aab", 1.45)
                p.drawLine(x-7, y, x+7, y)
                p.drawLine(x+2, y-5, x+7, y)
                p.drawLine(x+2, y+5, x+7, y)
        elif col == 5:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setFont(font(12, True))
            width = max(66, p.fontMetrics().horizontalAdvance(state) + 20)
            pill = QRectF(rect.center().x()-width/2, rect.center().y()-11, width, 23)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(bg))
            p.drawRoundedRect(pill, 6, 6)
            p.setPen(QColor(fg))
            p.drawText(pill, CENTER, state)
        else:
            p.setFont(font(14 if col != 6 else 13, col == 1 or (col == 4 and checked),
                           col in (2, 4)))
            p.setPen(QColor("#8794a4" if dim else fg if col == 4 and entry.eligible else
                            INK if col == 1 else MUTED))
            text = p.fontMetrics().elidedText(index.data() or "", Qt.TextElideMode.ElideRight,
                                              max(0, rect.width()-8))
            p.drawText(rect, LEFT if col == 1 else CENTER, text)
        if col == 1 and w.table.hasFocus() and w.table.currentRow() == index.row():
            p.fillRect(rect.left(), rect.bottom()-2, 26, 2, QColor(ACCENT))
        p.restore()


def horizontal(parent=None, margins=(0, 0, 0, 0), gap=10):
    """Create a horizontal layout with explicit margins and inter-widget spacing."""
    line = QHBoxLayout(parent)
    line.setContentsMargins(*margins)
    line.setSpacing(gap)
    return line


def label(text, px=13, bold=False, name="", mono=False):
    """Create a styled plain-text label so paths and command output cannot be interpreted as HTML."""
    obj = QLabel(text)
    obj.setTextFormat(Qt.TextFormat.PlainText)
    obj.setFont(font(px, bold, mono))
    obj.setObjectName(name)
    return obj


def button(text, slot, name="", icon=None):
    """Create a pointer-enabled push button and connect its click signal to the supplied slot."""
    obj = QPushButton(text)
    obj.setObjectName(name)
    obj.setCursor(Qt.CursorShape.PointingHandCursor)
    if icon:
        obj.setIcon(icon)
    obj.clicked.connect(slot)
    return obj


class MainWindow(QMainWindow):
    """Keep the selected target, active worker and last valid scan in sync."""

    def __init__(self, target=None, preference=AUTO, auto_start=True):
        """Build a single-window updater and schedule an optional startup check."""
        super().__init__()
        self.setWindowTitle("PipLens 2.0")
        self.setWindowIcon(glyph("box"))
        self.resize(1080, 810)
        self.setMinimumSize(870, 545)
        screen = QApplication.primaryScreen()
        if screen:
            area = screen.availableGeometry()
            self.resize(min(self.width(), area.width() - 28), min(self.height(), area.height() - 50))
        self.target = target or initial_target()
        self.packages_target = self.target if self.target.kind != "tools" else initial_target()
        self.preference = preference
        self.job = self.scan = None
        self.rows = []
        self.states, self.selected = {}, set()
        self.closing = False
        self.summary = self.short_root = ""
        self.message = "Choose an environment or check for updates."
        page = QWidget()
        page.setObjectName("page")
        self.setCentralWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.build_header())
        body = QVBoxLayout()
        body.setContentsMargins(24, 14, 24, 18)
        body.setSpacing(12)
        body.addWidget(self.build_target())
        layout.addLayout(body, 1)
        self.split = QSplitter(Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(14)
        self.split.addWidget(self.build_table())
        self.split.addWidget(self.build_log())
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        self.split.setSizes([480, 149])
        body.addWidget(self.split)
        self.setStyleSheet(STYLE)
        self.updates_tab.setFocus()
        self.show_target()
        self.manager.currentIndexChanged.connect(self.change_manager)
        self.shortcut = QShortcut(QKeySequence("F5"), self)
        self.shortcut.activated.connect(self.refresh)
        self.space = QShortcut(QKeySequence("Space"), self.table)
        self.space.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.space.activated.connect(lambda: self.toggle(self.table.currentRow()))
        self.sync()
        if auto_start:
            QTimer.singleShot(0, self.refresh)

    def build_header(self):
        """Build the scope switch and the shared refresh action."""
        bar = QFrame()
        bar.setObjectName("bar")
        row = horizontal(bar, (25, 15, 25, 15), 10)
        logo = QLabel()
        logo.setPixmap(glyph("box").pixmap(36, 36))
        row.addWidget(logo)
        row.addWidget(label("PipLens", 23, True))
        row.addWidget(label("v2.0", 12, True, "muted"))
        row.addSpacing(16)
        divider = QFrame()
        divider.setObjectName("rule")
        divider.setFixedSize(1, 23)
        row.addWidget(divider)
        row.addSpacing(6)
        self.packages_tab = button("Packages", lambda: self.switch_scope(False), "scope")
        self.tools_tab = button("uv tools", lambda: self.switch_scope(True), "scope")
        self.tools_tab.setToolTip("Manage applications installed with uv tool install.")
        for tab in (self.packages_tab, self.tools_tab):
            tab.setCheckable(True)
            row.addWidget(tab)
        row.addStretch()
        self.refresh_btn = button(" Check for updates", self.refresh, icon=glyph("refresh", "#475568"))
        self.refresh_btn.setToolTip("Check for updates (F5)")
        row.addWidget(self.refresh_btn)
        return bar

    def build_target(self):
        """Display the target path, exact manager and controls for choosing another venv."""
        panel = QFrame()
        panel.setObjectName("targetPanel")
        row = horizontal(panel, (18, 13, 16, 13), 12)
        info = QVBoxLayout()
        info.setSpacing(4)
        self.title = label("", 14, True)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.path = label("", 12, name="muted", mono=True)
        self.path.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.path.installEventFilter(self)
        info.addWidget(self.title)
        info.addWidget(self.path)
        row.addLayout(info, 1)
        self.badge = label("", 12, True, "badge")
        row.addWidget(self.badge)
        self.manager = QComboBox()
        self.manager.setAccessibleName("Package manager")
        self.manager.addItems([AUTO, PIP, UV])
        self.manager.setToolTip("Auto selects pip for a regular venv and uv pip for a uv or pip-less venv.")
        self.manager.setMinimumWidth(104)
        arrow = label("▾", 14, False, "muted")
        arrow.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        horizontal(self.manager, (0, 0, 9, 0)).addWidget(arrow, 0, Qt.AlignmentFlag.AlignRight)
        row.addWidget(self.manager)
        self.open_btn = button("Open folder…", self.browse)
        self.open_btn.setToolTip("Select a trusted virtual environment or a uv project folder.")
        row.addWidget(self.open_btn)
        self.reset_btn = button("Reset", self.reset_target, "flat")
        self.reset_btn.setToolTip("Return to the startup environment and automatic manager selection.")
        row.addWidget(self.reset_btn)
        return panel

    def show_target(self):
        """Present the chosen scope and manager without triggering another scan."""
        t, scan = self.target, self.scan
        tools = t.kind == "tools"
        self.packages_tab.setChecked(not tools)
        self.tools_tab.setChecked(tools)
        self.manager.blockSignals(True)
        self.manager.setCurrentText(self.preference)
        self.manager.blockSignals(False)
        self.manager.setVisible(t.kind == "venv")
        self.auto.setVisible(t.kind != "project")
        self.project_info.setVisible(t.kind == "project")
        self.open_btn.setVisible(not tools)
        self.reset_btn.setVisible(not tools)
        self.title.setText(t.title + ("    ·    " + scan.version if scan else ""))
        self.title.setToolTip(self.title.text())
        location = scan.location if scan else ("uv tool dir" if tools else str(t.env))
        self.short_root = location
        try:
            self.short_root = "~/" + Path(location).relative_to(Path.home()).as_posix()
        except ValueError:
            pass
        self.path.setText(self.path.fontMetrics().elidedText(
            self.short_root, Qt.TextElideMode.ElideMiddle, max(0, self.path.width()-3)))
        self.path.setToolTip(location + ("" if tools or t.kind == "choose" else "\n" + str(t.python)))
        default = {"project": PROJECT, "tools": TOOLS, "user": PIP}.get(t.kind, self.preference)
        self.badge.setText(scan.manager if scan else default)
        self.badge.setToolTip(scan.executable if scan else "Selected package manager")

    def build_table(self):
        """Build the package filters, selectable table, empty state, progress bar and update controls."""
        panel = QFrame()
        panel.setObjectName("panel")
        box = QVBoxLayout(panel)
        box.setContentsMargins(1, 1, 1, 1)
        box.setSpacing(0)
        tools = horizontal(margins=(16, 3, 12, 0), gap=8)
        self.updates_tab = button("Updates", lambda: self.view(False), "tab")
        self.all_tab = button("All", lambda: self.view(True), "tab")
        for tab in [self.updates_tab, self.all_tab]:
            tab.setCheckable(True)
            tab.setFont(font(14, True))
            tools.addWidget(tab)
        self.updates_tab.setChecked(True)
        tools.addStretch()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter by name")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(110)
        self.search.setMaximumWidth(212)
        self.search.textChanged.connect(self.filter_rows)
        tools.addWidget(self.search, 1)
        tools.addSpacing(5)
        self.all_btn = button("Select all", lambda: self.choose("all"), "flat")
        self.all_btn.setToolTip("Select all visible updates.")
        self.none_btn = button("Clear selection", lambda: self.choose("none"), "flat")
        self.exclude = button("Skip major", lambda: self.choose("minor"), "flat")
        self.exclude.setToolTip("Deselect major updates. Minor updates to 0.x packages can also break compatibility.")
        tools.addWidget(self.all_btn)
        tools.addWidget(self.none_btn)
        rule = QFrame()
        rule.setObjectName("rule")
        rule.setFixedSize(1, 17)
        tools.addWidget(rule)
        tools.addWidget(self.exclude)
        box.addLayout(tools)

        t = self.table = QTableWidget(0, 7)
        t.setFrameShape(QFrame.Shape.NoFrame)
        t.setHorizontalHeaderLabels(["", "Package", "Installed", "", "Target", "Change", "Source"])
        t.horizontalHeaderItem(1).setTextAlignment(LEFT)
        t.setShowGrid(False)
        t.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        t.setMouseTracking(True)
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(46)
        h = t.horizontalHeader()
        h.setFont(font(12, True))
        h.setFixedHeight(39)
        h.setHighlightSections(False)
        h.setSectionsClickable(False)
        h.setMinimumSectionSize(22)
        for col, width in enumerate([56, 0, 158, 28, 158, 132, 126]):
            h.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed if width else QHeaderView.ResizeMode.Stretch)
            if width:
                t.setColumnWidth(col, width)
        self.master = Check("", h.viewport())
        self.master.setAccessibleName("Select all updates")
        self.master.setToolTip("Select or clear the visible updates")
        self.master.setFixedSize(24, 26)
        self.master.move(19, 6)
        self.master.clicked.connect(lambda val: self.choose("all" if val else "visible_none"))
        t.horizontalScrollBar().valueChanged.connect(lambda x: self.master.move(19-x, 6))
        t.setItemDelegate(RowDelegate(self))
        t.cellClicked.connect(lambda row, col: self.toggle(row))
        box.addWidget(t, 1)
        self.placeholder = label("", 14, name="muted")
        self.placeholder.setParent(t.viewport())
        self.placeholder.setWordWrap(True)
        self.placeholder.setAlignment(CENTER)
        self.placeholder.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        t.viewport().installEventFilter(self)

        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        self.progress.hide()
        box.addWidget(self.progress)
        line = QFrame()
        line.setObjectName("rule")
        line.setFixedHeight(1)
        box.addWidget(line)
        actions = horizontal(margins=(19, 12, 16, 12), gap=12)
        self.auto = Check("Refresh after upgrade")
        self.auto.setChecked(True)
        actions.addWidget(self.auto)
        self.project_info = label("Project changes are previewed before sync.", 12, name="muted")
        actions.addWidget(self.project_info)
        self.counter = label("", 12, False, "muted")
        actions.addSpacing(5)
        actions.addWidget(self.counter)
        actions.addStretch()
        self.stop_btn = button(" Stop", self.stop, "stop", glyph("stop", "#b73640"))
        self.stop_btn.setMinimumHeight(38)
        self.update_btn = button("Upgrade selected", self.upgrade, "main", glyph("up", "white"))
        actions.addWidget(self.stop_btn)
        actions.addWidget(self.update_btn)
        box.addLayout(actions)
        return panel

    def build_log(self):
        """Create a bounded, read-only activity log with status, copy and clear controls."""
        terminal = QFrame()
        terminal.setObjectName("terminal")
        terminal.setMinimumHeight(92)
        box = QVBoxLayout(terminal)
        box.setSpacing(5)
        box.setContentsMargins(15, 8, 12, 9)
        top = horizontal(gap=8)
        icon = QLabel()
        icon.setPixmap(glyph("terminal", "#89b9fc").pixmap(19, 19))
        top.addWidget(icon)
        top.addWidget(label("Activity log", 13, True, "logTitle"))
        self.status = label("", 12, name="logInfo")
        top.addSpacing(10)
        top.addWidget(self.status, 1)
        top.addWidget(button("Copy", self.copy_log, "logBtn"))
        self.log = QPlainTextEdit()
        self.log.setFont(font(13, mono=True))
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(6000)
        self.log.setCenterOnScroll(False)
        top.addWidget(button("Clear", self.log.clear, "logBtn"))
        box.addLayout(top)
        box.addWidget(self.log, 1)
        return terminal

    def eventFilter(self, obj, event):
        """Shorten the displayed install path and resize the empty-state label as their containers change."""
        if obj is self.path and event.type() == event.Type.Resize:
            self.path.setText(self.path.fontMetrics().elidedText(
                self.short_root, Qt.TextElideMode.ElideMiddle, max(0, event.size().width()-3)))
        if (hasattr(self, "placeholder") and event.type() == event.Type.Resize
                and obj == self.table.viewport()):
            self.placeholder.setGeometry(obj.rect().adjusted(18, 0, -18, 0))
        return super().eventFilter(obj, event)

    def copy_log(self):
        """Copy the current log text, including timestamps, to the system clipboard."""
        QApplication.clipboard().setText(self.log.toPlainText())

    def write(self, text, level="raw"):
        """Append a timestamped log entry and follow it only if the reader was already at the bottom."""
        colors = {"cmd": "#91c4ff", "ok": "#80d9bd", "warn": "#ffcb7c",
                  "bad": "#ff9d9d", "raw": "#d3deea"}
        scroll = self.log.verticalScrollBar()
        follow = scroll.value() >= scroll.maximum() - 2
        cursor = QTextCursor(self.log.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.log.document().isEmpty():
            cursor.insertBlock()
        fmt = QTextCharFormat()
        fmt.setForeground(QColor("#91a5bd"))
        cursor.insertText(time.strftime("%H:%M:%S") + "   ", fmt)
        fmt.setForeground(QColor(colors.get(level, "#d3deea")))
        cursor.insertText(text.rstrip(), fmt)
        if follow:
            scroll.setValue(scroll.maximum())

    def busy(self):
        """Return whether a worker currently owns the target and its controls."""
        return self.job is not None

    def switch_scope(self, tools):
        """Switch to uv tools or restore the previous packages target and manager."""
        if not self.busy() and tools != (self.target.kind == "tools"):
            self.target = Target(Path.home(), "tools") if tools else self.packages_target
            self.clear_target()
        else:
            self.show_target()

    def browse(self):
        """Choose a trusted project or virtual environment without changing the process directory."""
        if self.busy():
            return
        start = self.target.root if self.target.kind == "choose" else (
            self.target.root.parent if self.target.kind != "user" else Path.home())
        path = QFileDialog.getExistingDirectory(
            self, "Open a virtual environment or uv project", str(start),
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontUseNativeDialog)
        if not path:
            return
        try:
            chosen = target_at(Path(path))
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot open folder", str(exc))
            return
        self.set_target(chosen)

    def reset_target(self):
        """Return to automatic detection and discard the previous target's selection."""
        self.set_target(initial_target())

    def set_target(self, target):
        """Bind both package controls to a new target before checking its available versions."""
        if self.busy():
            return
        self.target = self.packages_target = target
        self.preference = AUTO
        self.clear_target()

    def change_manager(self, index):
        """Invalidate all previous candidates before asking another manager for updates."""
        if not self.busy() and index >= 0:
            self.preference = self.manager.itemText(index)
            self.clear_target()

    def clear_target(self):
        """Clear stale results, searches and selections when the target or manager changes."""
        self.scan = None
        self.rows, self.states, self.selected = [], {}, set()
        self.table.setRowCount(0)
        self.search.clear()
        self.view(False)
        self.show_target()
        self.refresh()

    def populate(self, scan):
        """Show candidates and preserve unchecked choices for the same environment and versions."""
        omitted = {(p.name, p.current, p.target) for p in self.rows
                   if p.eligible and p.name not in self.selected and p.name not in self.states}
        self.scan = scan
        self.show_target()
        self.states = {}
        self.rows = list(scan.rows)
        self.selected = {p.name for p in self.rows if p.eligible and not scan.warning
                         and (p.name, p.current, p.target) not in omitted}
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.rows))
        for i, p in enumerate(self.rows):
            tip = f"{p.name}   {p.current}"
            if p.target != DASH:
                tip += " → " + p.target
            if p.note:
                tip += "\n" + p.note
            for j, value in enumerate(["", p.name, p.current, "", p.target, p.kind, p.source]):
                item = QTableWidgetItem(value)
                item.setToolTip(tip)
                self.table.setItem(i, j, item)
        self.table.setUpdatesEnabled(True)
        self.filter_rows()

    def view(self, show_all):
        """Switch between the update queue and the complete scoped inventory."""
        self.updates_tab.setChecked(not show_all)
        self.all_tab.setChecked(show_all)
        self.filter_rows()

    def filter_rows(self, *_):
        """Filter by name without silently deselecting hidden rows."""
        term = self.search.text().strip().casefold()
        for i, p in enumerate(self.rows):
            visible = self.all_tab.isChecked() or p.eligible or p.kind == "Constrained" or p.name in self.states
            self.table.setRowHidden(i, not visible or term not in p.name.casefold())
        self.sync()

    def available(self, visible=False):
        """Return unprocessed candidates, optionally limited to rows visible through the filter."""
        if self.scan is None or self.scan.warning:
            return []
        return [p for i, p in enumerate(self.rows)
                if p.eligible and p.name not in self.states and (not visible or not self.table.isRowHidden(i))]

    def toggle(self, index):
        """Toggle one selectable, visible row when the table is idle."""
        if self.busy() or not 0 <= index < len(self.rows):
            return
        row = self.rows[index]
        if row in self.available(visible=True):
            self.selected.symmetric_difference_update([row.name])
            self.sync()

    def choose(self, mode):
        """Select visible rows, clear all selections, or skip all major upgrades."""
        if self.busy():
            return
        if mode == "all":
            self.selected.update(p.name for p in self.available(visible=True))
        elif mode == "visible_none":
            self.selected.difference_update(p.name for p in self.available(visible=True))
        elif mode == "none":
            self.selected.clear()
        else:
            self.selected.difference_update(p.name for p in self.rows if p.kind == "Major")
        self.sync()

    def sync(self):
        """Derive check states, action availability and visible counts from the current scan."""
        busy = self.busy()
        visible = {p.name for p in self.available(visible=True)}
        checked = len(visible & self.selected)
        count, hidden = len(self.selected), len(self.selected - visible)
        candidates = sum(p.eligible for p in self.rows)
        self.updates_tab.setText(f"Updates   {candidates}")
        self.all_tab.setText(f"All   {len(self.rows)}")
        state = (Qt.CheckState.Unchecked if not checked else
                 Qt.CheckState.Checked if checked == len(visible) else Qt.CheckState.PartiallyChecked)
        self.master.setCheckState(state)
        self.master.setEnabled(not busy and bool(visible))
        self.all_btn.setEnabled(not busy and len(visible) > checked)
        self.none_btn.setEnabled(not busy and count > 0)
        self.exclude.setEnabled(not busy and any(p.kind == "Major" and p.name in self.selected for p in self.rows))
        for obj in (self.open_btn, self.reset_btn, self.refresh_btn, self.manager, self.auto,
                    self.packages_tab, self.tools_tab):
            obj.setEnabled(not busy)
        applying = busy and self.job.mode == "apply"
        self.stop_btn.setEnabled(busy and not self.job.isInterruptionRequested()
                                 and not (applying and self.job.scan.manager == PROJECT))
        self.stop_btn.setToolTip("Stop after the current installation." if applying else "Cancel this check.")
        needs_sync = bool(self.scan and self.scan.baseline is not None)
        text = "Sync project…" if needs_sync else "Upgrade selected" + (f" ({count})" if count else "")
        self.update_btn.setText(" " + text)
        self.update_btn.setEnabled(not busy and bool(self.scan) and bool(needs_sync or count))
        self.counter.setText(f"{hidden} selected outside filter" if hidden and not busy else
                             "Read only" if self.scan and self.scan.warning else "")
        empty = not any(not self.table.isRowHidden(i) for i in range(len(self.rows)))
        self.placeholder.setText("No matching packages." if self.rows and self.search.text().strip() else self.message)
        self.placeholder.setVisible(empty)
        self.table.viewport().update()

    def launch(self, job, status):
        """Connect the worker, lock target controls and display indeterminate progress."""
        self.job = job
        self.status.setText(status)
        job.log.connect(self.write)
        job.phase.connect(self.status.setText)
        job.progress.connect(self.on_progress)
        job.finished.connect(self.on_finished)
        total = len(job.selected) if job.mode == "apply" and job.scan.manager != PROJECT else 0
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        self.progress.show()
        self.sync()
        job.start()

    def on_progress(self, done, total):
        """Switch to determinate progress after a whole command has finished."""
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    def refresh(self):
        """Start a read-only check on startup, manual refresh or after a confirmed upgrade."""
        if self.busy() or self.closing:
            return
        if self.target.kind == "choose":
            detected = initial_target()
            if detected.kind != "choose":
                self.set_target(detected)
                return
            self.message = "Open a virtual environment or uv project folder, or select uv tools."
            self.status.setText("Waiting for a folder")
            self.sync()
            return
        if self.target.kind == "venv" and self.target.root.name == ".venv" and locked(self.target.root.parent):
            self.set_target(target_at(self.target.root))
            return
        self.message = "Checking for updates…"
        self.write("Checking " + ("installed uv tools" if self.target.kind == "tools" else str(self.target.root)), "raw")
        self.launch(Job(self.target, self.preference), self.message)

    def upgrade(self):
        """Capture the current selection, resolving a project preview before asking for approval."""
        if self.busy() or self.scan is None or self.scan.warning:
            return
        chosen = tuple(p for p in self.available() if p.name in self.selected)
        if not chosen and not self.scan.baseline:
            return
        if self.scan.manager == PROJECT:
            job = Job(self.target, mode="preview", scan=self.scan, selected=chosen)
            self.launch(job, "Reviewing project changes…")
        else:
            self.confirm(chosen)

    def confirm(self, chosen, plan=None):
        """Display the target, exact commands and changes, and act only on explicit acceptance."""
        scan = self.scan
        if plan is not None:
            commands = [update_command(scan, chosen)]
            changes = plan.describe()
            if scan.baseline:
                verb = "Sync project"
                note = "Sync .venv to the existing uv.lock. This can install project code."
            else:
                verb = "Upgrade"
                note = "Update uv.lock and sync .venv. Related dependencies may change. pyproject.toml stays unchanged."
        else:
            commands = [update_command(scan, (p,)) for p in chosen]
            changes = [f"{p.name}   {p.current} → {p.target}" for p in chosen]
            verb = "Upgrade"
            note = "Dependencies may also change. Completed upgrades will remain installed if you stop."
        details = "\n".join(changes) + "\n\n" + "\n".join(command_text(cmd) for cmd in commands)
        shown = "\n".join(changes[:8])
        if len(changes) > 8:
            shown += f"\n… and {len(changes)-8} more. See details."
        box = QMessageBox(self)
        box.setWindowTitle("PipLens  ·  " + scan.manager)
        box.setTextFormat(Qt.TextFormat.PlainText)
        noun = "tool" if scan.manager == TOOLS else "package"
        if len(chosen) != 1:
            noun += "s"
        box.setText("Sync this project?" if scan.baseline else f"Upgrade {len(chosen)} selected {noun}?")
        box.setInformativeText(f"{scan.location}\n\n{shown}\n\n{note}")
        box.setDetailedText(details)
        accept = box.addButton(verb, QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() != accept or self.busy() or self.scan is not scan:
            return
        self.launch(Job(scan.target, mode="apply", scan=scan, selected=chosen, plan=plan), "Verifying selection…")

    def stop(self):
        """Cancel a check or request a stop after the package manager finishes writing."""
        if not self.job:
            return
        applying = self.job.mode == "apply"
        if applying and self.job.scan.manager == PROJECT:
            return
        self.job.requestInterruption()
        self.status.setText("Stopping after the current command…" if applying else "Canceling…")
        self.stop_btn.setEnabled(False)

    def finish_scan(self, scan):
        """Report the checked scope, including exclusions, pins and synchronization needs."""
        total = len(scan.rows)
        n = sum(p.eligible for p in scan.rows)
        held = sum(p.kind in ("Excluded", "Constrained") for p in scan.rows)
        summary = f"{total} installed   /   {n} available"
        if held:
            summary += f"   /   {held} excluded or constrained"
        subject = "tools" if scan.manager == TOOLS else "packages"
        self.message = ("No upgrades reported for this environment." if total
                        else f"No {subject} found in this scope.")
        if scan.baseline is not None:
            self.message = "Sync this project's .venv with uv.lock before checking for upgrades."
            summary = "Project sync needed. Review changes with Sync project."
        if scan.warning:
            self.write(scan.warning, "warn")
        if scan.manager == TOOLS and held:
            self.write("Constrained tools are skipped when the latest release is outside the saved requirement.", "warn")
        self.write(summary, "warn" if scan.baseline else "ok")
        status = "Read only" if scan.warning else ("Sync needed" if scan.baseline else "Check complete")
        self.status.setText(self.summary or status)
        self.summary = ""
        self.populate(scan)

    def finish_update(self, job):
        """Summarize verified versions and either rescan or mark completed rows in place."""
        good, bad = len(job.updated), len(job.failed)
        result = f"{good} upgraded   /   {bad} failed"
        if job.scan.baseline and not job.error:
            result = "Project synchronized"
        if job.cancelled:
            result += "   /   Stopped"
        if job.error:
            result = "Upgrade failed. Check the log and refresh."
        self.status.setText(result)
        self.write(result, "bad" if bad or job.error else "warn" if job.cancelled else "ok")
        self.states = {name: "Updated" for name in job.updated}
        self.states.update({name: "Failed" for name in job.failed})
        self.selected.difference_update(self.states)
        if job.error:
            self.scan = None
            self.selected.clear()
        elif job.scan.manager == PROJECT or (self.auto.isChecked() and not job.cancelled):
            self.summary = result
            self.refresh()
            return
        else:
            for i, row in enumerate(self.rows):
                if row.name in job.updated:
                    self.rows[i] = replace(row, current=row.target, target=DASH, kind="Updated")
                    self.table.item(i, 2).setText(row.target)
                    self.table.item(i, 4).setText(DASH)
        self.sync()

    def on_finished(self):
        """Release the worker before a new check, a confirmation dialog or a deferred close."""
        job, self.job = self.job, None
        job.deleteLater()
        self.progress.hide()
        if self.closing:
            self.close()
            return
        if job.mode == "apply":
            self.finish_update(job)
        elif job.error or job.cancelled:
            self.status.setText("Check canceled" if job.cancelled else "Check failed")
            self.message = job.error or "Check canceled. Press F5 to retry."
            if job.mode == "scan":
                self.scan = None
                self.rows, self.selected, self.states = [], set(), {}
                self.table.setRowCount(0)
                self.summary = ""
                self.show_target()
            self.sync()
        elif job.mode == "preview":
            self.status.setText("Review ready")
            self.sync()
            self.confirm(job.selected, job.plan)
        else:
            self.finish_scan(job.scan)

    def closeEvent(self, event):
        """Cancel read-only work and let any active installation finish before destroying the window."""
        if self.busy():
            self.closing = True
            self.stop()
            if self.job.mode == "apply":
                self.status.setText("Finishing the current installation before closing…")
            event.ignore()
        else:
            event.accept()


def make_app():
    """Create the Qt application using the English locale, Fusion style and default font."""
    QLocale.setDefault(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
    app = QApplication(sys.argv)
    app.setApplicationName("PipLens")
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())
    f = QFont()
    f.setFamilies(["Inter", "Segoe UI", "Noto Sans", "Helvetica Neue", app.font().family()])
    f.setPixelSize(13)
    app.setFont(f)
    return app


def main():
    """Parse optional scope arguments and run the desktop application."""
    parser = argparse.ArgumentParser(description="Review Python packages in a venv, uv project or uv tool directory.")
    parser.add_argument("folder", nargs="?", type=Path, help="Path to a venv, Python executable or uv project")
    parser.add_argument("--backend", choices=("auto", "pip", "uv"), default="auto",
                        help="Manager for standalone virtual environments")
    parser.add_argument("--tools", action="store_true", help="Start in the uv tools view")
    args = parser.parse_args()
    if args.tools and args.folder:
        parser.error("Choose either a folder or --tools.")
    try:
        target = Target(Path.home(), "tools") if args.tools else (
            target_at(args.folder) if args.folder else initial_target())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    app = make_app()
    window = MainWindow(target, {"auto": AUTO, "pip": PIP, "uv": UV}[args.backend])
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
