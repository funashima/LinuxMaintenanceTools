#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["PyQt6>=6.5,<7", "packaging>=23.2", "networkx>=3.2,<4", "numpy>=1.24", "scipy>=1.10"]
# ///
"""Pip Version Manager 2.0 — Inspect releases and explore Python dependencies.

Run the GUI in isolation:
    uv run PipVersionManager_2_0.py /path/to/project
    uv run PipVersionManager_2_0.py /path/to/venv --read-only

Or install PyQt6, packaging, networkx, numpy and scipy in a GUI environment
and run python PipVersionManager_2_0.py. The selected Python only needs its
standard library. Select trusted environments because startup code, package
metadata preparation and builds can run third-party code.

The Versions tab looks up selected registry package names on public PyPI.
The chosen manager uses its configured installation indexes. For private
environments use --offline to disable release lookups and installation.
Standalone environments support pip or uv pip. A project with uv.lock uses
uv sync and the default dependency groups. Its constraints remain in force.
The exact version is a resolution request, not a new pin in pyproject.toml.
Installed requirements are evaluated for the target interpreter, without
assuming optional extras were requested. A graph edge A -> B means A needs B.
"""
from __future__ import annotations

import argparse
import json
import math as _gm
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path

try:
    import networkx as nx
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import InvalidVersion, Version
    from PyQt6 import QtCore as _gc
    from PyQt6 import QtGui as _gg
    from PyQt6 import QtWidgets as _gw
    from PyQt6.QtCore import (
        QAbstractTableModel,
        QLocale,
        QPointF,
        QRectF,
        QSortFilterProxyModel,
        Qt,
        QThread,
        QTimer,
        pyqtSignal,
    )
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
        QDialog,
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
        QStackedWidget,
        QTableView,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    raise SystemExit(f"{exc}\nRun this file with uv run, or install PyQt6 packaging networkx numpy scipy.") from None

NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
DASH = "—"
UNKNOWN = "Unknown"
PIP, UV, PROJECT = "pip", "uv pip", "uv sync"
AUTO = "Auto"


def canon(name: str) -> str:
    """Return the normalized distribution name used for comparisons and lookups."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError(f"Invalid package name: {str(name)[:100]}")
    return re.sub(r"[-_.]+", "-", name).lower()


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
                "user": "Current Python",
                "choose": "Select an environment"}[self.kind]

    def snapshot(self) -> tuple:
        """Capture target identity and project inputs to detect changes before any version change."""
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
        "PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER", "PIP_PYTHON",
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


def clean_log(text: str) -> str:
    """Remove terminal escapes and mask credentials embedded in index URLs."""
    text = ANSI.sub("", text)
    return re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1***@", text).strip()


def command_text(argv: list[str]) -> str:
    """Render a command for review without invoking a shell."""
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


# This program is passed to the target interpreter. It imports no GUI libraries.
PROBE = r"""
import importlib.metadata as md
import importlib.util, json, os, platform, site, sys, sysconfig
from pathlib import Path
is_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
root = Path(sys.prefix if is_venv else site.getusersitepackages()).resolve()
iv = sys.implementation.version
impl = ".".join(str(x) for x in iv[:3])
if iv.releaselevel != "final":
    impl += iv.releaselevel[0] + str(iv.serial)
markers = dict(implementation_name=sys.implementation.name,
    implementation_version=impl, os_name=os.name, sys_platform=sys.platform,
    platform_machine=platform.machine(), platform_release=platform.release(),
    platform_system=platform.system(), platform_version=platform.version(),
    platform_python_implementation=platform.python_implementation(),
    python_version=".".join(platform.python_version_tuple()[:2]),
    python_full_version=platform.python_version(), extra="")
items = []
issues = []
for dist in md.distributions():
    try:
        meta = dist.metadata
        name = meta.get("Name")
        version = meta.get("Version")
        if not name or not version:
            issues.append("Skipped a distribution with missing metadata.")
            continue
        path = Path(dist.locate_file("")).resolve()
        source = ""
        if root != path and root not in path.parents:
            source = "Inherited" if is_venv else "System"
        raw = dist.read_text("direct_url.json")
        if raw:
            source = "Direct URL"
            try:
                origin = json.loads(raw)
                if origin.get("dir_info", {}).get("editable"):
                    source = "Editable"
                elif "vcs_info" in origin:
                    source = "VCS"
                elif origin.get("url", "").startswith("file:"):
                    source = "Local"
            except (ValueError, AttributeError):
                pass
        info = {}
        for key in ("Summary","Home-page","Author","Author-email","License-Expression","License","Requires-Python"):
            info[key] = str(meta.get(key, "") or "").strip()[:3500]
        if not info["Home-page"]:
            for url in meta.get_all("Project-URL", []):
                label, _, addr = str(url).partition(",")
                if label.strip().lower() in ("home", "homepage", "repository", "source"):
                    info["Home-page"] = addr.strip()[:500]
                    break
        items.append([str(name),str(version),source,info,[str(x) for x in dist.requires or ()]])
    except (ValueError, OSError, TypeError, AttributeError):
        issues.append("Skipped unreadable distribution metadata.")
print(json.dumps(dict(version=platform.python_version(), prefix=sys.prefix, site=str(root),
    venv=is_venv, markers=markers, packages=items, issues=issues,
    pip=importlib.util.find_spec("pip") is not None,
    external=not is_venv and (Path(sysconfig.get_path("stdlib"))/"EXTERNALLY-MANAGED").is_file())))
"""


@dataclass(frozen=True)
class PackageRow:
    """Installed version, source classification and metadata from the selected Python."""

    name: str
    version: str
    origin: str
    info: dict[str, str]
    requires: tuple[str, ...]

    @property
    def key(self):
        """The distribution name normalized for index queries and graph lookups."""
        return canon(self.name)


def as_version(value: str) -> Version | None:
    """Parse PEP 440 versions without dropping the entire inventory on a legacy tag."""
    try:
        return Version(value)
    except (InvalidVersion, TypeError):
        return None


def inventory(data: dict) -> dict[str, PackageRow]:
    """Collect packages by their canonical names and mark duplicates as read-only."""
    result = {}
    for name, version, source, info, requirements in data["packages"]:
        if not NAME.fullmatch(name):
            data["issues"].append(f"Skipped invalid distribution name {name[:60]}.")
            continue
        key = canon(name)
        if key in result:
            result[key] = replace(result[key], origin="Duplicate")
        else:
            result[key] = PackageRow(name, version, source, info, tuple(requirements))
    return dict(sorted(result.items()))


def build_dependency_graph(packages: dict[str, PackageRow], markers: dict, issues: list[str]):
    """Resolve active requirements against the target Python, recording missing or conflicting edges.

    Extras are not reliably recorded by installers. Evaluate the base
    requirements with an empty extra and ignore self-referential edges.
    """
    graph = nx.DiGraph()
    labels = {k: p.name for k, p in packages.items()}
    for k, row in packages.items():
        graph.add_node(k, version=row.version, label=row.name, missing=False)
    for src, package in packages.items():
        for text in package.requires:
            try:
                spec = Requirement(text)
                if spec.marker and not spec.marker.evaluate(environment=markers):
                    continue
                dst = canon(spec.name)
            except (InvalidRequirement, ValueError, KeyError, TypeError, RuntimeError):
                issues.append(f"Skipped an unreadable requirement of {package.name}.")
                continue
            if src == dst:
                continue
            if dst not in packages:
                labels[dst] = spec.name
                graph.add_node(dst, version="", label=spec.name, missing=True)
            installed = as_version(packages[dst].version) if dst in packages else None
            conflict = bool(installed is not None and not spec.specifier.contains(installed, prereleases=True))
            previous = graph.get_edge_data(src, dst, default={})
            specs = (*previous.get("specs", ()), str(spec.specifier))
            req = ", ".join(s for s in specs if s) or ("Direct URL" if spec.url else "Any version")
            graph.add_edge(src, dst, requirement=req, specs=specs, conflict=conflict or previous.get("conflict", False))
    return graph, labels


@dataclass(frozen=True)
class Release:
    """A PyPI version with its file-level availability and compatibility information."""

    tag: str
    version: Version
    date: str
    yanked: bool
    reason: str
    compatible: bool
    python: str

    @property
    def available(self):
        """Whether at least one non-yanked file allows the target Python."""
        return not self.yanked and self.compatible


def parse_releases(payload: dict, python: str) -> tuple[Release, ...]:
    """Filter empty releases and distinguish partial yanks from fully withdrawn versions."""
    records = payload.get("releases")
    if not isinstance(records, dict):
        raise TypeError("The registry returned no release data.")
    result = []
    for tag, files in records.items():
        ver = as_version(tag)
        if ver is None or not isinstance(files, list) or not files:
            continue
        current = [f for f in files if not f.get("yanked")]
        relevant = current or files
        constraints = {str(f.get("requires_python") or "").strip() for f in relevant}
        compatible = False
        for constraint in constraints:
            try:
                if not constraint or SpecifierSet(constraint).contains(python, prereleases=True):
                    compatible = True
                    break
            except InvalidSpecifier:
                continue
        times = [str(f.get("upload_time_iso_8601") or f.get("upload_time") or "")[:10] for f in relevant]
        date = min((t for t in times if t), default=DASH)
        reason = next((str(f["yanked_reason"])[:350] for f in files if f.get("yanked_reason")), "")
        rules = " or ".join(sorted(constraints)) if "" not in constraints else "Any"
        result.append(Release(tag, ver, date, not current, reason, compatible, rules))
    return tuple(sorted(result, key=lambda r: r.version, reverse=True))


PYPI = "https://pypi.org/pypi"


def fetch_pypi_versions(name: str, python: str) -> tuple[Release, ...]:
    """Read a size-bounded release catalog and reject data for a different project."""
    url = f"{PYPI}/{canon(name)}/json"
    request = urllib.request.Request(url, headers={"User-Agent": "PipVersionManager/2.0", "Accept": "application/json"})
    limit = 64 * 1024 * 1024
    with urllib.request.urlopen(request, timeout=12) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("The release catalog exceeds the 64 MiB limit.")
    data = json.loads(raw)
    if canon(data.get("info", {}).get("name", name)) != canon(name):
        raise ValueError("Unexpected project in registry response.")
    return parse_releases(data, python)


class ReleaseJob(QThread):
    """Look up one package without blocking selection or navigation."""

    def __init__(self, key, python, generation):
        """Record the name and environment generation for stale-result checks."""
        super().__init__()
        self.key, self.python, self.generation = key, python, generation
        self.releases = ()
        self.error = ""

    def run(self):
        """Report lookup failures separately from a valid but empty release history."""
        try:
            self.releases = fetch_pypi_versions(self.key, self.python)
        except urllib.error.HTTPError as exc:
            self.error = ("No PyPI project found." if exc.code == 404 else f"PyPI returned HTTP {exc.code}.")
        except Exception as exc:  # noqa: BLE001 -- keep background exceptions inside Qt.
            self.error = "PyPI lookup failed. " + clean_log(str(exc))[:180]


@dataclass(frozen=True)
class Scan:
    """The installed metadata, interpreter identity and dependency graph from a single scan."""

    target: Target
    manager: str
    executable: str
    python: str
    packages: dict[str, PackageRow]
    graph: nx.DiGraph
    labels: dict[str, str]
    signature: tuple
    warning: str = ""

    def conflicts(self, key: str, version: Version, changed=()) -> tuple[str, ...]:
        """Find installed consumers that reject the proposal and are absent from the change plan."""
        problems = []
        for src in self.graph.predecessors(key):
            if src in changed or src not in self.packages:
                continue
            edge = self.graph[src][key]
            if any(not SpecifierSet(s).contains(version, prereleases=True) for s in edge["specs"]):
                problems.append(f"{self.labels[src]} requires {self.labels[key]}{edge['requirement']}")
        return tuple(sorted(problems))


@dataclass(frozen=True)
class Selection:
    """The immutable installed row and specific PyPI release chosen in the UI."""

    package: PackageRow
    release: Release

    def command(self, scan: Scan) -> tuple[str, ...]:
        """Build a single exact version request without editing project constraints."""
        package, release = self.package, self.release
        if (scan.warning or package.origin or scan.packages.get(package.key) != package
                or not release.available or as_version(release.tag) != release.version
                or as_version(package.version) == release.version):
            raise ValueError("This release cannot be installed in the selected environment.")
        pin = f"{package.key}=={release.version}"
        if scan.manager == PROJECT:
            return scan.executable, "sync", "--inexact", "--upgrade-package", pin
        if scan.manager == UV:
            return scan.executable, "pip", "install", "--python", str(scan.target.python), pin
        scope = ("--user",) if scan.target.kind == "user" else ()
        return str(scan.target.python), "-m", "pip", "install", *scope, pin


@dataclass(frozen=True)
class Plan:
    """Normalized package changes and the exact command reviewed by the user."""

    command: tuple[str, ...]
    changes: tuple[tuple[str, str, str], ...]

    def lines(self, scan: Scan) -> list[str]:
        """Describe the installed and proposed versions of every affected package."""
        return [f"{scan.labels.get(name, name)}    {old} → {new}" for name, old, new in self.changes]


def parse_plan(scan: Scan, selection: Selection, text: str) -> Plan:
    """Check pip or uv preview data and reject unreviewed environments, removals or version drift."""
    report = json.loads(text)
    before, after = {}, {}
    if scan.manager == PIP:
        for item in report["install"]:
            meta = item["metadata"]
            name = canon(meta["name"])
            if item.get("is_yanked"):
                raise ValueError(f"The index marked {name} as yanked. Choose a different release.")
            after[name] = meta["version"]
    else:
        if report.get("dry_run") is not True:
            raise ValueError("uv did not return a dry-run report.")
        if scan.manager == PROJECT:
            plan = report["sync"]
            if (Path(report["lock"]["path"]).resolve() != (scan.target.root / "uv.lock").resolve()
                    or Path(plan["environment"]["path"]).resolve() != scan.target.env.resolve()
                    or plan["action"] not in ("update", "check")):
                raise ValueError("uv would replace the environment or use another project. Check its root.")
        else:
            plan = report
        for item in plan["changes"]:
            name, action = canon(item["name"]), item["action"]
            if action not in ("installed", "uninstalled"):
                raise ValueError("Unrecognized uv change. Check the installed uv version.")
            dest = after if action == "installed" else before
            if name in dest:
                raise ValueError("Multiple versions of the same distribution were reported.")
            dest[name] = item.get("version") or DASH
    if before.keys() - after.keys():
        raise ValueError("This plan removes other packages. Review the environment in a terminal.")
    requested = selection.package.key
    if scan.manager == UV and before.get(requested) != selection.package.version:
        raise ValueError("uv did not report replacing the installed package. Check the selected environment.")
    if as_version(after.get(requested, "")) != selection.release.version:
        raise ValueError("The resolver did not select the requested version. Review the project constraints.")
    changes = []
    for name, target in sorted(after.items()):
        row = scan.packages.get(name)
        old = row.version if row else DASH
        if name in before and before[name] != old:
            raise ValueError(f"{name} changed since the scan. Reload the package list.")
        if row and row.origin and target != old:
            raise ValueError(f"{row.name} comes from {row.origin}. Review this change outside the app.")
        candidate = as_version(target)
        if candidate is None:
            raise ValueError(f"No verifiable version was reported for {name}.")
        if row:
            conflicts = scan.conflicts(name, candidate, changed=after.keys())
            if conflicts:
                raise ValueError("Conflict: " + " / ".join(conflicts))
        changes.append((name, old, target))
    return Plan(selection.command(scan), tuple(changes))


class Cancelled(Exception):
    """An explicit stop request during a read-only command."""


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

    def __init__(self, target: Target, preference=AUTO, *, mode="scan", scan=None, selected=None, plan=None):
        """Snapshot all choices so later UI changes cannot redirect a running job."""
        super().__init__()
        self.target, self.preference, self.mode = target, preference, mode
        self.scan, self.selected, self.plan = scan, selected, plan
        self.env = child_env(target)
        self.cwd = target.root if target.kind == "project" else (
            target.root.parent if target.kind == "venv" else Path.home())
        launcher = os.environ.get("UV", "") if os.environ.get("UV_RUN_RECURSION_DEPTH") else ""
        self.uv = (launcher if launcher and Path(launcher).is_absolute() and Path(launcher).is_file()
                   else shutil.which("uv", path=self.env["PATH"]))
        self.error = ""
        self.cancelled = False
        self.writing = False
        self.verified = False

    def command(self, argv, *, live=False, quiet=False, timeout=240, sensitive=False) -> str:
        """Execute without a shell, stream writes and poll read-only work for cancellation.

        Once a package manager starts writing, let it finish. The stop request
        is honored between operations to avoid damaging an environment.
        Sensitive configuration probes return stdout privately. Their command,
        output, warnings and diagnostic text must never be sent to the GUI.
        """
        if sensitive and live:
            raise ValueError("Configuration probes cannot stream output.")
        if not self.writing and self.isInterruptionRequested():
            raise Cancelled
        if not (quiet or sensitive):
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
            if sensitive:
                if proc.returncode:
                    raise RuntimeError("Could not check the package manager configuration. "
                                       "Review its settings before trying again.")
                return output
            if proc.returncode:
                detail = clean_log(err or output)
                if detail:
                    self.log.emit(detail, "bad")
                raise RuntimeError(f"{Path(argv[0]).name} exited with code {proc.returncode}."
                                   + (" " + detail.splitlines()[-1][:230] if detail else " See the activity log."))
            if err.strip() and not quiet:
                self.log.emit(clean_log(err), "warn" if "warning" in err.lower() else "raw")
            if re.search(r"(?i)could not fetch url|failed to fetch|retrying \(retry|connection (?:error|broken)", err):
                self.log.emit("Some index requests needed retries. Check the log for details.", "warn")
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
            if t.kind == "project":
                raise RuntimeError("This uv project has no .venv. Run uv sync in the project first.")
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
        return manager

    def fetch(self) -> Scan:
        """Inspect the target even when writes are unavailable and construct the graph in the worker."""
        signature = self.target.snapshot()
        data = self.probe()
        packages = inventory(data)
        manager = PROJECT if self.target.kind == "project" else self.environment_manager(data)
        warning = ""
        if manager != PIP and not self.uv:
            warning = "uv was not found. Install uv or select pip in a standalone environment."
        elif manager == PIP and not data["pip"]:
            warning = "No pip in the selected Python. Try uv pip."
        elif data["external"]:
            warning = "Externally managed Python. Open a virtual environment to change versions."
        elif self.target.kind == "project" and not locked(self.target.root):
            warning = "Project lockfile missing. Reopen the environment."
        self.phase.emit("Evaluating installed requirements…")
        graph, labels = build_dependency_graph(packages, data["markers"], data["issues"])
        if data["issues"]:
            self.log.emit(f"{len(data['issues'])} metadata records could not be read.", "warn")
        if self.target.snapshot() != signature:
            raise RuntimeError("The environment changed during the scan. Refresh and try again.")
        exe = str(self.target.python) if manager == PIP else self.uv or ""
        return Scan(self.target, manager, exe, data["version"], packages, graph, labels, signature, warning)

    def check_destination(self, argv: tuple[str, ...]) -> None:
        """Reject installer configuration that can redirect an otherwise valid preview.

        pip and uv pip can honor target and prefix settings from configuration
        files even when the command names an explicit Python. Read each
        manager's effective settings privately, preserving custom indexes.
        Project mode validates its lockfile and environment in parse_plan.
        """
        if self.scan.manager == PIP:
            config = self.command([argv[0], "-m", "pip", "config", "list"],
                                  sensitive=True, timeout=30)
            for line in config.splitlines():
                key, sep, raw = line.partition("=")
                section, _, option = key.strip().lower().partition(".")
                if not sep or section not in ("global", "install", ":env:"):
                    continue
                if option not in ("target", "prefix", "root", "python", "user"):
                    continue
                value = raw.strip().strip("'\"").strip().lower()
                if not value:
                    continue
                if option == "user" and (self.target.kind == "user" or value in ("0", "no", "off", "false")):
                    continue
                raise RuntimeError(f"pip configuration sets {section}.{option}. "
                                   "Remove this destination override before changing versions.")
        elif self.scan.manager == UV:
            # --quiet suppresses --show-settings itself. Capture the settings
            # without logging them, including diagnostics on command failure.
            settings = self.command([*argv, "--dry-run", "--show-settings"],
                                    sensitive=True, timeout=30)
            for option in ("target", "prefix"):
                values = re.findall(rf"(?m)^[ \t]*{option}:[ \t]*([^,\n]+)", settings)
                if not values:
                    raise RuntimeError("Could not verify the uv pip destination. "
                                       "Check your uv version and settings.")
                if any(value.strip() != "None" for value in values):
                    raise RuntimeError(f"uv pip configuration sets {option}. "
                                       "Remove this destination override before changing versions.")

    def inspect_plan(self) -> Plan:
        """Recheck the project, release and local inventory before resolving an exact change."""
        scan, selected = self.scan, self.selected
        argv = selected.command(scan)
        if self.target.snapshot() != scan.signature or self.target != scan.target:
            raise RuntimeError("The interpreter or project files changed. Reload and try again.")
        if self.target.kind == "venv" and self.target.root.name == ".venv" and locked(self.target.root.parent):
            raise RuntimeError("A lockfile was added. Reopen the project before continuing.")
        if scan.manager != PIP and self.require_uv() != scan.executable:
            raise RuntimeError("The uv executable changed. Reload the environment.")
        current = self.probe()
        if inventory(current) != scan.packages or current["version"] != scan.python:
            raise RuntimeError("The installed packages changed. Reload and select the version again.")
        self.check_destination(argv)
        self.phase.emit("Rechecking the release on PyPI…")
        fresh = fetch_pypi_versions(selected.package.name, scan.python)
        if not any(r.tag == selected.release.tag and r.available for r in fresh):
            raise RuntimeError("The release is no longer available. Refresh the PyPI list.")
        self.phase.emit("Resolving the proposed changes…")
        if scan.manager == PIP:
            args = [*argv, "--dry-run", "--report", "-", "--quiet"]
        else:
            args = [*argv, "--dry-run", "--output-format", "json", "--quiet"]
        try:
            return parse_plan(scan, selected, self.command(args))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise RuntimeError("Unsupported preview format. Check your pip or uv version.") from exc

    def apply(self):
        """Commit only the reviewed changes and check the installed distributions afterwards."""
        if self.inspect_plan() != self.plan or self.target.snapshot() != self.scan.signature:
            raise RuntimeError("The proposed changes are different. Review the new plan first.")
        if self.isInterruptionRequested():
            raise Cancelled
        self.writing = True
        self.phase.emit("Installing the selected version…")
        self.command(list(self.plan.command), live=True)
        self.phase.emit("Verifying installed packages…")
        if self.scan.manager == PROJECT:
            self.command([self.scan.executable, "sync", "--inexact", "--locked", "--check"])
        rows = inventory(self.probe())
        for name, old, new in self.plan.changes:
            if name not in rows or as_version(rows[name].version) != as_version(new):
                raise RuntimeError(f"Could not verify {name} {new} after installation.")
        self.verified = True
        self.log.emit(f"Verified {self.selected.package.name} {self.selected.release.tag}.", "ok")

    def run(self):
        """Dispatch exactly one operation and return failures to the GUI thread."""
        try:
            if self.mode == "scan":
                self.scan = self.fetch()
            elif self.mode == "preview":
                self.plan = self.inspect_plan()
            elif self.mode == "apply":
                self.apply()
            else:
                raise ValueError("Unknown job mode.")
        except Cancelled:
            self.cancelled = True
        except Exception as exc:  # noqa: BLE001 -- report exceptions at the Qt thread boundary.
            self.error = clean_log(str(exc)) or type(exc).__name__
            self.log.emit(self.error, "bad")


# Shared visual language for the desktop package managers.
INK, ACCENT = "#202c3b", "#2763c4"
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
QTableWidget, QTableView { border:0; background:white; outline:0; }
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
QLineEdit, QComboBox#manager { border:1px solid #d2dae5; border-radius:6px; background:#fff;
    padding:0 9px; min-height:30px; color:#2b3e54; }
QComboBox#manager { min-height:34px; padding-right:16px; font-weight:600; }
QComboBox#manager::drop-down { border:0; width:24px; background:transparent; }
QComboBox:disabled { background:#f5f7fa; color:#475b74; }
QComboBox QAbstractItemView { background:white; selection-color:#1f53aa; selection-background-color:#e5efff; }
QLineEdit:focus, QComboBox#manager:focus { border-color:#6798e8; }
QLabel#badge { color:#2457a8; background:#e9f2ff; border-radius:6px; padding:6px 10px; }
QTableView { gridline-color:#edf0f4; alternate-background-color:#f8fbfe;
    selection-background-color:#e7f2fd; selection-color:#1f53aa; }
QTableView::item { padding:0px 9px; border-bottom:1px solid #eef0f5; }
QTableView::item:hover { background:#f2f7ff; }
QTableView::item:selected { background:#e1eeff; color:#1c4c9a; }
QTableView::item:selected:active { background:#dceaff; }
QTableView#releases::item:selected { background:#e5efff; color:#154992; }
QHeaderView::section {padding:0px 9px;}
QLabel#chip {color:#2257a5; background:#e9f2ff; border-radius:6px; padding:5px 9px;}
QLabel#hint {color:#526076;}
QLabel#blocked {color:#9d4537;}
QPlainTextEdit#details { background:#fff; color:#334058; padding:10px 14px; border:0; }
QPlainTextEdit#review { background:#f4f7fb; color:#25384c; padding:9px; border:1px solid #dce3ee; border-radius:6px; }
QPushButton#tab {min-height:39px;}
QPushButton#flat:hover {background:#eff6ff; color:#1f53aa;}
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


# ------------------------------ Dependency graph ------------------------------
def _graph_font(size, strong=False):
    """Return a graph label font whose pixel size is independent of the desktop theme."""
    face = _gg.QFont(_gw.QApplication.font())
    face.setPixelSize(size)
    face.setWeight(_gg.QFont.Weight.DemiBold if strong else _gg.QFont.Weight.Normal)
    return face


class _PackageNode(_gw.QGraphicsItem):
    """Draw one labeled package with a version, hover state and selectable hit area."""

    def __init__(self, name, title, attributes, level, label_size, node_size, alpha):
        """Measure a card before layout so long names cannot overlap adjacent cards."""
        super().__init__()
        self.name = name
        self.level = level
        self.alpha = alpha
        self.missing = attributes.get("missing", False)
        version = "Missing" if self.missing else str(attributes.get("version") or "")
        self.font = _graph_font(label_size + int(level == 0), True)
        self.small = _graph_font(max(10, label_size - 2))
        metrics = _gg.QFontMetrics(self.font)
        secondary = _gg.QFontMetrics(self.small)
        self.title = metrics.elidedText(title, _gc.Qt.TextElideMode.ElideRight, 180)
        self.version = secondary.elidedText(version, _gc.Qt.TextElideMode.ElideRight, 180)
        pad = _gm.sqrt(node_size) * 0.55 + (4 if level == 0 else 0)
        w = max(70, metrics.horizontalAdvance(self.title), secondary.horizontalAdvance(self.version)) + 16 + 2 * pad
        h = metrics.height() + (secondary.height() + 2 if version else 0) + 4 + 1.25 * pad
        self.box = _gc.QRectF(-w / 2, -h / 2, w, h)
        self.links = []
        self.setAcceptHoverEvents(True)
        self.setCursor(_gc.Qt.CursorShape.PointingHandCursor)
        self.setToolTip((title + "\n" + version).strip())
        self.setZValue(2)

    def boundingRect(self):
        """Include the hover outline and the slight lower shadow in scene invalidation."""
        return self.box.adjusted(-3, -3, 3, 4)

    def paint(self, painter, option, widget=None):
        """Distinguish selected, direct, transitive and missing packages without hiding text."""
        hover = self.isUnderMouse()
        if self.missing:
            fill, border, text, hint = "#fff1ed", "#dc806a", "#a03f28", "#ad5036"
        elif self.level == 0:
            fill, border, text, hint = "#2563c6", "#1c55aa", "#ffffff", "#e6f0ff"
            if self.alpha < 0.74:
                text, hint = "#152948", "#1b3761"
        elif self.level == 1:
            fill, border, text, hint = "#eff6ff", "#9cbfec", "#163d7b", "#4c6689"
        else:
            fill, border, text, hint = "#ffffff", "#c6cedb", "#26344a", "#657187"
        painter.setPen(_gc.Qt.PenStyle.NoPen)
        painter.setBrush(_gg.QColor(44, 28, 78, int(13 * self.alpha)))
        painter.drawRoundedRect(self.box.translated(0, 2), 10, 10)
        color = _gg.QColor(fill)
        color.setAlphaF(self.alpha)
        painter.setBrush(color)
        painter.setPen(_gg.QPen(_gg.QColor("#3975d0" if hover else border), 2.0 if hover else 1.25))
        painter.drawRoundedRect(self.box, 10, 10)
        align = _gc.Qt.AlignmentFlag.AlignCenter
        painter.setFont(self.font)
        painter.setPen(_gg.QColor(text))
        gap = _gg.QFontMetrics(self.small).height() + 2 if self.version else 0
        painter.drawText(self.box.adjusted(0, 0, 0, -gap), align, self.title)
        if self.version:
            painter.setFont(self.small)
            painter.setPen(_gg.QColor(hint))
            painter.drawText(self.box.adjusted(0, _gg.QFontMetrics(self.font).height() + 2, 0, 0),
                             align, self.version)

    def hoverEnterEvent(self, event):
        """Emphasize every incident requirement, including incoming ones."""
        for link in self.links:
            link.highlight(True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        """Restore the usual colors and stacking order when the cursor departs."""
        for link in self.links:
            link.highlight(False)
        super().hoverLeaveEvent(event)


class _RequirementLink(_gw.QGraphicsPathItem):
    """A directed requirement whose arrow always points to the required package."""

    def __init__(self, source, target, attributes, layered, reciprocal):
        """Clip endpoints to card edges and route opposite directions on separate curves."""
        self.conflict = bool(attributes.get("conflict", False))
        self.direct = not source.level or not target.level
        a, b = source.pos(), target.pos()
        delta = b - a
        vertical = abs(delta.x()) < 0.01 if layered else abs(delta.y()) > 0.75 * abs(delta.x())
        if vertical:
            sign = 1 if delta.y() > 0 else -1
            if layered:
                start = a + _gc.QPointF(sign * source.box.width() / 2, 0)
                end = b + _gc.QPointF(sign * (target.box.width() / 2 + 2), 0)
                c1 = c2 = _gc.QPointF(sign * (38 + 0.07 * abs(delta.y())), 0)
            else:
                start = a + _gc.QPointF(0, sign * source.box.height() / 2)
                end = b - _gc.QPointF(0, sign * (target.box.height() / 2 + 2))
                c1 = _gc.QPointF(24 * sign if reciprocal else 0, (end.y() - start.y()) * 0.48)
                c2 = _gc.QPointF(c1.x(), -c1.y())
        else:
            sign = 1 if delta.x() > 0 else -1
            start = a + _gc.QPointF(sign * source.box.width() / 2, 0)
            end = b - _gc.QPointF(sign * (target.box.width() / 2 + 2), 0)
            c1 = _gc.QPointF((end.x() - start.x()) * 0.48, 22 * sign if reciprocal else 0)
            c2 = _gc.QPointF(-c1.x(), c1.y())
        path = _gg.QPainterPath(start)
        path.cubicTo(start + c1, end + c2, end)
        super().__init__(path)
        direction = c2 / max(0.01, _gm.hypot(c2.x(), c2.y()))
        back = end + 8 * direction
        side = _gc.QPointF(-direction.y(), direction.x()) * 3.8
        self.tip = _gw.QGraphicsPolygonItem(_gg.QPolygonF([end, back + side, back - side]), self)
        self.tip.setPen(_gg.QPen(_gc.Qt.PenStyle.NoPen))
        self.setToolTip(str(attributes.get("requirement") or f"{source.name} requires {target.name}"))
        source.links.append(self)
        target.links.append(self)
        self.highlight(False)

    def highlight(self, active):
        """Make hovered requirements easier to follow and preserve conflict coloring."""
        hex_color = "#ce5437" if self.conflict else (
            "#2563c6" if active else "#76a1e2" if self.direct else "#a4afc0")
        color = _gg.QColor(hex_color)
        pen = _gg.QPen(color, 2.6 if active else 1.65)
        if self.conflict:
            pen.setStyle(_gc.Qt.PenStyle.DashLine)
        self.setPen(pen)
        self.tip.setBrush(color)
        self.setZValue(1 if active else 0)


class _DependencyView(_gw.QGraphicsView):
    """A vector canvas with pointer-centered zoom, panning and click-to-focus."""

    clicked = _gc.pyqtSignal(str)
    zoomChanged = _gc.pyqtSignal(str)

    def __init__(self):
        """Hide scroll bars while retaining scroll ranges for drag gestures."""
        super().__init__()
        self.setScene(_gw.QGraphicsScene(self))
        self.setFrameShape(_gw.QFrame.Shape.NoFrame)
        self.setRenderHints(_gg.QPainter.RenderHint.Antialiasing | _gg.QPainter.RenderHint.TextAntialiasing)
        self.setHorizontalScrollBarPolicy(_gc.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(_gc.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTransformationAnchor(self.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(self.ViewportAnchor.AnchorViewCenter)
        self.setMinimumSize(130, 100)
        self.setMouseTracking(True)
        self._press = None
        self._dragging = False
        self._fit = True
        self.area = _gc.QRectF()
        self.message = "Select a package to see its dependencies."
        self.setAccessibleName("Package dependency graph")

    def drawBackground(self, painter, rect):
        """Provide a subtle fixed grid that stays quiet at all zoom levels."""
        painter.save()
        painter.resetTransform()
        box = self.viewport().rect()
        painter.fillRect(box, _gg.QColor("#fcfdff"))
        if self.area.isEmpty():
            painter.setPen(_gg.QColor("#66728a"))
            painter.drawText(box, _gc.Qt.AlignmentFlag.AlignCenter, self.message)
        else:
            painter.setPen(_gg.QPen(_gg.QColor("#dfe7f2"), 1.4))
            painter.drawPoints([_gc.QPoint(x, y) for x in range(11, box.width(), 22)
                                for y in range(11, box.height(), 22)])
        painter.restore()

    def fit(self):
        """Frame the entire graph with margins and avoid enlarging very small graphs."""
        self._fit = True
        self.resetTransform()
        if not self.area.isEmpty():
            zoom = min(1.25, max(1, self.viewport().width() - 48) / self.area.width(),
                       max(1, self.viewport().height() - 36) / self.area.height())
            self.scale(zoom, zoom)
            self.centerOn(self.area.center())
        self.zoomChanged.emit(f"{self.transform().m11():.0%}")

    def resizeEvent(self, event):
        """Automatically fit only until the user chooses a custom viewport."""
        super().resizeEvent(event)
        if self._fit:
            self.fit()

    def zoom(self, factor, anchor=None):
        """Keep the scene point under the anchor fixed while changing magnification."""
        if self.area.isEmpty():
            return
        self._fit = False
        center = self.viewport().rect().center()
        if anchor is None:
            anchor = center
        before = self.mapToScene(anchor)
        current = self.transform().m11()
        step = min(5.0, max(min(0.025, current), current * factor)) / current
        self.scale(step, step)
        self.centerOn(self.mapToScene(center) + before - self.mapToScene(anchor))
        self.zoomChanged.emit(f"{self.transform().m11():.0%}")

    def wheelEvent(self, event):
        """Support both wheel detents and high-resolution trackpad deltas."""
        delta = event.angleDelta().y() or event.pixelDelta().y()
        self.zoom(1.18 ** max(-5, min(5, delta / 120)), event.position().toPoint())
        event.accept()

    def mousePressEvent(self, event):
        """Delay the click decision until release to permit dragging over a node."""
        self._press = self._last = event.position().toPoint()
        self._dragging = False
        event.accept()

    def mouseMoveEvent(self, event):
        """Pan the scene after a short movement or forward hover events to the nodes."""
        if self._press is None:
            super().mouseMoveEvent(event)
            return
        point = event.position().toPoint()
        if self._dragging or (point - self._press).manhattanLength() > 4:
            self._dragging = True
            self._fit = False
            self.viewport().setCursor(_gc.Qt.CursorShape.ClosedHandCursor)
            shift = self._last - point
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + shift.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() + shift.y())
            self._last = point
        event.accept()

    def mouseReleaseEvent(self, event):
        """Emit the canonical package name only after an unambiguous left click."""
        point = event.position().toPoint()
        hit = self.itemAt(point)
        click = (self._press is not None and not self._dragging and
                 (point - self._press).manhattanLength() <= 4 and
                 event.button() == _gc.Qt.MouseButton.LeftButton)
        self._press = None
        self.viewport().unsetCursor()
        event.accept()
        if click and isinstance(hit, _PackageNode):
            self.clicked.emit(hit.name)


class _GraphControl:
    """Draw compact dropdown and stepper arrows consistently across platform styles."""

    def paintEvent(self, event):
        """Overlay antialiased chevrons without changing any native input behavior."""
        super().paintEvent(event)
        painter = _gg.QPainter(self)
        painter.setRenderHint(_gg.QPainter.RenderHint.Antialiasing)
        painter.setPen(_gg.QPen(_gg.QColor("#59718f"), 1.5))
        x, y = self.width() - 11, self.height() / 2
        offsets = [(0, 1)] if isinstance(self, _gw.QComboBox) else [(-5, -1), (5, 1)]
        for offset, direction in offsets:
            painter.drawPolyline([_gc.QPointF(x + dx, y + offset + direction * dy)
                                  for dx, dy in ((-3, -1.3), (0, 1.3), (3, -1.3))])
        painter.end()


class _GraphSelect(_GraphControl, _gw.QComboBox):
    """Select a traversal direction or graph layout."""


class _GraphInteger(_GraphControl, _gw.QSpinBox):
    """Edit a depth or size with integer steps."""


class _GraphDecimal(_GraphControl, _gw.QDoubleSpinBox):
    """Edit graph opacity in small fractional steps."""


class GraphPanel(_gw.QWidget):
    """Explore a package's incoming or outgoing dependencies in a native Qt scene."""

    focusRequested = _gc.pyqtSignal(str)

    def __init__(self, parent=None):
        """Create two compact control rows and defer graph layout until this tab is visible."""
        super().__init__(parent)
        self.setObjectName("dependencyPanel")
        self.G, self.root = None, None
        self.canon_to_display = {}
        self.nodes = {}
        self._dirty = True
        self._timer = _gc.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._redraw)
        outer = _gw.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        toolbar = _gw.QFrame()
        toolbar.setObjectName("graphControls")
        controls = _gw.QVBoxLayout(toolbar)
        controls.setContentsMargins(13, 10, 13, 10)
        controls.setSpacing(7)
        top, bottom = _gw.QHBoxLayout(), _gw.QHBoxLayout()
        for line in (top, bottom):
            line.setSpacing(7)
            controls.addLayout(line)
        self.mode = _GraphSelect()
        self.mode.addItem("Dependencies", "deps")
        self.mode.addItem("Dependents", "rdeps")
        self.mode.setToolTip("Explore required packages or packages that require the selected one.")
        self.layoutSel = _GraphSelect()
        self.layoutSel.addItems(["Layered", "Kamada–Kawai", "Spring"])
        self.depth = _GraphInteger()
        self.depth.setRange(-1, 32)
        self.depth.setValue(-1)
        self.depth.setSpecialValueText("All")
        self.depth.setToolTip("Maximum hops from the selected package. All means unlimited depth (−1).")
        self.labelSize = _GraphInteger()
        self.labelSize.setRange(6, 24)
        self.labelSize.setValue(13)
        self.labelSize.setSuffix(" px")
        self.nodeSize = _GraphInteger()
        self.nodeSize.setRange(10, 4000)
        self.nodeSize.setSingleStep(50)
        self.nodeSize.setValue(400)
        self.nodeSize.setToolTip("Change node padding while keeping every label readable.")
        self.nodeAlpha = _GraphDecimal()
        self.nodeAlpha.setRange(0, 1)
        self.nodeAlpha.setDecimals(2)
        self.nodeAlpha.setSingleStep(0.05)
        self.nodeAlpha.setValue(1)
        self.nodeAlpha.setLocale(_gc.QLocale.c())
        self.nodeAlpha.setToolTip("Fill opacity from 0.00 (transparent) to 1.00 (opaque).")
        top.addWidget(self.mode)
        self.mode.setAccessibleName("Relationship")
        for line, name, box in ((top, "Layout", self.layoutSel), (top, "Depth", self.depth),
                                (bottom, "Label", self.labelSize), (bottom, "Node size", self.nodeSize),
                                (bottom, "Opacity", self.nodeAlpha)):
            if line.count():
                line.addSpacing(7)
            line.addWidget(_gw.QLabel(name))
            box.setAccessibleName(name)
            box.setMinimumWidth(71)
            line.addWidget(box)
        self.view = _DependencyView()
        self.view.clicked.connect(self._activate)
        self.zoomText = _gw.QLabel("100%")
        self.zoomText.setAlignment(_gc.Qt.AlignmentFlag.AlignCenter)
        self.zoomText.setFixedWidth(45)
        self.view.zoomChanged.connect(self.zoomText.setText)
        self.fit_button = _gw.QPushButton("Fit graph")
        self.fit_button.clicked.connect(self.view.fit)
        top.addStretch()
        top.addWidget(self.fit_button)
        bottom.addStretch()
        for text, factor, name in (("−", 1 / 1.25, "Zoom out"), ("+", 1.25, "Zoom in")):
            button = _gw.QPushButton(text)
            button.setToolTip(name)
            button.setAccessibleName(name)
            button.setFixedWidth(30)
            button.clicked.connect(lambda checked=False, f=factor: self.view.zoom(f))
            bottom.addWidget(button)
            if factor < 1:
                bottom.addWidget(self.zoomText)
        outer.addWidget(toolbar)
        outer.addWidget(self.view, 1)
        footer = _gw.QFrame()
        footer.setObjectName("graphFooter")
        bar = _gw.QHBoxLayout(footer)
        bar.setContentsMargins(14, 8, 14, 8)
        self.stats = _gw.QLabel("")
        self.help = _gw.QLabel("Click a node to focus   ·   Drag to pan   ·   Scroll to zoom")
        bar.addWidget(self.stats)
        bar.addStretch()
        bar.addWidget(self.help)
        outer.addWidget(footer)
        self.setStyleSheet("""
            #graphControls, #graphFooter {background: white;}
            #graphControls {border-bottom: 1px solid #e1e4eb;}
            #graphFooter {border-top: 1px solid #e1e4eb;}
            #dependencyPanel QLabel {color: #56627a; font-size: 12px; background: transparent; border: none;}
            #graphControls QComboBox, #graphControls QAbstractSpinBox, #graphControls QPushButton {
                min-height: 25px; background: white; color: #2b3549; font-size: 12px;
                border: 1px solid #cfd6e2; border-radius: 6px; padding: 1px 6px;
            }
            #graphControls QComboBox {padding-right: 16px;}
            #graphControls QComboBox::drop-down {border: none; width: 21px;}
            #graphControls QAbstractSpinBox {padding-right: 10px;}
            #graphControls QSpinBox::up-button, #graphControls QDoubleSpinBox::up-button,
            #graphControls QSpinBox::down-button, #graphControls QDoubleSpinBox::down-button {
                border: none; width: 18px; margin-right: 2px;
            }
            #graphControls QPushButton {color: #2058b3; font-weight: 600; padding: 1px 8px;}
            #graphControls QPushButton:hover {background: #ebf4ff; border-color: #8daedc;}
            #graphControls QComboBox:focus, #graphControls QAbstractSpinBox:focus {border-color: #407acb;}
        """)
        for box in (self.mode, self.layoutSel):
            box.currentIndexChanged.connect(self._request)
        for spin in (self.depth, self.labelSize, self.nodeSize):
            spin.valueChanged.connect(self._request)
        self.nodeAlpha.valueChanged.connect(self._opacity)

    def set_dataset(self, graph, canon_to_display):
        """Bind a new directed graph and display names without modifying package metadata."""
        self.G = graph
        self.canon_to_display = dict(canon_to_display)
        self._request()

    def set_focus(self, canonical_name_or_None):
        """Set the center of exploration without notifying the package list recursively."""
        if self.root != canonical_name_or_None:
            self.root = canonical_name_or_None
            self._request()

    def _activate(self, name):
        """Refocus the graph and notify the outer package selector of a user click."""
        self.set_focus(name)
        self.focusRequested.emit(name)

    def _opacity(self, value):
        """Update node fills without recomputing the layout or resetting zoom."""
        for node in self.nodes.values():
            node.alpha = value
            node.update()

    def _request(self):
        """Coalesce rapid option changes and skip work while a different tab is active."""
        self._dirty = True
        if self.isVisible():
            self._timer.start(12)

    def showEvent(self, event):
        """Refresh a stale scene when the graph becomes visible."""
        super().showEvent(event)
        if self._dirty:
            self._timer.start(0)

    def _layered(self, graph, distances, reverse):
        """Order each depth by its parents' positions to keep adjacent branches together."""
        layers = {}
        for name, depth in distances.items():
            layers.setdefault(depth, []).append(name)
        sequence, positions = {}, {}
        x, previous = 0, 0
        for depth in sorted(layers):
            names = layers[depth]
            scores = {}
            for name in names:
                adjacent = graph.successors(name) if reverse else graph.predecessors(name)
                ranks = [sequence[p] for p in adjacent if p in sequence]
                scores[name] = sum(ranks) / max(1, len(ranks))
            names.sort(key=lambda n: (scores[n], n))
            width = max(self.nodes[n].box.width() for n in names)
            pitch = max(self.nodes[n].box.height() for n in names) + 20
            if depth:
                x += (previous + width) / 2 + (145 if len(layers) == 2 else 85)
            for i, name in enumerate(names):
                sequence[name] = (i + 0.5) / len(names)
                positions[name] = (-x if reverse else x, (i - (len(names) - 1) / 2) * pitch)
            previous = width
        return positions

    def _force(self, graph, index):
        """Use the chosen NetworkX algorithm and separate any intersecting labels."""
        undirected = graph.to_undirected(as_view=True)
        points = (nx.kamada_kawai_layout(undirected) if index == 1 else
                  nx.spring_layout(undirected, seed=42, iterations=45))
        pitch = 85 * max(2.2, _gm.sqrt(len(graph)))
        positions = {}
        for name in sorted(graph, key=lambda n: (n != self.root, n)):
            x, y = points[name]
            x, y = float(x) * pitch * 1.26, float(y) * pitch * 0.8
            box = self.nodes[name].box
            while True:
                overlap = False
                for other, (tx, ty) in positions.items():
                    ob = self.nodes[other].box
                    if abs(x - tx) < (box.width() + ob.width()) / 2 + 38 and abs(y - ty) < (box.height() + ob.height()) / 2 + 28:
                        y = ty + (box.height() + ob.height()) / 2 + 29
                        overlap = True
                if not overlap:
                    break
            positions[name] = (x, y)
        return positions

    def _redraw(self):
        """Traverse in the chosen direction and draw induced edges in their original direction."""
        if not self.isVisible():
            return
        self._dirty = False
        scene = self.view.scene()
        self.nodes = {}
        scene.clear()
        self.stats.setText("")
        self.help.setText("Click a node to focus   ·   Drag to pan   ·   Scroll to zoom")
        self.view.area = _gc.QRectF()
        if self.G is None or self.root is None or self.root not in self.G:
            self.view.fit()
            self.view.viewport().update()
            return
        reverse = self.mode.currentData() == "rdeps"
        traversal = self.G.reverse(copy=False) if reverse else self.G
        limit = self.depth.value()
        distances = nx.single_source_shortest_path_length(traversal, self.root, cutoff=None if limit < 0 else limit)
        graph = self.G.subgraph(distances).copy()
        graph.remove_edges_from(list(nx.selfloop_edges(graph)))
        for name, level in distances.items():
            title = str(self.canon_to_display.get(name) or name)
            self.nodes[name] = _PackageNode(name, title, graph.nodes[name], level,
                                            self.labelSize.value(), self.nodeSize.value(), self.nodeAlpha.value())
        index = self.layoutSel.currentIndex()
        if (index == 1 and len(graph) > 160) or (index == 2 and len(graph) > 500):
            self.help.setText("Using the layered layout for this large graph.")
            index = 0
        if index:
            try:
                positions = self._force(graph, index)
            except (ImportError, ValueError, ArithmeticError, RuntimeError):
                self.help.setText("Layout unavailable. Using the layered layout.")
                index = 0
        if not index:
            positions = self._layered(graph, distances, reverse)
        for name, node in self.nodes.items():
            node.setPos(*positions[name])
            scene.addItem(node)
        conflicts = 0
        for a, b, attrs in graph.edges(data=True):
            link = _RequirementLink(self.nodes[a], self.nodes[b], attrs, not index, graph.has_edge(b, a))
            scene.addItem(link)
            conflicts += int(link.conflict)
        size, edges = len(graph), graph.number_of_edges()
        text = f"{size} package{'s' if size != 1 else ''}   ·   {edges} link{'s' if edges != 1 else ''}"
        if conflicts:
            text += f"   ·   {conflicts} conflict{'s' if conflicts != 1 else ''}"
        self.stats.setText(text)
        self.stats.setToolTip("A → B means A requires B. Dashed red links indicate conflicts.")
        self.view.area = scene.itemsBoundingRect()
        scene.setSceneRect(self.view.area.adjusted(-8192, -8192, 8192, 8192))
        self.view.fit()
        self.view.viewport().update()


class InstalledTableModel(QAbstractTableModel):
    """Expose installed packages without constructing thousands of cell widgets."""

    def __init__(self, parent=None):
        """Start with an empty table until the target interpreter has been inspected."""
        super().__init__(parent)
        self.rows = []
        self.issues = {}

    def rowCount(self, parent=None):
        """Return the number of installed distributions at the model root."""
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def columnCount(self, parent=None):
        """Provide the distribution name and installed version columns."""
        return 0 if parent is not None and parent.isValid() else 2

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        """Left-align package headers and supply English text for the two columns."""
        if orientation == Qt.Orientation.Horizontal:
            if role == Qt.ItemDataRole.DisplayRole:
                return ("Package", "Version")[section]
            if role == Qt.ItemDataRole.TextAlignmentRole:
                return LEFT

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        """Return a display label, source tooltip or warning color for the given row."""
        if not index.isValid():
            return None
        row = self.rows[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return row.version if index.column() else row.name
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{row.name}  {row.version}\n{row.origin or 'Registry'}\n" + self.issues.get(row.key, "")
        if role == Qt.ItemDataRole.ForegroundRole:
            return QColor("#a84636" if row.key in self.issues else "#637086" if index.column() else INK)
        return None

    def reset_rows(self, scan):
        """Replace the inventory and annotate missing or unsatisfied direct requirements."""
        self.beginResetModel()
        self.rows = list(scan.packages.values()) if scan else []
        self.issues = {}
        if scan:
            for name in scan.packages:
                issues = []
                for dep, edge in scan.graph[name].items():
                    if dep not in scan.packages or edge["conflict"]:
                        issues.append(f"Check {scan.labels[dep]} {edge['requirement']}")
                if issues:
                    self.issues[name] = "\n".join(issues)
        self.endResetModel()


class PackageProxy(QSortFilterProxyModel):
    """Provide case-insensitive name filters and semantic version sorting."""

    def __init__(self, parent=None):
        """Configure dynamic sorting while keeping package identities in the source table."""
        super().__init__(parent)
        self.only_issues = False
        self.term = ""

    def apply(self, text, issues):
        """Combine the name filter with an optional dependency warning filter."""
        self.term = re.sub(r"[-_.]+", "-", text.strip().casefold())
        self.only_issues = issues
        self.invalidateFilter()

    def filterAcceptsRow(self, row, parent):
        """Match variations in case, hyphens, underscores and dots in a package name."""
        model = self.sourceModel()
        name = model.rows[row].key
        return self.term in name and (not self.only_issues or name in model.issues)

    def lessThan(self, left, right):
        """Order version strings by PEP 440 and use the original row for stable ties."""
        a, b = left.data(), right.data()
        if left.column() == 1:
            va, vb = as_version(a), as_version(b)
            if va is not None and vb is not None:
                return (va, left.row()) < (vb, right.row())
            if (va is None) != (vb is None):
                return va is None
        return (a.casefold(), left.row()) < (b.casefold(), right.row())


def table_style(table):
    """Use consistent, single-row navigation for inventory and release tables."""
    table.setFrameShape(QFrame.Shape.NoFrame)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    table.setWordWrap(False)
    table.setShowGrid(False)
    table.setMouseTracking(True)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(38)
    header = table.horizontalHeader()
    header.setFont(font(12, True))
    header.setHighlightSections(False)
    header.setDefaultAlignment(LEFT)
    header.setMinimumSectionSize(66)
    header.setFixedHeight(34)


class ReviewDialog(QDialog):
    """Make the target and every proposed package version explicit before installation."""

    def __init__(self, scan, selected, plan, parent):
        """Show the full plan, with a conservative default button for downgrades too."""
        super().__init__(parent)
        self.setWindowTitle("Review version change")
        self.resize(730, 415)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 20, 20, 18)
        outer.setSpacing(12)
        old = as_version(selected.package.version)
        verb = "Downgrade" if old is not None and old > selected.release.version else "Install"
        outer.addWidget(label(f"{verb} {selected.package.name} {selected.release.tag}?", 18, True))
        context = label(f"{scan.manager}    ·    {scan.target.python}", 12, name="muted")
        context.setWordWrap(True)
        outer.addWidget(context)
        listing = QPlainTextEdit()
        listing.setObjectName("review")
        listing.setFont(font(13, mono=True))
        listing.setReadOnly(True)
        listing.setPlainText("\n".join(plan.lines(scan)) + "\n\n" + command_text(plan.command))
        outer.addWidget(listing, 1)
        text = ("This will update uv.lock and sync .venv. The constraints in pyproject.toml will stay in place."
                if scan.manager == PROJECT else "This changes packages in the selected Python environment.")
        notice = label(text + " Review the dependency changes before continuing.", 13)
        notice.setWordWrap(True)
        outer.addWidget(notice)
        buttons = horizontal()
        buttons.addStretch()
        cancel = button("Cancel", self.reject)
        cancel.setDefault(True)
        accept = button(verb, self.accept, "main")
        accept.setAutoDefault(False)
        buttons.addWidget(cancel)
        buttons.addWidget(accept)
        outer.addLayout(buttons)
        cancel.setFocus()


class ShortLabel(QLabel):
    """Display one elided line with the full path or description available on hover."""

    def __init__(self, px=13, bold=False, name="muted", middle=False):
        """Reserve height independently of the content width."""
        super().__init__()
        self.setObjectName(name)
        self.setFont(font(px, bold))
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(self.fontMetrics().height() + 3)
        self.mode = Qt.TextElideMode.ElideMiddle if middle else Qt.TextElideMode.ElideRight
        self.full = ""

    def display(self, text):
        """Keep the complete, unformatted string and render the visible portion."""
        self.full = " ".join(text.splitlines())
        self.setToolTip(self.full)
        self.setText(self.fontMetrics().elidedText(self.full, self.mode, self.width()))

    def resizeEvent(self, event):
        """Recompute elision whenever the user drags a splitter or resizes the window."""
        super().resizeEvent(event)
        self.display(self.full)


class MainWindow(QMainWindow):
    """Coordinate the selected environment, package, release, graph and installation jobs."""

    def __init__(self, target=None, preference=AUTO, *, read_only=False, offline=False, auto_start=True):
        """Create the interface and defer the first inspection until the event loop starts."""
        super().__init__()
        self.target = target or initial_target()
        self.offline = offline
        self.read_only = read_only or offline
        self.scan = self.job = self.package = None
        self.pending_key = None
        self.closing = False
        self.generation = 0
        self.catalog = None
        self.shown = []
        self.lookups = set()
        self.cache = OrderedDict()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.lookup)
        self.setWindowTitle("Pip Version Manager 2.0")
        self.setWindowIcon(glyph("box"))
        self.resize(1260, 844)
        self.setMinimumSize(990, 635)
        page = QWidget()
        page.setObjectName("page")
        self.setCentralWidget(page)
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.build_toolbar(preference))
        self.progress = QProgressBar()
        self.progress.setFixedHeight(3)
        self.progress.setTextVisible(False)
        column.addWidget(self.progress)
        center = QWidget()
        body = QVBoxLayout(center)
        body.setContentsMargins(17, 13, 17, 16)
        column.addWidget(center, 1)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setHandleWidth(12)
        self.splitter.setChildrenCollapsible(False)
        body.addWidget(self.splitter)
        self.panes = QSplitter()
        self.panes.setHandleWidth(13)
        self.panes.setChildrenCollapsible(False)
        self.panes.addWidget(self.build_packages())
        self.panes.addWidget(self.build_inspector())
        self.panes.setSizes([315, 900])
        self.panes.setStretchFactor(1, 1)
        self.splitter.addWidget(self.panes)
        self.splitter.addWidget(self.build_log())
        self.splitter.setSizes([610, 127])
        self.splitter.setStretchFactor(0, 1)
        self.set_package(None)
        self.show_target()
        self.status.setText("Ready")
        QShortcut(QKeySequence("F5"), self, activated=self.refresh)
        QShortcut(QKeySequence("Ctrl+F"), self, activated=self.search.setFocus)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.choose)
        if auto_start:
            QTimer.singleShot(0, self.refresh)

    def build_toolbar(self, preference):
        """Show the active scope, interpreter, resolved manager and environment actions."""
        bar = QFrame()
        bar.setObjectName("bar")
        line = horizontal(bar, (20, 13, 18, 13), 12)
        logo = QLabel()
        logo.setPixmap(glyph("box").pixmap(42, 42))
        line.addWidget(logo)
        title = QVBoxLayout()
        title.setSpacing(1)
        title.addWidget(label("Pip Version Manager", 19, True))
        title.addWidget(label("Version 2.0", 12, name="muted"))
        line.addLayout(title)
        line.addSpacing(7)
        rule = QFrame()
        rule.setObjectName("rule")
        rule.setFixedSize(1, 38)
        line.addWidget(rule)
        line.addSpacing(5)
        context = QVBoxLayout()
        context.setSpacing(3)
        self.scope = ShortLabel(14, True, "")
        self.path = ShortLabel(12, middle=True)
        context.addWidget(self.scope)
        context.addWidget(self.path)
        line.addLayout(context, 1)
        self.backend = label("", 13, True, "badge")
        line.addWidget(self.backend)
        self.manager = _GraphSelect()
        self.manager.setObjectName("manager")
        self.manager.addItems([AUTO, PIP, UV])
        self.manager.setCurrentText(preference)
        self.manager.setFixedWidth(106)
        self.manager.setToolTip("Package manager for standalone virtual environments")
        self.manager.currentTextChanged.connect(self.refresh)
        line.addWidget(self.manager)
        self.open_btn = button("Open folder…", self.choose)
        self.open_btn.setToolTip("Open a trusted environment or uv project (Ctrl+O)")
        line.addWidget(self.open_btn)
        self.refresh_btn = button("Refresh", self.refresh, "main", glyph("refresh", "white"))
        self.refresh_btn.setToolTip("Refresh the installed package list (F5)")
        line.addWidget(self.refresh_btn)
        self.stop_btn = button("Cancel", self.stop, "stop")
        self.stop_btn.hide()
        line.addWidget(self.stop_btn)
        return bar

    def build_packages(self):
        """Build the filtered, sortable inventory and a toggle for broken dependencies."""
        pane = QFrame()
        pane.setObjectName("panel")
        pane.setMinimumWidth(244)
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(1, 1, 1, 8)
        layout.setSpacing(0)
        head = horizontal(margins=(15, 14, 13, 10), gap=8)
        head.addWidget(label("Installed", 17, True))
        self.total = label("0", 12, True, "chip")
        head.addWidget(self.total)
        head.addStretch()
        self.issues = QCheckBox("Issues")
        self.issues.setToolTip("Show packages with missing or incompatible dependencies")
        self.issues.toggled.connect(self.filter_packages)
        head.addWidget(self.issues)
        layout.addLayout(head)
        search_row = horizontal(margins=(13, 1, 13, 13))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a package   ·   Ctrl+F")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter_packages)
        search_row.addWidget(self.search)
        layout.addLayout(search_row)
        self.model = InstalledTableModel(self)
        self.proxy = PackageProxy(self)
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        table_style(self.table)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1, 115)
        self.table.selectionModel().selectionChanged.connect(self.package_changed)
        layout.addWidget(self.table, 1)
        return pane

    def build_inspector(self):
        """Keep release history, graph exploration and metadata tied to one package."""
        panel = QFrame()
        panel.setObjectName("panel")
        body = QVBoxLayout(panel)
        body.setContentsMargins(1, 1, 1, 7)
        body.setSpacing(0)
        head = horizontal(margins=(18, 14, 18, 3))
        self.heading = label("", 22, True)
        self.heading.setMaximumWidth(360)
        self.version = label("", 13, True, "badge")
        self.counts = ShortLabel(12)
        self.counts.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(self.heading)
        head.addWidget(self.version)
        head.addWidget(self.counts, 1)
        body.addLayout(head)
        self.summary = ShortLabel()
        row = horizontal(margins=(19, 2, 19, 5))
        row.addWidget(self.summary)
        body.addLayout(row)
        self.pages = QStackedWidget()
        self.graph = GraphPanel()
        self.graph.focusRequested.connect(self.node_selected)
        self.details = QPlainTextEdit()
        self.details.setObjectName("details")
        self.details.setReadOnly(True)
        self.details.setFont(font(13, mono=True))
        self.pages.addWidget(self.build_versions())
        self.pages.addWidget(self.graph)
        self.pages.addWidget(self.details)
        tabs = horizontal(margins=(11, 0, 11, 0), gap=12)
        self.tabs = []
        for i, text in enumerate(("Versions", "Dependency graph", "Details")):
            tab = button(text, lambda checked=False, page=i: self.change_tab(page), "tab")
            tab.setCheckable(True)
            self.tabs.append(tab)
            tabs.addWidget(tab)
        tabs.addStretch()
        self.tabs[0].setChecked(True)
        body.addLayout(tabs)
        line = QFrame()
        line.setObjectName("rule")
        line.setFixedHeight(1)
        body.addWidget(line)
        body.addWidget(self.pages, 1)
        return panel

    def build_versions(self):
        """Offer filtered PyPI history, explicit release status and a review action."""
        panel = QWidget()
        column = QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        controls = horizontal(margins=(18, 9, 13, 9), gap=21)
        self.pre = QCheckBox("Include pre-releases")
        self.yanked = QCheckBox("Include yanked")
        for box in (self.pre, self.yanked):
            box.toggled.connect(self.populate_versions)
            controls.addWidget(box)
        controls.addStretch()
        self.reload = button("Refresh PyPI", self.reload_catalog, "flat", glyph("refresh", ACCENT))
        controls.addWidget(self.reload)
        column.addLayout(controls)
        self.history = QTableWidget(0, 4)
        self.history.setObjectName("releases")
        self.history.setHorizontalHeaderLabels(["Version", "Released", "Requires Python", "Status"])
        table_style(self.history)
        for i, size in enumerate((140, 130, 168)):
            self.history.setColumnWidth(i, size)
        self.history.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.history.itemSelectionChanged.connect(self.update_action)
        column.addWidget(self.history, 1)
        self.empty = label("", 14, name="muted")
        self.empty.setMargin(20)
        self.empty.setAlignment(CENTER)
        self.empty.setWordWrap(True)
        self.empty.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        column.addWidget(self.empty, 1)
        footer = horizontal(margins=(18, 12, 16, 6))
        self.hint = ShortLabel(13, name="hint")
        self.install = button("Review change…", self.preview, "main")
        footer.addWidget(self.hint, 1)
        footer.addWidget(self.install)
        column.addLayout(footer)
        return panel

    def show_target(self):
        """Distinguish a project, virtual environment and read-only launch at a glance."""
        target = self.target
        scope = target.title
        if self.scan:
            scope += "   ·   Python " + self.scan.python
        if self.offline:
            scope += "   ·   Offline"
        elif self.read_only or (self.scan and self.scan.warning):
            scope += "   ·   Read-only"
        self.scope.display(scope)
        self.path.display(str(target.python if target.kind == "user" else target.root))
        self.backend.setText(self.scan.manager if self.scan else "")
        self.backend.setVisible(bool(self.scan))
        self.manager.setVisible(target.kind == "venv")

    def choose(self):
        """Open a trusted virtual environment or project, preserving the old target on error."""
        if self.job or self.closing:
            return
        path = QFileDialog.getExistingDirectory(
            self, "Open a trusted virtual environment or uv project", str(Path.cwd()),
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontUseNativeDialog)
        if path:
            try:
                self.target = target_at(Path(path))
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Cannot open environment", str(exc))
                return
            self.search.clear()
            self.issues.setChecked(False)
            self.refresh()

    def refresh(self):
        """Discard all target-specific state and schedule a fresh local inspection."""
        if self.job or self.closing:
            return
        self.generation += 1
        self.pending_key = self.package.key if self.package and self.scan.target == self.target else None
        self.scan = None
        self.cache.clear()
        self.model.reset_rows(None)
        self.graph.set_dataset(None, {})
        self.set_package(None)
        self.filter_packages()
        self.show_target()
        if self.target.kind == "choose":
            self.write("Open a trusted virtual environment or a project containing uv.lock.")
            self.status.setText("Waiting for a folder")
            return
        self.write(f"Inspecting {self.target.root}", "cmd")
        self.start(Job(self.target, self.manager.currentText()))

    def filter_packages(self):
        """Keep counts and selection in sync when filtering the installed packages."""
        self.proxy.apply(self.search.text(), self.issues.isChecked())
        total, count = self.model.rowCount(), self.proxy.rowCount()
        self.total.setText(str(total) if total == count else f"{count} / {total}")
        self.issues.setText(f"Issues ({len(self.model.issues)})")
        self.package_changed()

    def package_changed(self):
        """Resolve a proxy selection back to the installed row, including after a sort."""
        indices = self.table.selectionModel().selectedRows()
        row = None
        if indices and self.scan:
            row = self.model.rows[self.proxy.mapToSource(indices[0]).row()]
        if row != self.package:
            self.set_package(row)

    def node_selected(self, key):
        """Select a graph node in the inventory, clearing filters only when necessary."""
        if not self.scan:
            return
        if key not in self.scan.packages:
            self.graph.set_focus(self.package.key if self.package else None)
            self.write(f"{self.scan.labels.get(key, key)} is missing from this environment.", "warn")
            return
        source = self.model.index(self.model.rows.index(self.scan.packages[key]), 0)
        if not self.proxy.mapFromSource(source).isValid():
            self.search.clear()
            self.issues.setChecked(False)
        index = self.proxy.mapFromSource(source)
        self.table.selectRow(index.row())
        self.table.scrollTo(index, QAbstractItemView.ScrollHint.EnsureVisible)

    def set_package(self, row):
        """Clear old remote results before updating all panels with the selected package."""
        self.timer.stop()
        self.package = row
        self.catalog = None
        self.graph.set_focus(row.key if row else None)
        self.version.setVisible(bool(row))
        self.details.clear()
        self.heading.setText(row.name if row else "Select a package")
        self.heading.setToolTip(row.name if row else "")
        self.version.setText("Installed   " + row.version if row else "")
        if row:
            graph, key = self.scan.graph, row.key
            self.counts.display(f"Requires {graph.out_degree(key)}    ·    Used by {graph.in_degree(key)}")
            self.summary.display(row.info.get("Summary") or f"Installed via {row.origin or 'package index'}")
            self.details.setPlainText(self.metadata(row))
        else:
            self.counts.display("")
            self.summary.display("Explore installed dependencies or compare releases on PyPI.")
        self.prepare_lookup()

    def metadata(self, row):
        """Present installed metadata, resolved edges and the original marker expressions."""
        info, scan, key = row.info, self.scan, row.key
        lines = [row.name + "  " + row.version, "", info.get("Summary", ""),
                 "", "Source     " + (row.origin or "Package index"),
                 "Python     " + (info.get("Requires-Python") or "Unspecified"),
                 "Homepage   " + (info.get("Home-page") or DASH),
                 "Author     " + (info.get("Author") or info.get("Author-email") or DASH),
                 "License    " + (info.get("License-Expression") or info.get("License") or DASH)]
        graph = scan.graph
        for title, reverse in (("Dependencies", False), ("Used by", True)):
            others = sorted(graph.predecessors(key) if reverse else graph.successors(key))
            lines.extend(["", f"{title} ({len(others)})"])
            for other in others:
                edge = graph[other][key] if reverse else graph[key][other]
                state = graph.nodes[other]["version"] or "missing"
                issue = "  [conflict]" if edge["conflict"] else ""
                lines.append(f"  {scan.labels[other]} {state}    {edge['requirement']}{issue}")
        lines += ["", "Declared requirements (including optional extras)", *row.requires,
                  "", "The graph evaluates base requirements for this Python without optional extras."]
        return "\n".join(lines)

    def change_tab(self, index):
        """Show one inspector view and defer network requests until Versions is visible."""
        for i, tab in enumerate(self.tabs):
            tab.setChecked(i == index)
        self.pages.setCurrentIndex(index)
        if index:
            self.timer.stop()
        elif self.catalog is None:
            self.prepare_lookup()

    def local_reason(self):
        """Explain why no public lookup is appropriate for the current selection."""
        if self.target.kind == "choose":
            return "Open a folder containing a virtual environment or a uv project."
        if not self.package:
            if self.scan and not self.scan.packages:
                return "This environment has no installed packages."
            return "Choose an installed package on the left to view its releases."
        if self.offline:
            return "Offline mode. The dependency graph and package details are available locally."
        if self.package.origin in ("Editable", "Local", "Direct URL", "VCS", "Duplicate"):
            return f"{self.package.origin} installation. Use the original source to manage this package."
        return ""

    def prepare_lookup(self):
        """Use cached data immediately or debounce keyboard navigation through the table."""
        reason = self.local_reason()
        self.empty.setText(reason or "Checking PyPI…")
        self.reload.setEnabled(not reason)
        if not reason and self.pages.currentIndex() == 0:
            self.catalog = self.cache.get(self.package.key)
            if self.catalog is None:
                self.timer.start(160)
        self.populate_versions()

    def reload_catalog(self):
        """Invalidate just this package's release history before explicitly retrying."""
        if not self.local_reason():
            self.cache.pop(self.package.key, None)
            self.catalog = None
            self.prepare_lookup()

    def lookup(self):
        """Limit PyPI concurrency and retain worker objects until their finished signals."""
        if self.closing or self.local_reason() or self.pages.currentIndex() or self.catalog is not None:
            return
        key = self.package.key
        if any(t.key == key and t.generation == self.generation for t in self.lookups):
            return
        if len(self.lookups) >= 2:
            self.timer.start(200)
            return
        task = ReleaseJob(key, self.scan.python, self.generation)
        self.lookups.add(task)
        task.finished.connect(self.lookup_done)
        self.reload.setEnabled(False)
        self.write(f"Looking up {self.package.name} on PyPI…")
        task.start()

    def lookup_done(self):
        """Ignore stale lookups after a target change and never replace another row's history."""
        task = self.sender()
        self.lookups.discard(task)
        task.deleteLater()
        if self.closing:
            self.finish_close()
            return
        if task.generation != self.generation:
            return
        if not task.error:
            self.cache[task.key] = task.releases
            if len(self.cache) > 64:
                self.cache.popitem(last=False)
        if not self.package or self.package.key != task.key:
            return
        self.reload.setEnabled(True)
        if task.error:
            self.empty.setText(task.error + "\nUse Refresh PyPI to try again.")
            self.write(task.error, "warn")
        else:
            self.catalog = task.releases
            self.write(f"{self.package.name}    ·    {len(task.releases)} releases found.", "ok")
            self.populate_versions()

    def selected_release(self):
        """Return the exact record behind the selected history row, if any."""
        rows = self.history.selectionModel().selectedRows()
        return self.shown[rows[0].row()] if rows and rows[0].row() < len(self.shown) else None

    def populate_versions(self):
        """Filter the full catalog and identify the newest Python-compatible stable release."""
        previous = self.selected_release()
        self.history.blockSignals(True)
        self.history.setUpdatesEnabled(False)
        self.history.setRowCount(0)
        self.shown = [r for r in self.catalog or ()
                      if (self.pre.isChecked() or not r.version.is_prerelease)
                      and (self.yanked.isChecked() or not r.yanked)]
        self.history.setVisible(bool(self.shown))
        self.empty.setVisible(not self.shown)
        if self.catalog is not None and not self.shown:
            self.empty.setText("No matching releases. Try including pre-releases or yanked versions."
                               if self.catalog else "PyPI has no downloadable releases for this package.")
        self.history.setRowCount(len(self.shown))
        latest = next((r for r in self.shown if r.available and not r.version.is_prerelease), None)
        installed = as_version(self.package.version) if self.package else None
        for i, release in enumerate(self.shown):
            problems = self.scan.conflicts(self.package.key, release.version) if release.available else ()
            flags = []
            if release.version == installed:
                flags.append("Installed")
            if release.yanked:
                flags.append("Yanked")
            elif not release.compatible:
                flags.append("Incompatible Python")
            elif problems:
                flags.append("Conflict")
            elif release is latest:
                flags.append("Latest stable")
            elif release.version.is_prerelease:
                flags.append("Pre-release")
            color = ("#ac4231" if problems or not release.available else "#177455" if release.version == installed
                     else ACCENT if release is latest else "#6b778a")
            for col, value in enumerate((release.tag, release.date, release.python, "  ·  ".join(flags))):
                item = QTableWidgetItem(value)
                item.setToolTip("\n".join(x for x in (value, release.reason, *problems) if x))
                if col == 3:
                    item.setForeground(QColor(color))
                    item.setFont(font(12, True))
                elif col == 0:
                    item.setFont(font(13, True, True))
                self.history.setItem(i, col, item)
        if self.shown:
            preferred = previous if previous in self.shown else latest or self.shown[0]
            self.history.selectRow(self.shown.index(preferred))
        self.history.setUpdatesEnabled(True)
        self.history.blockSignals(False)
        self.update_action()

    def update_action(self):
        """Explain blocked releases and distinguish upgrades from deliberate downgrades."""
        release = self.selected_release()
        enabled = False
        verb = "Review change…"
        if not self.package:
            message = "Select a package to get started."
        elif not release:
            message = "Select a release to review a version change."
        else:
            current = as_version(self.package.version)
            conflicts = self.scan.conflicts(self.package.key, release.version)
            if release.yanked:
                message = "Yanked. " + (release.reason or "This release has been withdrawn.")
            elif not release.compatible:
                message = f"Requires Python {release.python}. This environment uses {self.scan.python}."
            elif self.package.origin:
                message = self.package.origin + " installation. This package is read-only."
            elif self.read_only:
                message = "This session is read-only."
            elif self.scan.warning:
                message = self.scan.warning
            elif release.version == current:
                message = "This version is already installed."
            elif conflicts and self.scan.manager != PROJECT:
                message = "Conflict: " + " / ".join(conflicts)
            else:
                if current is not None:
                    verb = "Review downgrade…" if current > release.version else "Review upgrade…"
                message = ("Check project constraints: " + " / ".join(conflicts) if conflicts else
                           f"{self.package.name}    {self.package.version}  →  {release.tag}    ·    {self.scan.manager}")
                enabled = True
        self.hint.display(message)
        self.hint.setStyleSheet("color:#a24631" if release and not enabled and
                                (not release.available or "Conflict" in message) else "")
        self.install.setEnabled(enabled and not self.job and not self.closing)
        self.install.setText(verb)

    def preview(self):
        """Freeze the chosen version and resolve the change before requesting consent."""
        if not self.install.isEnabled() or self.read_only or self.job:
            return
        selected = Selection(self.package, self.selected_release())
        self.start(Job(self.target, mode="preview", scan=self.scan, selected=selected))

    def set_busy(self, mode=None):
        """Lock target and version controls during work and allow cancellation before writes."""
        self.open_btn.setEnabled(not mode)
        self.manager.setEnabled(not mode)
        self.panes.setEnabled(not mode)
        self.progress.setRange(0, 0 if mode else 1)
        self.progress.setValue(0)
        self.refresh_btn.setVisible(not mode or mode == "apply")
        self.refresh_btn.setEnabled(not mode)
        self.stop_btn.setVisible(mode in ("scan", "preview"))
        self.stop_btn.setEnabled(True)
        self.update_action()

    def start(self, job):
        """Connect one immutable operation to the GUI and run it on a worker thread."""
        self.job = job
        self.set_busy(job.mode)
        self.status.setText({"scan": "Reading installed packages…", "preview": "Preparing preview…",
                             "apply": "Rechecking the plan…"}[job.mode])
        job.log.connect(self.write)
        job.phase.connect(self.status.setText)
        job.finished.connect(self.job_done)
        job.start()

    def stop(self):
        """Cancel scanning or resolution without interrupting an active installation."""
        if self.job and self.job.mode != "apply":
            self.stop_btn.setEnabled(False)
            self.status.setText("Cancelling…")
            self.job.requestInterruption()

    def show_scan(self, scan):
        """Publish a completed inventory and restore the package selected before a refresh."""
        self.scan = scan
        self.show_target()
        self.graph.set_dataset(scan.graph, scan.labels)
        self.model.reset_rows(scan)
        self.filter_packages()
        if self.pending_key in scan.packages:
            self.node_selected(self.pending_key)
        else:
            self.set_package(None)
        self.pending_key = None
        self.write(f"Python {scan.python}    ·    {scan.manager}    ·    {len(scan.packages)} packages"
                   f"    ·    {scan.graph.number_of_edges()} dependencies", "ok")
        if scan.warning:
            self.write(scan.warning, "warn")
        self.status.setText("Read-only" if self.read_only or scan.warning else "Ready")

    def job_done(self):
        """Present a review only for a successful preview and refresh after attempted writes."""
        job = self.job
        self.job = None
        job.deleteLater()
        if self.closing:
            self.finish_close()
            return
        if job.cancelled or (job.isInterruptionRequested() and job.mode != "apply"):
            self.status.setText("Cancelled")
            self.write("Operation cancelled.", "warn")
        elif job.error:
            self.status.setText("Operation failed    ·    See log")
            if job.mode == "scan":
                self.empty.setText(job.error + "\nChoose another folder or refresh to retry.")
            elif job.mode == "preview":
                self.hint.display(job.error)
            elif job.writing:
                self.write("The change could not be verified. Inspecting the environment again.", "warn")
        elif job.mode == "scan":
            self.show_scan(job.scan)
        elif job.mode == "preview":
            self.status.setText("Review the proposed changes")
            dialog = ReviewDialog(job.scan, job.selected, job.plan, self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.start(Job(job.target, mode="apply", scan=job.scan, selected=job.selected, plan=job.plan))
                return
            self.status.setText("Ready")
            self.write("Review cancelled. No changes made.")
        self.set_busy()
        if job.mode == "apply" and job.writing:
            self.refresh()
        elif job.error and job.mode != "scan":
            self.hint.display(job.error)

    def finish_close(self):
        """Retry a deferred close only after the last background worker has stopped."""
        if not self.job and not self.lookups:
            QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        """Let the package manager finish writing before destroying any of its threads."""
        self.timer.stop()
        if not self.job and not self.lookups:
            event.accept()
            return
        event.ignore()
        self.closing = True
        self.stop()
        self.setEnabled(False)
        self.status.setText("Finishing background work before closing…")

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


def make_app():
    """Set a consistent English desktop theme, including Qt's standard controls."""
    QLocale.setDefault(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("Pip Version Manager")
    app.setApplicationVersion("2.0")
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())
    app.setFont(font(13))
    app.setStyleSheet(STYLE)
    return app


def main():
    """Parse an optional trusted target and launch the single-file desktop application."""
    parser = argparse.ArgumentParser(description="Explore installed dependencies and review Python package versions.")
    parser.add_argument("path", type=Path, nargs="?", help="Trusted virtual environment or uv project folder")
    parser.add_argument("--backend", choices=["auto", "pip", "uv"], default="auto",
                        help="Manager for standalone environments. Locked projects use uv sync.")
    parser.add_argument("--read-only", action="store_true", help="Allow PyPI lookups but disable installation")
    parser.add_argument("--offline", action="store_true", help="Use local metadata only and disable installation")
    args = parser.parse_args()
    try:
        target = target_at(args.path) if args.path else initial_target()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    app = make_app()
    preference = {"auto": AUTO, "pip": PIP, "uv": UV}[args.backend]
    window = MainWindow(target, preference, offline=args.offline, read_only=args.read_only)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
