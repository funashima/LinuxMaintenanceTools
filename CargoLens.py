#!/usr/bin/env python3
"""CargoLens — Select and update tools installed with cargo install.

At startup and on F5, fetch the stable Rust manifest in parallel with the
crate scan. The installed stable toolchain can differ from the active rustc.
Checking does not run rustup update or change the selected toolchain.

Python 3.10+ / PyQt6 / Cargo / cargo-update
On Python 3.10, install tomli if you set [install].root.
    python3 -m pip install PyQt6
    cargo install cargo-update
    python3 CargoLens_1_2.py
    # To start with the stable toolchain explicitly
    rustup run stable python3 CargoLens_1_2.py

Update Rust asks for confirmation before running rustup update stable --no-self-update.
Use stable applies only to this session. CargoLens never runs rustup default.
If stable is already installed, select Use stable to switch to it.
Let Rust updates finish to avoid damaging the installation.

CargoLens compares each crates.io target's declared rust-version with rustc.
cargo info checks the cache first and downloads missing crates as needed.
This check excludes dependency requirements and per-crate build settings.
For custom toolchains or prebuilt binaries, clear Check Rust requirements.

A single-file desktop app based on PipLens.
Press F5 to refresh. Click a row or press Space to toggle it.
CargoLens uses cargo-install-update. Crate updates never run cargo update
or rustup update. Git checks are optional. Local paths and pinned Git refs
are read-only. Stopping leaves completed updates in place.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path

try:
    from PyQt6.QtCore import (
        QLocale,
        QPointF,
        QRectF,
        Qt,
        QThread,
        QTimer,
        QUrl,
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
    from PyQt6.QtNetwork import (
        QNetworkAccessManager,
        QNetworkReply,
        QNetworkRequest,
        QSslCertificate,
    )
    from PyQt6.QtWidgets import (
        QAbstractItemView,
        QApplication,
        QCheckBox,
        QFrame,
        QHBoxLayout,
        QHeaderView,
        QLabel,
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
    raise SystemExit(f"{exc}\nPlease install PyQt6.\n{sys.executable} -m pip install PyQt6") from None


# ---------- Parse Cargo output. Keep command arguments separate from display text. ----------
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
NAME = r"[a-zA-Z0-9_][a-zA-Z0-9_-]*"
INSTALLED = re.compile(rf"^({NAME}) v(\S+?)(?: \((.*)\))?:$")
HEADER = re.compile(r"^Package\s+Installed\s+Latest\s+Needs\s+update$", re.IGNORECASE)
ENTRY = re.compile(rf"^({NAME})\s+(\S+)\s+(.+?)\s+(Yes|No)$", re.IGNORECASE)
HASH = re.compile(r"[a-fA-F0-9]{7,64}")
VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:-([a-zA-Z0-9.-]+))?(?:\+[a-zA-Z0-9.-]+)?")
CHANGES = ("Major", "Minor", "Patch", "Pre", "Build", "Git")
UNKNOWN = "Unknown"
DASH = "—"


def version_key(text: str):
    """Return a sortable SemVer key without build metadata, or None on a format mismatch."""
    m = VERSION.fullmatch(text)
    if not m:
        return None
    pre = m[4]
    suffix = tuple((0, int(x)) if x.isdigit() else (1, x)
                   for x in pre.split(".")) if pre else ()
    return int(m[1]), int(m[2]), int(m[3]), pre is None, suffix


def bump(old: str, new: str) -> str:
    """Classify a version change for the table and hold any apparent downgrade."""
    a, b = version_key(old), version_key(new)
    if a is None or b is None:
        return UNKNOWN
    if a == b:
        return "Up to date" if old == new else "Build"
    if a > b:
        return "Held"
    for i, label in enumerate(("Major", "Minor", "Patch")):
        if a[i] != b[i]:
            return label
    return "Pre"


@dataclass(frozen=True)
class Install:
    """A package entry from Cargo's inventory, including its optional source location."""

    name: str
    version: str
    location: str = ""

    @property
    def commit(self):
        """The lowercase Git revision from the location, or an empty string."""
        m = re.search(r"#([a-fA-F0-9]{7,64})$", self.location)
        return m[1].lower() if m else ""

    @property
    def source(self):
        """The origin category used to choose the appropriate update rules."""
        if self.commit:
            return "Git"
        if not self.location:
            return "crates.io"
        if self.location.startswith(("registry ", "registry+", "sparse+", "https://", "http://")):
            return "Registry"
        return "Local"


@dataclass(frozen=True)
class Crate:
    """An installed crate paired with its proposed target and the reason for its status."""

    install: Install
    current: str
    target: str
    kind: str
    note: str = ""

    @property
    def name(self):
        """The installed name used to match rows and command arguments."""
        return self.install.name

    @property
    def eligible(self):
        """Whether this change can be selected for an update."""
        return self.kind in CHANGES

    @property
    def held(self):
        """Whether the target is on hold because it requires a newer Rust compiler."""
        return self.kind.startswith("Rust ≥ ")

    @property
    def git(self):
        """Whether this row tracks a Git commit instead of a registry version."""
        return self.install.source == "Git"

    def command(self, locked=False):
        """Build cargo-install-update arguments for this one eligible crate.

        Reject unavailable rows and invalid names with ValueError. Registry
        targets set an upper bound. Git installs follow the branch head, so
        the worker verifies the actual commit after installation.
        """
        if not self.eligible or not re.fullmatch(NAME, self.name):
            raise ValueError("This crate is unavailable for update.")
        # name:version caps the version in cargo-update. Never pass -a.
        args = ["install-update"]
        if locked:
            args.append("--locked")
        if self.git:
            args.extend(["--git", self.name])
        else:
            args.append(f"{self.name}:{self.target}")
        return args


def read_installs(output: str) -> list[Install]:
    """Parse cargo install --list, skipping the executable names beneath each crate.

    Raise ValueError for unknown top-level lines to avoid a partial inventory.
    """
    result = []
    for line in ANSI.sub("", output).splitlines():
        if not line.strip() or line[:1].isspace():
            continue  # Indented executable name
        m = INSTALLED.fullmatch(line.rstrip())
        if not m:
            raise ValueError(f"Unrecognized cargo install --list output. {line[:120]}")
        result.append(Install(m[1], m[2], m[3] or ""))
    return result


def same_commit(a: str, b: str) -> bool:
    """Compare nonempty Git revisions, allowing either one to be abbreviated."""
    a, b = a.lower(), b.lower()
    return bool(a and b) and (a.startswith(b) or b.startswith(a))


def read_report(installs: list[Install], output: str, include_git: bool) -> tuple[list[Crate], list[str]]:
    """Match cargo-update tables to installed crates and return sorted rows and warnings.

    Keep unverified, ambiguous and pinned entries out of the selection.
    Raise ValueError when the output contains no recognizable table header.
    """
    entries, notes = {}, []
    saw_header = in_table = False
    for raw in ANSI.sub("", output).splitlines():
        line = raw.strip()
        if HEADER.fullmatch(line):
            saw_header = in_table = True
        elif not line:
            in_table = False
        elif in_table and (m := ENTRY.fullmatch(line)):
            entries.setdefault(m[1], []).append((m[2], m[3], m[4].lower() == "yes"))
        elif not line.startswith(("Polling registry ", "Updating registry ", "Checking ")):
            notes.append(line)
    if not saw_header:
        raise ValueError("Could not read the cargo-update list. Check its output format and version.")

    counts = Counter(x.name for x in installs)
    rows = []
    for pkg in installs:
        cur, target, kind, note = pkg.commit or pkg.version, DASH, UNKNOWN, ""
        choices = entries.get(pkg.name, [])
        if counts[pkg.name] > 1 or len(choices) > 1:
            kind, note = "Excluded", "Multiple installations share this crate name."
        elif pkg.source == "Local":
            kind, note = "Excluded", "Installed from a local path."
        elif pkg.commit and re.search(r"[?&](tag|rev)=", pkg.location):
            kind, note = "Pinned", "Pinned to a tag or revision."
        elif pkg.commit and not include_git:
            kind, note = "Excluded", "Select Include Git to check this crate."
        elif not choices:
            note = "cargo-update returned no result for this crate."
        else:
            old, target, yes = choices[0]
            if pkg.commit:
                if not HASH.fullmatch(old) or not same_commit(old, cur):
                    note = "Could not verify the installed commit."
                elif not HASH.fullmatch(target):
                    note, target = target, DASH
                else:
                    cur = old
                    kind = "Up to date" if same_commit(old, target) else ("Git" if yes else "Held")
            else:
                old = old.removeprefix("v")
                target, _, extra = target.partition(" (")
                target = target.removeprefix("v")
                note = extra.rstrip(")")
                if old != cur:
                    note = "The installation changed during the check. Refresh and try again."
                elif target in ("N/A", "?", "-"):
                    note, target = "Could not retrieve the target version.", DASH
                elif version_key(target) is None:
                    kind, note = "Held", "The version constraint does not identify a single target."
                else:
                    kind = bump(cur, target)
                    if not yes and kind in CHANGES:
                        kind, note = "Held", "cargo-update reports no update is needed."
        rows.append(Crate(pkg, cur, target, kind, note))
    notes.extend(f"Could not match {key} against cargo install --list."
                 for key in sorted(entries.keys() - counts.keys()))
    return sorted(rows, key=lambda x: (not x.eligible, x.kind != UNKNOWN, x.name.lower())), notes


def cargo_env():
    """Return a child environment and the resolved Cargo installation root.

    Honor explicit install roots and add tool directories to PATH for
    desktop launches without changing the parent process environment.
    """
    env = os.environ.copy()
    home = Path(env.get("CARGO_HOME") or Path.home() / ".cargo").absolute()
    root = Path(env.get("CARGO_INSTALL_ROOT") or home).absolute()
    # Use the configured [install].root for cargo-install-update too.
    if not env.get("CARGO_INSTALL_ROOT"):
        config = home / "config"
        if not config.is_file():
            config = home / "config.toml"
        if config.is_file():
            try:
                if sys.version_info >= (3, 11):
                    import tomllib
                else:
                    import tomli as tomllib  # Only for reading config on Python 3.10
                with config.open("rb") as f:
                    value = tomllib.load(f).get("install", {}).get("root")
                if isinstance(value, str) and value:
                    root = (home.parent / value).absolute()
                    env["CARGO_INSTALL_ROOT"] = str(root)
            except (ImportError, OSError, ValueError, AttributeError):
                pass  # Let Cargo handle its configuration
    paths = [env.get("PATH", os.defpath), str(home / "bin"), str(root / "bin")]
    env.update(PATH=os.pathsep.join(paths), CARGO_TERM_COLOR="never", NO_COLOR="1",
               GIT_TERMINAL_PROMPT="0", RUSTUP_TERM_COLOR="never", LC_MESSAGES="C", LANGUAGE="en")
    for key, path in [("CARGO_HOME", home), ("CARGO_INSTALL_ROOT", root)]:
        if env.get(key):
            env[key] = str(path)
    return env, root


def rust_release(version: str):
    """Return a numeric Rust version triple, or None for an unknown value.

    Treat missing patch numbers as zero and ignore channel suffixes
    when comparing the numeric release against a crate requirement.
    """
    m = re.fullmatch(r"(\d+)\.(\d+)(?:\.(\d+))?(?:-[0-9a-zA-Z.-]+)?", version)
    if not m:
        return None
    return int(m[1]), int(m[2]), int(m[3] or 0)


def assess_rust(row, compiler, required):
    """Annotate a crates.io target and hold it only when its minimum exceeds the compiler version."""
    active, minimum = rust_release(compiler), rust_release(required)
    if not active or not minimum or not row.eligible or row.install.source != "crates.io":
        return row
    detail = f"Requires rustc {required} or newer. Current version is {compiler}."
    if active < minimum:
        return replace(row, kind="Rust ≥ " + required, note=detail)
    return replace(row, note=(row.note + "  " + detail).strip())


CHECKING = "Checking…"
NOT_INSTALLED = "Not installed"
NO_RUSTUP = "No rustup"
MANIFEST_PATH = "/dist/channel-rust-stable.toml"
MAX_MANIFEST_BYTES = 4 * 1024 * 1024


def parse_channel(data: bytes) -> str:
    """Extract the stable version from the rust or rustc section of a channel manifest.

    Return an empty string for missing, conflicting or oversized data.
    Cargo has an independent version number and cannot identify rustc.
    """
    if not data or len(data) > MAX_MANIFEST_BYTES:
        return ""
    # Only two keys are needed. This works with Python 3.10 without tomli.
    section = b""
    versions = {}
    for raw in data.splitlines():
        line = raw.strip()
        if line.startswith(b"["):
            section = line.split(b"#", 1)[0].strip()
        elif section in (b"[pkg.rust]", b"[pkg.rustc]"):
            m = re.fullmatch(rb"""version\s*=\s*["'](\d{1,4}\.\d{1,4}\.\d{1,4})(?:\s+[^"']*)?["']\s*(?:#.*)?""", line)
            if m:
                versions[section] = m[1].decode("ascii")
    if len(set(versions.values())) != 1:
        return ""
    return next(iter(versions.values()))


def rust_status(active: str, installed: str, latest: str):
    """Return the badge text, color key and tooltip for the Rust panel.

    Compare the installed stable toolchain with the server first. If it
    is current but the active compiler is older, offer a session switch.
    A failed lookup must never be reported as an up-to-date installation.
    """
    if CHECKING in (active, installed, latest):
        return "Checking…", "neutral", "Reading local versions and the stable channel."
    now, local, remote = map(rust_release, (active, installed, latest))
    if not remote:
        return "Check failed", "warn", "Latest stable is unknown. Press F5 to retry."
    if local:
        if local < remote:
            return "Update available", "new", f"Update stable from {installed} to {latest}."
        if local > remote:
            return "Ahead of server", "neutral", "Installed stable is newer than the distribution server reports."
        if now and now < local:
            return "Switch available", "switch", (
                f"Stable {installed} is up to date. Select Use stable to switch this session from {active}.")
        return "Up to date", "ok", f"The installed stable toolchain matches stable {latest}."
    if installed == NOT_INSTALLED:
        return "Install available", "new", "Update Rust can install the stable channel without changing an existing default."
    if not now or installed != NO_RUSTUP:
        return "Not verified", "warn", "The installed stable toolchain could not be verified."
    if "-" in active:
        return "Other channel", "neutral", "The active compiler is not a stable release."
    if now < remote:
        return "Update available", "new", "Update Rust using the same package manager that installed it."
    if now == remote:
        return "Up to date", "ok", "The active compiler matches the latest stable release."
    return "Ahead of server", "neutral", "The active compiler is newer than the reported stable version."


class Cancelled(Exception):
    """Signal a user interruption separately from a failed command."""


class CargoJob(QThread):
    """Run one Cargo command at a time and accept stop requests while waiting for output."""

    log = pyqtSignal(str, str)
    version = pyqtSignal(str, str)
    rust_versions = pyqtSignal(str, str)
    step = pyqtSignal(str, str, int)  # name, status, completed

    def __init__(self, mode, *, git=False, locked=False, selection=(), check_rust=True):
        """Capture job options and the child environment, scheduling cargo-update itself last."""
        super().__init__()
        self.mode, self.git, self.locked = mode, git, locked
        self.selection = sorted(selection, key=lambda p: p.name == "cargo-update")
        self.env, self.root = cargo_env()
        self.exe = shutil.which("cargo", path=self.env["PATH"])
        self.rustup = shutil.which("rustup", path=self.env["PATH"])
        self.use_stable = False
        self.rust_result = ""
        self.rows = []
        self.error = ""
        self.missing = self.cancelled = False
        self.failures, self.successes = [], []
        self.warnings = 0
        self.check_rust = check_rust
        self.compiler = ""

    @staticmethod
    def terminate_tree(proc):
        """Stop the command and its child processes, then wait for the parent to exit."""
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                # Stop the whole session, including any compiler processes.
                time.sleep(0.45)
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif os.name == "nt":
            with suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               check=False, capture_output=True, timeout=4,
                               creationflags=subprocess.CREATE_NO_WINDOW)
        if proc.poll() is None:
            proc.kill()
        proc.wait()

    def command(self, args, *, live=False, quiet=False, cwd=None, probe=False, executable=None):
        """Run an argument list without a shell and return stdout with terminal escapes removed.

        Live commands stream merged output to the log and return an empty
        string. Probes silently return an empty string on timeout or nonzero
        exit. Other failures raise RuntimeError or OSError. An interruption
        stops the process tree and raises Cancelled in every mode.
        """
        if self.isInterruptionRequested():
            raise Cancelled
        if executable is not None:
            argv = [executable, *args]
            display = [Path(executable).stem, *args]
        elif self.use_stable:
            display = ["rustup", "run", "stable", "cargo", *args]
            argv = [self.rustup, *display[1:]]
        else:
            display, argv = ["cargo", *args], [self.exe, *args]
        if not quiet and not probe:
            self.log.emit("$ " + " ".join(display), "cmd")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with subprocess.Popen(
            argv, env=self.env, cwd=cwd or Path.home(), shell=False,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if live else subprocess.PIPE,
            encoding="utf-8", errors="replace", text=True,
            start_new_session=(os.name == "posix"), creationflags=flags
        ) as proc:
            if live:
                def stream():
                    """Forward nonempty output lines while the worker polls for cancellation."""
                    for line in proc.stdout:
                        line = ANSI.sub("", line).rstrip()
                        if line:
                            self.log.emit(line, "raw")
                reader = threading.Thread(target=stream, daemon=True)
                reader.start()
            start = time.monotonic()
            while True:
                if self.isInterruptionRequested() or (not live and time.monotonic() - start > (15 if probe else 240)):
                    self.terminate_tree(proc)
                    if live:
                        reader.join()
                    if self.isInterruptionRequested():
                        raise Cancelled
                    if probe:
                        return ""
                    raise RuntimeError("The request timed out. Check your network connection.")
                try:
                    if live:
                        proc.wait(timeout=0.15)
                        reader.join()
                        out, err = "", ""
                    else:
                        out, err = proc.communicate(timeout=0.15)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if self.isInterruptionRequested():
                raise Cancelled
            if probe:
                return "" if proc.returncode else ANSI.sub("", out)
            if err.strip():
                self.log.emit(ANSI.sub("", err).strip(), "bad" if proc.returncode else "raw")
            if proc.returncode:
                if out.strip():
                    self.log.emit(ANSI.sub("", out).strip(), "raw")
                raise RuntimeError(f"{' '.join(display)} exited with code {proc.returncode}.")
            return ANSI.sub("", out)

    def stable_probe(self, *args):
        """Query a tool under rustup stable without requesting installation of a missing toolchain."""
        if not self.rustup:
            return ""
        return self.command(["run", "stable", *args], executable=self.rustup, probe=True).strip()

    def configure_stable(self):
        """Resolve stable binaries and bind them to this job and its child processes.

        Fail before running Cargo if stable is unavailable or incomplete.
        Leave the user's default toolchain and the parent environment intact.
        """
        if not self.rustup:
            raise RuntimeError("Could not find rustup. Clear Use stable.")
        root = self.stable_probe("rustc", "--print", "sysroot")
        if not root or not Path(root).is_absolute():
            raise RuntimeError("Stable is unavailable. Choose Update Rust to install it or clear Use stable.")
        # Use the same toolchain for child processes even if PATH starts with a pinned version.
        folder = Path(root) / "bin"
        compiler = shutil.which("rustc", path=str(folder))
        cargo = shutil.which("cargo", path=str(folder))
        if not compiler or not cargo:
            raise RuntimeError("Could not find rustc or cargo in the stable toolchain.")
        self.env.update(RUSTUP_TOOLCHAIN="stable", RUSTC=compiler, CARGO=cargo,
                        PATH=str(folder) + os.pathsep + self.env["PATH"])
        self.exe = cargo

    def update_rust(self):
        """Update stable through rustup and verify both rustc and Cargo afterward.

        Store a summary in rust_result only after verification. A successful
        rustup exit alone does not establish which compiler was installed.
        """
        if not self.rustup:
            raise RuntimeError("Could not find rustup. Update Rust using its original installer.")
        before = self.stable_probe("rustc", "--version")
        self.command(["update", "stable", "--no-self-update"], executable=self.rustup, live=True)
        after = self.stable_probe("rustc", "--version")
        cargo = self.stable_probe("cargo", "--version")
        if not after.startswith("rustc ") or not cargo.startswith("cargo "):
            raise RuntimeError("Could not verify stable rustc and cargo after running rustup.")
        now = after.split()[1]
        if before == after:
            self.rust_result = f"stable {now} (unchanged)"
        elif before.startswith("rustc "):
            self.rust_result = f"stable {before.split()[1]} → {now}"
        else:
            self.rust_result = f"Verified stable {now}"
        self.log.emit(f"{self.rust_result}    /    {cargo}", "ok")

    def inventory(self):
        """Read the current Cargo inventory for this job's installation root."""
        return read_installs(self.command(["install", "--list"], quiet=True))

    def rustc_version(self):
        """Probe the compiler selected for this job and return its version or an empty string."""
        binary = shutil.which(self.env.get("RUSTC") or "rustc", path=self.env["PATH"])
        if binary:
            with suppress(OSError):
                out = (self.stable_probe("rustc", "--version") if self.use_stable else
                       self.command(["--version"], executable=binary, probe=True))
                m = re.search(r"^rustc\s+(\S+)", out, re.MULTILINE)
                if m and rust_release(m[1]):
                    return m[1]
        return ""

    def requirements(self):
        """Check each eligible crates.io target's declared rust-version and update its row.

        Probe cached metadata first and use a temporary directory outside
        Cargo workspaces to avoid changing project lockfiles. Missing metadata
        leaves the original selection policy in place.
        """
        if not self.check_rust or not self.compiler:
            return
        targets = [(i, p) for i, p in enumerate(self.rows)
                   if p.eligible and p.install.source == "crates.io"]
        if not targets:
            return
        # Pass the exact target to cargo info and avoid modifying project lockfiles.
        try:
            with tempfile.TemporaryDirectory(prefix="cargolens-") as folder:
                working = Path(folder).resolve()
                if any((parent / "Cargo.toml").exists() for parent in working.parents):
                    self.log.emit("Skipped Rust requirements because the temporary directory is inside a Cargo project.", "warn")
                    return
                for i, p in targets:
                    args = ["info", "--registry", "crates-io", f"{p.name}@{p.target}"]
                    out = self.command([*args, "--offline"], cwd=working, probe=True)
                    if not out and self.env.get("CARGO_NET_OFFLINE", "").lower() != "true":
                        self.log.emit("$ cargo " + " ".join(args), "cmd")
                        out = self.command(args, cwd=working, probe=True)
                    ver = re.search(r"^version:[ \t]+(\S+)", out, re.MULTILINE)
                    minimum = re.search(r"^rust-version:[ \t]+(\S+)", out, re.MULTILINE)
                    if not ver or ver[1] != p.target or not minimum:
                        self.log.emit(f"Rust requirements unknown for {p.name} {p.target}.", "warn")
                        continue
                    if rust_release(minimum[1]):
                        self.rows[i] = assess_rust(p, self.compiler, minimum[1])
                    if self.rows[i].held:
                        self.log.emit(f"Held   {p.name} {p.target}   {self.rows[i].note}", "warn")
        except OSError as exc:
            self.log.emit(f"Skipped Rust requirements check. {exc}", "warn")

    def local_rust(self):
        """Record the active compiler and emit both local versions before scanning crates.

        Distinguish a missing rustup executable, a missing stable toolchain
        and an inconclusive probe. Never request installation during a check.
        """
        stable = NO_RUSTUP
        if self.rustup:
            stable = UNKNOWN
            with suppress(OSError):
                output = self.stable_probe("rustc", "--version")
                parts = output.split()
                if len(parts) >= 2 and parts[0] == "rustc" and rust_release(parts[1]):
                    stable = parts[1]
                else:
                    lines = self.command(["toolchain", "list"], executable=self.rustup, probe=True)
                    if lines.strip() and not re.search(r"^stable(?:-|\s|$)", lines, re.MULTILINE):
                        stable = NOT_INSTALLED
        if self.use_stable:
            self.compiler = stable if rust_release(stable) else ""
        else:
            self.compiler = self.rustc_version()
        self.rust_versions.emit(self.compiler or UNKNOWN, stable)

    def scan(self):
        """Read Cargo metadata, populate update rows and report unrecognized or missing results."""
        version = self.command(["--version"], quiet=True).strip().split()
        self.version.emit(" ".join(version[:2]), self.exe)
        if self.check_rust and not self.compiler:
            self.log.emit("Could not identify the rustc version. Skipped Rust requirements.", "warn")
        if not shutil.which("cargo-install-update", path=self.env["PATH"]):
            self.missing = True
            raise RuntimeError("Could not find cargo-update. Install it and check again.")
        items = self.inventory()
        if not items:
            return
        args = ["install-update", "-l"] + (["--git"] if self.git else [])
        output = self.command(args)
        try:
            self.rows, notes = read_report(items, output, self.git)
        except ValueError:
            self.log.emit(output.strip(), "raw")
            raise
        self.requirements()
        for msg in notes:
            self.log.emit(msg, "warn")
        for p in self.rows:
            if p.kind == UNKNOWN:
                self.log.emit(f"{p.name}  {p.note}", "warn")
        self.warnings = len(notes) + sum(p.kind == UNKNOWN for p in self.rows)

    def check_one(self, p):
        """Return the unique current installation for a row or raise RuntimeError if ambiguous or missing."""
        matches = [x for x in self.inventory() if x.name == p.name]
        if len(matches) != 1:
            raise RuntimeError("Could not identify a single installation. Refresh and try again.")
        return matches[0]

    def upgrade(self):
        """Apply selected updates serially and verify the result of each command.

        Skip an installation that changed since the scan. Record failures
        individually so later crates can still run unless the user stops the job.
        """
        for i, p in enumerate(self.selection):
            if self.isInterruptionRequested():
                raise Cancelled
            self.step.emit(p.name, "Running", i)
            try:
                if self.check_one(p) != p.install:
                    raise RuntimeError("Skipped this update because the installation changed since the last check.")
                self.command(p.command(self.locked), live=True)
                actual = self.check_one(p)
                if p.git:
                    ok = same_commit(actual.commit, p.target)
                else:
                    ok = actual.version == p.target and actual.location == p.install.location
                if not ok:
                    raise RuntimeError(f"Version mismatch. The installed version is {actual.commit or actual.version}.")
                self.successes.append(p.name)
                self.log.emit(f"{p.name}  {p.current[:10] if p.git else p.current} → "
                              f"{actual.commit or actual.version}", "ok")
                status = "Updated"
            except (OSError, RuntimeError, ValueError) as e:
                self.failures.append(p.name)
                self.log.emit(f"{p.name}  {e}", "bad")
                status = "Failed"
            self.step.emit(p.name, status, i + 1)

    def run(self):
        """Dispatch the worker mode and capture errors or cancellation for the GUI thread."""
        try:
            if self.mode == "rust":
                self.update_rust()
                return
            if self.mode == "scan":
                self.local_rust()
            if self.use_stable:
                self.configure_stable()
            if not self.exe:
                raise RuntimeError("Could not find Cargo. Check your Rust installation and PATH.")
            if self.mode == "scan":
                self.scan()
            elif self.mode == "setup":
                self.command(["install", "cargo-update"], live=True)
            else:
                self.upgrade()
        except Cancelled:
            self.cancelled = True
        except Exception as exc:  # noqa: BLE001 -- Log exceptions at the Qt thread boundary
            self.error = str(exc)
            self.log.emit(self.error, "bad")


# ---------- Interface with no external image or font files ----------
INK, MUTED, BORDER, RUST = "#202c3b", "#5f6d7e", "#d9dfe6", "#be491f"
COLORS = {  # Text and background colors for each change
    "Major": ("#b23440", "#fce8ea"), "Minor": ("#965500", "#fff0d6"),
    "Patch": ("#205eae", "#e5f0ff"), "Git": ("#6f45ad", "#f1eaff"),
    "Build": ("#205eae", "#e5f0ff"), "Pre": ("#7545ad", "#f1eaff"),
    "Up to date": ("#23715e", "#dff5ee"),
    "Updated": ("#23715e", "#dff5ee"), "Failed": ("#b23440", "#fce8ea"),
    "Running": ("#a84417", "#ffeadf"), UNKNOWN: ("#975300", "#fff0d6")
}
CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
STYLE = """
QMainWindow, QWidget#page { background:#f4f6f9; }
QWidget { color:#202c3b; }
QFrame#bar { background:white; border-bottom:1px solid #dce2e8; }
QFrame#rustPanel, QFrame#panel { background:white; border:1px solid #d8dfe6; border-radius:11px; }
QFrame#rule { background:#e2e7ed; border:0; }
QLabel#muted { color:#617084; }
QPushButton { color:#324153; background:white; border:1px solid #cdd5df;
    border-radius:7px; padding:0 14px; min-height:34px; font-weight:600; }
QPushButton:hover { background:#f3f6fa; border-color:#aab8c7; }
QPushButton:pressed { background:#e9edf3; }
QPushButton:disabled { color:#98a2af; background:#f7f8fa; border-color:#e2e6eb; }
QPushButton#main { background:#bd461f; color:white; border:1px solid #ae3914;
    min-height:38px; padding:0 18px; }
QPushButton#main:hover { background:#a43814; }
QPushButton#main:pressed { background:#912f0e; }
QPushButton#main:disabled { background:#bec6d0; border-color:#bec6d0; }
QPushButton#stop:enabled { color:#b52835; border-color:#e8b0b4; }
QPushButton#stop:enabled:hover { background:#fff0f1; }
QPushButton#flat { border:0; padding:0 9px; min-height:30px; }
QPushButton#tab { border-radius:0; border:0; border-bottom:3px solid transparent;
    color:#697689; padding:0 8px; min-height:48px; }
QPushButton#tab:checked { color:#b34017; border-bottom:3px solid #c9491b; }
QPushButton:focus { border:1px solid #c95a30; }
QCheckBox { spacing:8px; }
QCheckBox:disabled { color:#94a0af; }
QTableWidget { border:0; background:white; outline:0; }
QHeaderView::section { background:#f1f4f8; border:0; color:#566578;
    border-bottom:1px solid #e1e7ee; padding:0; }
QSplitter::handle { background:transparent; }
QSplitter::handle:hover { background:#d9dfe8; border-radius:4px; }
QProgressBar { background:#e6ebf1; border:0; }
QProgressBar::chunk { background:#c54b21; }
QFrame#terminal { background:#182330; border-radius:10px; }
QLabel#logTitle { color:#f0f5fa; }
QLabel#logInfo { color:#acbed1; }
QPushButton#logBtn { background:transparent; color:#c8d5e5; border:0;
    padding:0 9px; min-height:25px; font-weight:400; border-radius:4px; }
QPushButton#logBtn:hover { color:white; background:#354354; }
QPlainTextEdit { background:#182330; color:#dce6f0; border:0;
    selection-background-color:#406188; selection-color:white; }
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
        p.setBrush(QColor(RUST))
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
    fill = RUST if enabled else "#b4bfcb"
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
            stroke(p, "#e47b52", 1)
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
    """Left-align crate names and label each change with text as well as color."""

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
        p.fillRect(rect, QColor("#fff5ed" if hover and entry.eligible else
                               "#f5f7f9" if dim else "#ffffff"))
        p.setPen(QColor("#e9edf1"))
        p.drawLine(rect.bottomLeft(), rect.bottomRight())
        fg, bg = COLORS.get(state, (MUTED, "#eef1f5"))
        if entry.held:
            fg, bg = "#a04417", "#ffeadf"
        if dim:
            fg, bg = "#7a8899", "#e7ebf0"
        if col == 0:
            if entry.eligible and state not in ("Updated", "Failed", "Stopped"):
                s = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                checkmark(p, rect.center().x()-7, rect.center().y()-7, s, not w.busy())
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
            p.fillRect(rect.left(), rect.bottom()-2, 26, 2, QColor(RUST))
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
    """Coordinate one Cargo worker and an independent stable-channel request on the GUI thread."""

    def __init__(self, auto_start=True):
        """Build the interface and queue the initial check unless auto_start is disabled for tests."""
        super().__init__()
        self.setWindowTitle("CargoLens 1.2")
        self.setWindowIcon(glyph("box"))
        self.resize(1080, 815)
        self.setMinimumSize(850, 545)
        screen = QApplication.primaryScreen()
        if screen:
            area = screen.availableGeometry()
            self.resize(min(self.width(), area.width() - 28), min(self.height(), area.height() - 50))
        self.job = None
        self.rows: list[Crate] = []
        self.states, self.selected = {}, set()
        self.missing = self.closing = False
        self.valid = False
        self.message = "Checking installed crates…"
        self.summary = ""

        self.network = QNetworkAccessManager(self)
        self.release_reply = None
        self.active_rust = self.installed_rust = self.latest_rust = UNKNOWN
        self.check_detail = ""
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
        body.addWidget(self.build_rust_panel())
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
        for opt in (self.stable, self.git, self.msrv):
            opt.toggled.connect(self.refresh_local)
        self.shortcut = QShortcut(QKeySequence("F5"), self)
        self.shortcut.activated.connect(self.refresh)
        self.space = QShortcut(QKeySequence("Space"), self.table)
        self.space.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.space.activated.connect(lambda: self.toggle(self.table.currentRow()))
        self.sync()
        if auto_start:
            QTimer.singleShot(0, self.refresh)

    def build_header(self):
        """Build the Cargo identity, installation path, Git option and refresh controls."""
        bar = QFrame()
        bar.setObjectName("bar")
        line = horizontal(bar, (25, 15, 25, 15), 12)
        logo = QLabel()
        logo.setPixmap(glyph("box").pixmap(36, 36))
        line.addWidget(logo)
        line.addWidget(label("CargoLens", 23, True))
        line.addWidget(label("v1.2", 12, True, "muted"))
        line.addSpacing(6)
        div = QFrame()
        div.setObjectName("rule")
        div.setFixedSize(1, 23)
        line.addWidget(div)
        info = QVBoxLayout()
        info.setSpacing(2)
        self.version = label("cargo", 12, True, mono=True)
        info.addWidget(self.version)
        env, root = cargo_env()
        self.rustup_path = shutil.which("rustup", path=env["PATH"])
        try:
            short = "~/" + root.relative_to(Path.home()).as_posix()
        except ValueError:
            short = str(root)
        self.path = label(short, 12, name="muted", mono=True)
        self.path.setToolTip("Install directory\n" + str(root))
        self.path.setMinimumWidth(0)
        self.short_root = short
        self.path.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.path.installEventFilter(self)
        info.addWidget(self.path)
        line.addLayout(info, 1)
        self.stable = Check("Use stable")
        self.stable.setToolTip("Use stable for Cargo and rustc in this session only.")
        self.rust_btn = button("Update Rust…", self.update_rust)
        self.git = Check("Include Git")
        self.git.setToolTip("Check remote repositories for crates installed from Git.")
        self.refresh_btn = button(" Check for updates", self.refresh, icon=glyph("refresh", "#475568"))
        self.refresh_btn.setToolTip("Check for updates  (F5)")
        line.addWidget(self.git)
        line.addSpacing(6)
        line.addWidget(self.refresh_btn)
        return bar

    def build_rust_panel(self):
        """Group the active, installed and remote Rust versions with their status and actions."""
        panel = QFrame()
        panel.setObjectName("rustPanel")
        row = horizontal(panel, (18, 12, 16, 12), 12)

        def field(caption):
            """Append a captioned column to the panel and return its mutable value label."""
            col = QVBoxLayout()
            col.setSpacing(3)
            col.addWidget(label(caption, 12, False, "muted"))
            value = label(CHECKING, 16, True, mono=True)
            value.setMinimumWidth(90)
            value.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            col.addWidget(value)
            row.addLayout(col, 1)
            return value

        self.current_field = field("Active rustc")
        self.installed_field = field("Installed stable")
        self.latest_field = field("Latest stable")
        self.rust_badge = label(CHECKING, 12, True)
        self.rust_badge.setAlignment(CENTER)
        self.rust_badge.setMinimumWidth(120)
        self.rust_badge.setFixedHeight(28)
        row.addWidget(self.rust_badge)
        rule = QFrame()
        rule.setObjectName("rule")
        rule.setFixedSize(1, 34)
        row.addWidget(rule)
        row.addWidget(self.stable)
        row.addWidget(self.rust_btn)
        return panel

    def show_compilers(self, active, installed):
        """Apply the worker's two local versions without overwriting a pending or completed server check."""
        self.active_rust, self.installed_rust = active, installed
        self.paint_rust()

    def paint_rust(self):
        """Recompute the three version labels, badge, tooltips and button emphasis from current state."""
        status, key, reason = rust_status(self.active_rust, self.installed_rust, self.latest_rust)
        colors = {"neutral": (MUTED, "#eef1f5"), "ok": ("#177154", "#def5eb"),
                  "new": ("#ac3f17", "#ffeadf"), "switch": ("#215fa7", "#e6f0ff"),
                  "warn": ("#905700", "#fff0d6")}
        fg, bg = colors[key]
        self.rust_badge.setText(status)
        self.rust_badge.setToolTip(reason)
        self.rust_badge.setStyleSheet(f"color:{fg}; background:{bg}; border-radius:7px; padding:0 8px;")
        for obj, text, hint in [
            (self.current_field, self.active_rust, "Compiler used by this session"),
            (self.installed_field, self.installed_rust, "Stable toolchain managed by rustup"),
            (self.latest_field, self.latest_rust, self.check_detail or "Stable release on the distribution server"),
        ]:
            obj.setFont(font(16 if rust_release(text) else 13, True, mono=bool(rust_release(text))))
            obj.setText(text)
            obj.setToolTip(f"{hint}\n{text}")
        self.latest_field.setStyleSheet("color:" + (fg if key in ("new", "switch") else INK))
        self.rust_btn.setProperty("available", key == "new" and bool(self.rustup_path))
        self.rust_btn.setStyleSheet(
            "QPushButton:enabled {color:#ac3f17; border-color:#dd956f; background:#fff7f2;}"
            if self.rust_btn.property("available") else "")

    def cancel_release(self):
        """Detach the active reply before aborting it so a late signal cannot replace newer results."""
        reply, self.release_reply = self.release_reply, None
        if reply is not None:
            reply.abort()
            reply.deleteLater()

    def check_release(self):
        """Start a read-only stable manifest lookup independently of the Cargo worker.

        Respect offline mode and a configured distribution mirror. Replace
        any earlier request and impose a deadline even if data keeps arriving.
        """
        self.cancel_release()
        self.latest_rust = CHECKING
        self.check_detail = ""
        self.paint_rust()
        if os.environ.get("CARGO_NET_OFFLINE", "").lower() in ("true", "1"):
            self.release_result("", "Offline mode is enabled.")
            return
        base = os.environ.get("RUSTUP_DIST_SERVER") or "https://static.rust-lang.org"
        url = QUrl(base.rstrip("/") + MANIFEST_PATH)
        if not url.isValid() or url.scheme() not in ("https", "http", "file"):
            self.release_result("", "Invalid RUSTUP_DIST_SERVER.")
            return
        req = QNetworkRequest(url)
        req.setRawHeader(b"User-Agent", b"CargoLens/1.2")
        req.setTransferTimeout(10000)
        # Honor explicitly configured CA bundles. Never suppress certificate errors.
        bundle = os.environ.get("SSL_CERT_FILE")
        if bundle and url.scheme() == "https":
            cas = QSslCertificate.fromPath(bundle)
            if cas:
                config = req.sslConfiguration()
                config.setCaCertificates(cas)
                req.setSslConfiguration(config)
        reply = self.network.get(req)
        self.release_reply = reply
        deadline = QTimer(reply)
        deadline.setSingleShot(True)
        deadline.timeout.connect(reply.abort)
        deadline.start(12000)
        reply.downloadProgress.connect(self.release_progress)
        reply.finished.connect(self.release_finished)

    def release_progress(self, done, total):
        """Abort the current manifest download when its reported or received size exceeds the limit."""
        reply = self.sender()
        if reply is self.release_reply and max(done, total) > MAX_MANIFEST_BYTES:
            reply.abort()

    def release_finished(self):
        """Handle only the current network reply and schedule it for deletion.

        Pass the parsed stable release or a failure reason to release_result.
        An earlier reply may finish after cancellation and must be ignored.
        """
        reply = self.sender()
        if reply is not self.release_reply:
            return
        self.release_reply = None
        reply.deleteLater()
        if not reply.isOpen() or reply.error() != QNetworkReply.NetworkError.NoError:
            why = ("Request timed out or exceeded the size limit."
                   if not reply.isOpen() or reply.error() == QNetworkReply.NetworkError.OperationCanceledError
                   else "Could not retrieve the stable manifest. Check the network or mirror.")
            self.release_result("", why)
            return
        latest = parse_channel(bytes(reply.readAll()))
        source = reply.url().host() or "Local Rust mirror"
        self.release_result(latest, source if latest else "Could not read the stable release number.")

    def release_result(self, latest, detail):
        """Show the latest release or mark it unknown and log the reason without invalidating crate results."""
        self.latest_rust = latest or UNKNOWN
        self.check_detail = detail
        self.paint_rust()
        if not latest:
            self.write(f"Rust version check unavailable. {detail}", "warn")

    def build_table(self):
        """Build the crate filters, selectable table, empty state, progress bar and update controls."""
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
        self.all_btn = button("Select all", lambda: self.choose("all"), "flat")
        self.none_btn = button("Clear selection", lambda: self.choose("none"), "flat")
        self.exclude = button("Skip major", lambda: self.choose("minor"), "flat")
        self.exclude.setToolTip("Deselect major updates. Minor updates to 0.x crates can also break compatibility.")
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
        t.setHorizontalHeaderLabels(["", "Crate", "Installed", "", "Target", "Change", "Source"])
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
        self.master.setToolTip("Select or clear all updates")
        self.master.setFixedSize(24, 26)
        self.master.move(19, 6)
        self.master.clicked.connect(lambda val: self.choose("all" if val else "none"))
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
        self.auto = Check("Refresh after update")
        self.auto.setChecked(True)
        self.locked = Check("--locked")
        self.locked.setFont(font(13, mono=True))
        self.locked.setToolTip("Pass --locked to cargo install-update.")
        actions.addWidget(self.auto)
        actions.addSpacing(6)
        actions.addWidget(self.locked)
        self.msrv = Check("Check Rust requirements")
        self.msrv.setChecked(True)
        self.msrv.setToolTip("Check crates.io targets with cargo info and hold updates that require a newer Rust version."
                             "\nThe first check may download crates. Dependencies and per-crate toolchains are outside this check.")
        actions.addSpacing(6)
        actions.addWidget(self.msrv)
        actions.addStretch()
        self.stop_btn = button(" Stop", self.stop, "stop", glyph("stop", "#b73640"))
        self.stop_btn.setMinimumHeight(38)
        self.update_btn = button("Update selected", self.upgrade, "main", glyph("up", "white"))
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
        icon.setPixmap(glyph("terminal", "#efa376").pixmap(19, 19))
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
        colors = {"cmd": "#f5ba90", "ok": "#80d9bd", "warn": "#ffcb7c",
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

    # ---------- Crate list and selection ----------
    def busy(self):
        """Return whether a Cargo or rustup worker is active, independently of the manifest lookup."""
        return self.job is not None

    def available(self):
        """Return eligible rows from a valid scan that have no in-progress or completed job state."""
        return [p for p in self.rows if self.valid and p.eligible and p.name not in self.states]

    def populate(self, rows):
        # Keep deselected crates unchecked when the same update appears again.
        """Replace scanned rows and preserve opt-outs for unchanged installation and target pairs."""
        omitted = {(p.install, p.target) for p in self.rows
                   if p.eligible and p.name not in self.selected}
        self.rows, self.states, self.valid = rows, {}, True
        self.selected = {p.name for p in rows if p.eligible and (p.install, p.target) not in omitted}
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(0)
        self.table.setRowCount(len(rows))
        for i, p in enumerate(rows):
            cur = p.current[:9] if p.git else p.current
            new = p.target[:9] if p.git else p.target
            tip = f"{p.name}   {p.current} → {p.target}"
            if p.note:
                tip += "\n" + p.note
            for j, val in enumerate(["", p.name, cur, "", new, p.kind, p.install.source]):
                item = QTableWidgetItem(val)
                item.setToolTip(tip)
                self.table.setItem(i, j, item)
        self.table.setUpdatesEnabled(True)
        self.view(self.all_tab.isChecked())

    def view(self, show_all):
        """Switch between all crates and updates, keeping Rust-blocked candidates visible in both views."""
        self.updates_tab.setChecked(not show_all)
        self.all_tab.setChecked(show_all)
        for i, p in enumerate(self.rows):
            self.table.setRowHidden(i, not (show_all or p.eligible or p.held))
        self.sync()

    def toggle(self, i):
        """Toggle one eligible row by index while idle, ignoring invalid or unavailable rows."""
        if self.busy() or i < 0 or i >= len(self.rows):
            return
        p = self.rows[i]
        if p in self.available():
            self.selected.symmetric_difference_update([p.name])
            self.sync()

    def choose(self, mode):
        """Select all candidates, clear the selection or deselect major changes while idle."""
        if self.busy():
            return
        if mode == "all":
            self.selected = {p.name for p in self.available()}
        elif mode == "none":
            self.selected.clear()
        else:
            self.selected.difference_update(p.name for p in self.rows if p.kind == "Major")
        self.sync()

    def sync(self):
        """Reconcile counts, selection controls, action availability and placeholder text with job state."""
        busy = self.busy()
        candidates = self.available()
        total, n = len(candidates), len(self.selected)
        holds = sum(p.held for p in self.rows)
        suffix = f"    Held {holds}" if holds else ""
        self.updates_tab.setText(f"Updates   {sum(p.eligible for p in self.rows)}{suffix}")
        self.all_tab.setText(f"All   {len(self.rows)}")
        state = (Qt.CheckState.Unchecked if not n else
                 Qt.CheckState.Checked if n == total else Qt.CheckState.PartiallyChecked)
        self.master.setCheckState(state)
        self.master.setEnabled(not busy and total > 0)
        self.all_btn.setEnabled(not busy and n < total)
        self.none_btn.setEnabled(not busy and n > 0)
        self.exclude.setEnabled(not busy and any(
            p.kind == "Major" and p.name in self.selected for p in candidates))
        rust_busy = busy and self.job.mode == "rust"
        self.stop_btn.setEnabled(busy and not rust_busy and not self.job.isInterruptionRequested())
        self.stop_btn.setToolTip("Rust updates must finish before you can stop." if rust_busy else "")
        self.stable.setEnabled(not busy and bool(self.rustup_path or self.stable.isChecked()))
        self.rust_btn.setEnabled(not busy)
        self.rust_btn.setToolTip("rustup update stable --no-self-update" if self.rustup_path
                                 else "Requires rustup. Click for instructions.")
        self.update_btn.setText(" Install cargo-update…" if self.missing else
                                f" Update selected ({n})" if n else " Update selected")
        self.update_btn.setEnabled(not busy and (self.missing or (self.valid and n > 0)))
        for widget in [self.refresh_btn, self.git, self.auto, self.locked, self.msrv]:
            widget.setEnabled(not busy)
        self.placeholder.setText(self.message)
        self.placeholder.setVisible(not self.rows or
                                    (self.updates_tab.isChecked() and not any(p.eligible or p.held for p in self.rows)))
        self.table.viewport().update()

    # ---------- Starting, stopping and finishing jobs ----------
    def launch(self, worker):
        """Bind worker signals and session settings, disable conflicting actions and start the job."""
        self.rustup_path = worker.rustup
        worker.use_stable = self.stable.isChecked() and worker.mode != "rust"
        self.job = worker
        worker.log.connect(self.write)
        worker.version.connect(self.show_version)
        worker.rust_versions.connect(self.show_compilers)
        worker.step.connect(self.on_step)
        worker.finished.connect(self.on_finished)
        self.progress.setRange(0, len(worker.selection))
        self.progress.setValue(0)
        self.progress.show()
        self.sync()
        worker.start()

    def show_version(self, version, path):
        """Display the Cargo version with its executable path as a tooltip."""
        self.version.setText(version)
        self.version.setToolTip(path)

    def refresh_local(self, *args):
        """Rescan crates and local compilers while reusing the last stable-channel lookup."""
        self.refresh(check_latest=False)

    def refresh(self, *args, check_latest=True):
        """Invalidate the previous selection for execution and start a fresh scan when idle.

        Startup and F5 also request the latest stable version. Option changes
        reuse the server result while the worker checks the local toolchains.
        """
        if self.busy() or self.closing:
            return
        self.valid = self.missing = False
        self.active_rust = self.installed_rust = CHECKING
        if check_latest:
            self.check_release()
        else:
            self.paint_rust()
        self.status.setText("Checking for updates…")
        self.version.setText("Checking Cargo…")
        self.message = "Checking for updates…"
        self.launch(CargoJob("scan", git=self.git.isChecked(), check_rust=self.msrv.isChecked()))

    def update_rust(self):
        """Request confirmation before starting a shared stable toolchain update.

        Remember whether to select stable for this session after a successful
        update. If rustup is missing, explain how to proceed and leave the
        current toolchain unchanged.
        """
        if self.busy() or self.closing:
            return
        job = CargoJob("rust")
        if not job.rustup:
            QMessageBox.information(self, "rustup required",
                "Could not find rustup. If installed, check your PATH.\n"
                "If you installed Rust with a system package manager, use it to update Rust.")
            return
        box = QMessageBox(self)
        box.setWindowTitle("CargoLens  ·  Rust")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText("Update the stable Rust toolchain?")
        box.setInformativeText(
            "rustup update stable --no-self-update\n\n"
            "This installs stable if needed.\n"
            "The update affects every environment\n"
            "that uses this stable toolchain.\n\n"
            "Update crates separately.")
        switch = Check("Use stable for this session after updating")
        switch.setChecked(True)
        box.setCheckBox(switch)
        accept = box.addButton("Update Rust", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() != accept:
            return
        self.switch_after = switch.isChecked()
        self.status.setText("Updating Rust stable. Please wait…")
        self.launch(job)

    def confirm(self, chosen):
        """Show the setup or crate update plan and return True only for explicit acceptance."""
        box = QMessageBox(self)
        box.setWindowTitle("CargoLens")
        box.setTextFormat(Qt.TextFormat.PlainText)
        if self.missing:
            box.setText("Install cargo-update?")
            cmd = "rustup run stable cargo" if self.stable.isChecked() else "cargo"
            box.setInformativeText(f"CargoLens uses it to check for and install updates.\n\n{cmd} install cargo-update")
            verb = "Install"
        else:
            box.setText(f"Update the selected crates ({len(chosen)})?")
            lines = [f"{p.name}   {p.current[:9] if p.git else p.current} → "
                     f"{p.target[:9] if p.git else p.target}" for p in chosen]
            info = "\n".join(lines[:9])
            if len(lines) > 9:
                info += f"\nand {len(lines)-9} more"
            if any(p.git for p in chosen):
                info += "\n\nGit updates use the branch head at the time of installation."
            box.setInformativeText(info)
            prefix = "rustup run stable cargo " if self.stable.isChecked() else "cargo "
            box.setDetailedText("\n".join(prefix + " ".join(p.command(self.locked.isChecked()))
                                         for p in chosen))
            verb = "Update"
        accept = box.addButton(verb, QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() == accept

    def upgrade(self):
        """Snapshot eligible selections and launch the confirmed setup or crate update job."""
        if self.busy():
            return
        chosen = [p for p in self.available() if p.name in self.selected]
        if not chosen and not self.missing:
            return
        if not self.confirm(chosen):
            return
        if self.missing:
            self.status.setText("Installing cargo-update…")
            self.launch(CargoJob("setup"))
        else:
            self.launch(CargoJob("upgrade", selection=chosen, locked=self.locked.isChecked()))

    def on_step(self, name, status, count):
        """Record a crate's progress and remove it from the selection when its attempt finishes."""
        self.states[name] = status
        if status != "Running":
            self.selected.discard(name)
        self.progress.setValue(count)
        self.status.setText(f"{count} / {self.progress.maximum()} complete      {name}  {status}")
        self.sync()

    def stop(self):
        """Request cooperative cancellation for jobs that can safely stop before completion."""
        if self.job and self.job.mode != "rust":
            self.job.requestInterruption()
            self.stop_btn.setEnabled(False)
            self.status.setText("Stopping…")
            self.write("Stop requested.", "warn")

    def on_finished(self):
        """Release the completed worker and apply its results on the GUI thread.

        Close if requested, otherwise update the table or schedule a rescan
        according to the job mode. Recheck Rust after a successful toolchain
        update and preserve verified crate results if auto-refresh is disabled.
        """
        job, self.job = self.job, None
        job.deleteLater()
        self.progress.hide()
        if self.closing:
            self.close()
            return
        if job.mode == "rust":
            if job.error or job.cancelled:
                self.status.setText("Rust update failed. Check the log.")
                self.valid = False
                self.write("Refresh before updating crates again.", "warn")
                self.sync()
                return
            self.summary = job.rust_result
            self.stable.blockSignals(True)
            self.stable.setChecked(self.switch_after)
            self.stable.blockSignals(False)
            self.write("Using stable for this session." if self.switch_after else
                       "Using the toolchain selected by your environment.", "raw")
            self.refresh()
            return
        if job.mode == "scan":
            self.missing = job.missing
            if job.error or job.cancelled:
                if self.version.text() == "Checking Cargo…":
                    self.version.setText("Cargo unavailable")
                if self.active_rust == CHECKING:
                    self.show_compilers(UNKNOWN, UNKNOWN)
                self.message = job.error or "Check canceled."
                self.status.setText("Crate check failed" if job.error else "Crate check canceled")
                if job.missing:
                    self.write("$ cargo install cargo-update", "cmd")
                self.valid = False
                self.summary = ""
                self.table.setRowCount(0)
                self.rows, self.states, self.selected = [], {}, set()
                self.sync()
                return
            n, total = sum(p.eligible for p in job.rows), len(job.rows)
            skip = sum(p.kind in ("Pinned", "Excluded", "Held") for p in job.rows)
            unknown = sum(p.kind == UNKNOWN for p in job.rows)
            counts = [f"{total} installed", f"{n} available"]
            holds = sum(p.held for p in job.rows)
            if holds:
                counts.append(f"{holds} held for Rust requirements")
                active, installed = rust_release(self.active_rust), rust_release(self.installed_rust)
                if active and installed and active < installed:
                    self.write("A newer stable toolchain is already installed. Select Use stable to try it.", "warn")
                elif self.rustup_path:
                    self.write("Check Latest stable against the Rust requirement before updating.", "warn")
                else:
                    self.write("Update Rust with your package manager, then check again.", "warn")
            if skip:
                counts.append(f"{skip} excluded or held")
            if unknown:
                counts.append(f"{unknown} unknown")
            self.write("   /   ".join(counts), "warn" if job.warnings or holds else "ok")
            if not total:
                self.message = "No crates installed with cargo install."
            elif job.warnings or skip or holds:
                self.message = "No available updates. See All and the activity log for details."
            else:
                self.message = "All crates are up to date."
            status = "Crate check complete. See warnings in the log." if job.warnings else "Crate check complete"
            if holds:
                status = f"{holds} held for Rust requirements"
            self.status.setText(self.summary or status)
            self.summary = ""
            self.populate(job.rows)
        elif job.mode == "setup":
            if not job.error and not job.cancelled:
                self.write("Installed cargo-update.", "ok")
                self.refresh()
                return
            self.status.setText("Installation canceled" if job.cancelled else "Installation failed")
        else:
            ok, bad = len(job.successes), len(job.failures)
            rest = len(job.selection) - ok - bad
            summary = f"{ok} updated   /   {bad} failed"
            if rest:
                summary += f"   /   {rest} unfinished"
            if job.cancelled:
                summary = "Stopped    " + summary
            self.write(summary, "bad" if bad or job.error else "warn" if rest else "ok")
            self.status.setText(summary)
            for name, status in self.states.items():
                if status == "Running":
                    self.states[name] = "Stopped"
                    self.selected.discard(name)
            if self.auto.isChecked() and not job.cancelled:
                self.summary = summary
                self.refresh_local()
                return
            # Without a refresh, mark only verified rows as updated.
            if job.successes:
                rows = [replace(p, current=p.target, kind="Updated", note="")
                        if p.name in job.successes else p for p in self.rows]
                remaining = self.selected.copy()
                statuses = self.states.copy()
                self.message = "Updated the selected crates. See All for results."
                self.populate(rows)
                self.states, self.selected = statuses, remaining
        self.sync()

    def closeEvent(self, event):
        """Defer closing while a worker runs and cancel any pending release lookup before exit."""
        if self.job and self.job.mode == "rust":
            self.status.setText("Rust is updating. Wait for it to finish before closing.")
            event.ignore()
            return
        if self.busy():
            self.closing = True
            self.stop()
            event.ignore()  # Close after QThread signals completion
        else:
            self.cancel_release()
            event.accept()


def make_app():
    """Create the Qt application using the English locale, Fusion style and default font."""
    QLocale.setDefault(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
    app = QApplication(sys.argv)
    app.setApplicationName("CargoLens")
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())
    f = QFont()
    f.setFamilies(["Inter", "Segoe UI", "Noto Sans", "Helvetica Neue", app.font().family()])
    f.setPixelSize(13)
    app.setFont(f)
    return app


def main():
    """Show the main window and exit with the Qt event loop's return code."""
    app = make_app()
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
