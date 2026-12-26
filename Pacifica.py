#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["PyQt6>=6.5,<7"]
# ///
"""Pacifica 2.0 — A desktop APT manager for Debian and Ubuntu.

Run as the desktop user with "uv run Pacifica_2_0.py", or install PyQt6
and use "python3 Pacifica_2_0.py". The OS supplies APT, dpkg and either
a graphical PolicyKit agent or sudo. The GUI itself never needs root.

Startup refreshes package indexes and lists updates. Use --cached to skip
the initial download, --read-only to inspect and simulate changes without
elevation, or --auth sudo to use terminal authentication. F5 refreshes
indexes and Ctrl+R reloads the local lists. A normal check installs nothing.

APT chooses eligible versions. Version badges are descriptive only.
The Security view filters archive names containing a security label.
Review all dependencies before accepting. APT simulations do not lock
the package database. Pacifica repeats the simulation after confirmation,
and checks the final dpkg state after a successful transaction.
"""
from __future__ import annotations

import argparse
import codecs
import os
import platform
import re
import shlex
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

try:
    from PyQt6.QtCore import (
        QEvent,
        QLocale,
        QPointF,
        QProcess,
        QProcessEnvironment,
        QRectF,
        Qt,
        QTimer,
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
        QFrame,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QSplitter,
        QStyle,
        QStyledItemDelegate,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:
    raise SystemExit(f"{exc}\nInstall PyQt6 or start this file with uv run.") from None

APT = "/usr/bin/apt"
GET = "/usr/bin/apt-get"
QUERY = "/usr/bin/dpkg-query"
PKEXEC = "/usr/bin/pkexec"
SUDO = "/usr/bin/sudo"
DASH = "—"
UNKNOWN = "Unknown"
NAME = r"[a-z0-9][a-z0-9+.-]*"
ARCH = r"[a-z0-9][a-z0-9-]*"
VERSION = r"[0-9][a-zA-Z0-9.+:~_-]*"
IDENT = rf"{NAME}(?::{ARCH})?"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
APT_LIST_PATTERN = re.compile(
    rf"^(?P<pkg>{IDENT})/(?P<origin>\S+)\s+(?P<candidate>{VERSION})\s+"
    rf"(?P<arch>{ARCH})\s+\[upgradable from: (?P<current>{VERSION})\](?:\s+.*)?$"
)
SUMMARY = re.compile(
    r"^(\d+) upgraded, (\d+) newly installed, (?:\d+ reinstalled, )?"
    r"(?:\d+ downgraded, )?(\d+) to remove and (\d+) not upgraded\.$"
)
DPKG_FORMAT = r"${Package}\t${Architecture}\t${Version}\t${db:Status-Abbrev}\n"
QUERY_CMD = [QUERY, "-W", "-f=" + DPKG_FORMAT]
LIST_CMD = [APT, "-o", "APT::Color=0", "list", "--upgradable"]
APT_OPTIONS = ["-o", "APT::Color=0", "-o", "Dpkg::Use-Pty=0", "-o", "APT::Output-Version=20"]
SCAN_CMD = [GET, "-s", *APT_OPTIONS, "--with-new-pkgs", "--no-remove", "upgrade"]
UPDATE_CMD = [GET, *APT_OPTIONS, "-o", "APT::Update::Error-Mode=any", "update"]


def clean(text: str) -> str:
    """Strip terminal formatting and mask user information in repository URLs."""
    return re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1***@", ANSI.sub("", text))


def version_diff_level(current: str, candidate: str) -> str:
    """Label the first changed component without using SemVer to order Debian versions."""
    def components(version):
        """Split a Debian epoch, upstream string and the final packaging revision."""
        epoch, sep, rest = version.partition(":")
        upstream, dash, revision = (rest if sep else version).rpartition("-")
        return (epoch if sep else "0", upstream if dash else revision, revision if dash else "")

    old, new = components(current), components(candidate)
    if old[0] != new[0]:
        return "Epoch"
    if old[1] == new[1]:
        return "Revision" if old[2] != new[2] else "Installed"
    left, right = (re.match(r"\d+(?:\.\d+)*", value) for value in (old[1], new[1]))
    if left and right:
        a, b = left[0].split("."), right[0].split(".")
        for i, label_text in enumerate(("Major", "Minor", "Patch")):
            if a[i:i+1] != b[i:i+1]:
                return label_text
    return "Upstream"


@dataclass(frozen=True)
class Package:
    """A dpkg package identified by its name and installed architecture."""

    name: str
    arch: str
    current: str
    target: str = DASH
    origin: str = DASH
    kind: str = "Installed"
    held: bool = False
    ready: bool = True

    @property
    def identity(self) -> str:
        """The architecture-qualified name used in selections and transaction checks."""
        return f"{self.name}:{self.arch}"

    @property
    def eligible(self) -> bool:
        """Whether APT proposed this exact candidate in a normal upgrade simulation."""
        return self.ready and not self.held and self.target != DASH and self.kind not in (
            "Deferred", "Held", "Incomplete", "Updated", "Installed")

    @property
    def security(self) -> bool:
        """Whether an archive label indicates a security pocket, independent of version."""
        return bool(re.search(r"(?:^|[-,./])security(?:$|[-,./])", self.origin, re.IGNORECASE))

    @property
    def request(self) -> str:
        """A validated APT install argument bound to the displayed architecture and version."""
        if not (self.eligible and re.fullmatch(NAME, self.name) and re.fullmatch(ARCH, self.arch)
                and re.fullmatch(VERSION, self.target)):
            raise ValueError("This row is unavailable. Reload the package list.")
        return f"{self.identity}={self.target}"


def read_inventory(output: str) -> dict[str, Package]:
    """Collect installed dpkg records and detect holds or incomplete configurations."""
    result = {}
    for line in output.splitlines():
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) != 4:
            raise ValueError("Unrecognized dpkg output. Reload the package list.")
        name, arch, version, state = fields
        if len(state) < 2 or state[1] in ("n", "c"):
            continue
        if not (re.fullmatch(NAME, name) and re.fullmatch(ARCH, arch) and version):
            raise ValueError(f"Invalid dpkg record: {line[:100]}")
        held = state[0] == "h"
        ready = state[1] == "i" and not state[2:].strip() and state[0] in ("h", "i")
        row = Package(name, arch, version, held=held, ready=ready,
                      kind="Incomplete" if not ready else "Held" if held else "Installed")
        if row.identity in result:
            raise ValueError(f"Duplicate dpkg record for {row.identity}.")
        result[row.identity] = row
    if not result:
        raise ValueError("No installed packages found. Is the dpkg database available?")
    return result


def read_candidates(output: str, installed: dict[str, Package]) -> dict[str, Package]:
    """Join apt list results to dpkg by architecture and reject stale or malformed output."""
    candidates = {}
    listing = False
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("Listing...") or line == "Listing":
            listing = True
            continue
        match = APT_LIST_PATTERN.fullmatch(line)
        if not match:
            if listing or "upgradable from:" in line:
                raise ValueError(f"Unrecognized APT package record: {line[:100]}")
            continue
        name, _, suffix = match["pkg"].partition(":")
        identity = name + ":" + match["arch"]
        base = installed.get(identity)
        if (not base or base.current != match["current"] or identity in candidates
                or (suffix and suffix != match["arch"])):
            raise ValueError(f"Cannot match {identity} to dpkg. Reload before continuing.")
        target = match["candidate"]
        kind = version_diff_level(base.current, target) if base.ready and not base.held else base.kind
        candidates[identity] = replace(base, target=target, origin=match["origin"], kind=kind)
    if not listing and not candidates:
        raise ValueError("No recognizable APT list output. Check APT and its indexes.")
    return candidates


@dataclass(frozen=True, order=True)
class Change:
    """An operation parsed from apt-get simulation output, including any dependency."""

    action: str
    identity: str
    old: str
    new: str
    destination: str = ""

    def description(self) -> str:
        """Format one full operation for review, without truncating package versions."""
        final = f"{self.destination} " if self.destination else ""
        return f"{self.action:<10} {self.identity}    {self.old} → {final}{self.new}"


@dataclass(frozen=True)
class Plan:
    """An immutable transaction preview whose contents must match on recheck."""

    operation: str
    changes: tuple[Change, ...]
    requests: tuple[str, ...] = ()

    def command(self, simulate=True) -> list[str]:
        """Construct either the read-only preview or the confirmed apt-get invocation."""
        args = [GET, "-s" if simulate else "-y", *APT_OPTIONS]
        if self.operation == "upgrade" and self.requests:
            return [*args, "--only-upgrade", "--no-remove", "install", *self.requests]
        if self.operation == "autoremove" and not self.requests:
            return [*args, "autoremove"]
        raise ValueError("Invalid transaction type or empty selection.")

    def verify(self, installed: dict[str, Package]) -> list[str]:
        """Return affected packages whose final dpkg status differs from this preview."""
        failed = []
        for item in self.changes:
            row = installed.get(item.destination or item.identity)
            if item.action == "Remove":
                ok = row is None
            else:
                ok = row is not None and row.ready and row.current == item.new
            if not ok:
                failed.append(item.identity)
        return failed


def package_id(token: str, tail: str, installed: dict[str, Package], explicit: set[str]) -> str:
    """Resolve native and foreign architecture notation without guessing between variants."""
    name, _, arch = token.partition(":")
    binary_arch = re.search(rf"\[({ARCH})\]\s*\)", tail)
    if binary_arch:
        if arch and arch != binary_arch[1]:
            raise ValueError(f"Conflicting architecture for {token}.")
        arch = binary_arch[1]
    if arch:
        return name + ":" + arch
    matches = [k for k in installed if k.startswith(name + ":") and k not in explicit]
    if len(matches) != 1:
        raise ValueError(f"Cannot identify the architecture of {name}. Review it in a terminal.")
    return matches[0]


def read_plan(output: str, installed: dict[str, Package], operation: str,
              requests: tuple[str, ...] = ()) -> Plan:
    """Parse machine-oriented action lines and cross-check apt-get's numeric summary.

    Changes of held packages, unreviewed configuration work, downgrades,
    purges and mixed removal/upgrade transactions are never approved here.
    """
    changes, configured, summaries = {}, {}, []
    # Native removals omit the suffix. Exclude explicit foreign variants
    # only if they appear as separate removals in the same transaction.
    explicit = set(re.findall(rf"^Remv\s+({NAME}:{ARCH})(?=\s|$)", output, re.MULTILINE))
    for raw in output.splitlines():
        line = raw.strip()
        if match := SUMMARY.fullmatch(line):
            if "downgraded" in line or "reinstalled" in line:
                raise ValueError("This plan contains a downgrade or reinstall. Use a terminal to review it.")
            summaries.append(tuple(int(x) for x in match.groups()[:3]))
            continue
        if not re.match(r"^(Inst|Conf|Remv|Purg)\b", line):
            continue
        m = re.fullmatch(rf"(Inst|Conf|Remv)\s+({IDENT})(?=\s|$)(.*)", line)
        if not m:
            raise ValueError(f"Unsupported package operation: {line[:100]}")
        action, token, tail = m.groups()
        identity = package_id(token, tail, installed, explicit if action == "Remv" else set())
        if action == "Conf":
            config = re.match(rf"\s+\(({VERSION})(?:\s|\))", tail)
            if not config or identity in configured:
                raise ValueError(f"Unexpected configuration operation for {identity}.")
            configured[identity] = config[1]
            continue
        old_match = re.match(rf"\s+\[({VERSION})\]", tail)
        old = old_match[1] if old_match else DASH
        row = installed.get(identity)
        destination = ""
        if action == "Inst" and old_match and not row:
            # A binary may move between an architecture-specific build and 'all'.
            name, arch = identity.split(":")
            matches = [p for p in installed.values() if p.name == name and p.current == old
                       and "all" in (p.arch, arch)]
            if len(matches) == 1:
                row = matches[0]
                destination, identity = identity, row.identity
        if row and (row.held or not row.ready):
            raise ValueError(f"{identity} is held or incomplete. Resolve it in a terminal.")
        if identity in changes:
            raise ValueError(f"Multiple operations for {identity}. Review the transaction manually.")
        if (row.current if row else DASH) != old:
            raise ValueError(f"The installed version of {identity} changed. Reload the list.")
        if action == "Remv":
            if operation != "autoremove" or row is None:
                raise ValueError("An upgrade would remove packages. No changes were applied.")
            changes[identity] = Change("Remove", identity, old, DASH)
        else:
            new = re.search(rf"\(({VERSION})(?:\s|\))", tail)
            if not new or operation == "autoremove":
                raise ValueError("Unexpected installation in the proposed transaction.")
            changes[identity] = Change("Upgrade" if row else "Install", identity, old, new[1], destination)
    counts = tuple(sum(c.action == a for c in changes.values()) for a in ("Upgrade", "Install", "Remove"))
    expected = {c.destination or c.identity: c.new for c in changes.values() if c.action != "Remove"}
    if len(summaries) != 1 or summaries[0] != counts or configured != expected:
        raise ValueError("APT's summary does not match the parsed operations. Review APT in a terminal.")
    for request in requests:
        identity, _, desired = request.partition("=")
        change = changes.get(identity)
        if not change or change.new != desired or change.action != "Upgrade":
            raise ValueError(f"APT did not confirm {request}. Check for updates again.")
    return Plan(operation, tuple(sorted(changes.values())), requests)


def merge_rows(installed: dict[str, Package], candidates: dict[str, Package], normal: Plan) -> list[Package]:
    """Keep held and deferred updates visible while selecting only normal APT proposals."""
    allowed = {(c.identity, c.new) for c in normal.changes if c.action == "Upgrade"}
    if allowed - {(p.identity, p.target) for p in candidates.values()}:
        raise ValueError("APT results changed during the scan. Reload the package list.")
    merged = installed.copy()
    for identity, row in candidates.items():
        if row.eligible and (identity, row.target) not in allowed:
            row = replace(row, kind="Deferred")
        merged[identity] = row
    return sorted(merged.values(), key=lambda p: (p.target == DASH, not p.eligible, p.identity))


def authorization(method: str) -> list[str]:
    """Delegate authentication to the operating system and keep credentials out of the GUI."""
    if os.geteuid() == 0:
        return []
    if method == "auto" and os.access(PKEXEC, os.X_OK):
        return [PKEXEC, "--disable-internal-agent"]
    if os.access(SUDO, os.X_OK):
        if os.environ.get("SUDO_ASKPASS"):
            return [SUDO, "-A", "--"]
        if sys.stdin and sys.stdin.isatty():
            return [SUDO, "--"]
        return [SUDO, "-n", "--"]
    raise RuntimeError("No authentication helper found. Install PolicyKit or use sudo from a terminal.")


def system_name() -> str:
    """Read the distribution's display name from the local OS release file."""
    try:
        return platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")
    except OSError:
        return "Linux"


class AptProcess:
    """Own one QProcess at a time and separate parsed command output from the display log."""

    def __init__(self, window):
        """Initialize an idle process owner with no pending credentials or callbacks."""
        self.window = window
        self.proc = None
        self.protected = self.cancelled = False
        self.done = None
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.tail = ""
        self.decoder = None
        self.live = False
        self.prefix = []

    def start(self, argv: list[str], done: Callable, *, privileged=False):
        """Launch a fixed argument list and report exactly one result, even on startup failure."""
        if self.proc is not None:
            raise RuntimeError("A package command is already running.")
        self.done = done
        self.protected = privileged
        self.cancelled = False
        self.window.sync()
        self.stdout, self.stderr = bytearray(), bytearray()
        self.tail = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.live = privileged
        self.prefix = []
        if privileged:
            if self.window.read_only or argv[0] != GET:
                done(False, "", "Read-only mode. No command was authorized.")
                return
            try:
                self.prefix = authorization(self.window.auth)
            except RuntimeError as exc:
                done(False, "", str(exc))
                return
            if self.prefix == [SUDO, "--"]:
                self.window.write("Check the launching terminal for a sudo prompt.", "warn")
        args = self.prefix + argv
        self.window.write("$ " + shlex.join(args), "cmd")
        env = QProcessEnvironment.systemEnvironment()
        for name, value in (("LC_ALL", "C"), ("LANG", "C"), ("LANGUAGE", "en"),
                            ("NO_COLOR", "1"), ("PAGER", "cat"), ("PATH", "/usr/sbin:/usr/bin:/sbin:/bin")):
            env.insert(name, value)
        proc = self.proc = QProcess(self.window)
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory("/")
        proc.setStandardInputFile(QProcess.nullDevice())
        proc.readyReadStandardOutput.connect(self.read_out)
        proc.readyReadStandardError.connect(self.read_err)
        proc.errorOccurred.connect(self.failed)
        proc.finished.connect(self.finished)
        if not privileged:
            timer = QTimer(proc)
            timer.setSingleShot(True)
            timer.timeout.connect(self.timeout)
            timer.start(180000)
        proc.start(args[0], args[1:])

    def read_out(self):
        """Buffer complete stdout for parsing and stream split UTF-8 lines during writes."""
        if self.proc is None:
            return
        block = bytes(self.proc.readAllStandardOutput())
        if self.live:
            self.stream(self.decoder.decode(block))
        else:
            self.stdout.extend(block)

    def stream(self, text, final=False):
        """Preserve partial lines across reads so progress events are never double-counted."""
        pieces = (self.tail + text.replace("\r", "\n")).split("\n")
        self.tail = "" if final else pieces.pop()
        for line in pieces:
            if line := clean(line).strip():
                self.window.write(line)
                self.window.tick(line)

    def read_err(self):
        """Collect diagnostic output independently so it cannot masquerade as package data."""
        if self.proc is not None:
            self.stderr.extend(bytes(self.proc.readAllStandardError()))

    def timeout(self):
        """Limit the duration of read-only probes without interrupting an APT transaction."""
        if self.proc and not self.protected:
            self.stderr.extend(b"\nThe local package check timed out.")
            self.proc.kill()

    def stop(self):
        """Cancel only unprivileged listing, verification or simulation work."""
        if self.proc and not self.protected:
            self.cancelled = True
            self.proc.kill()

    def failed(self, reason):
        """Complete a missing or unstartable executable even when Qt emits no finished signal."""
        if self.proc and reason == QProcess.ProcessError.FailedToStart:
            self.complete(False, "Cannot start " + self.proc.program() + ". " + self.proc.errorString())

    def finished(self, code, status):
        """Drain final output and treat crashes, denials and partial index downloads as failures."""
        if self.proc is None:
            return
        self.read_out()
        self.read_err()
        if self.live:
            self.stream(self.decoder.decode(b"", final=True), final=True)
        errors = clean(self.stderr.decode("utf-8", "replace")).strip()
        errors = errors.replace("WARNING: apt does not have a stable CLI interface. Use with caution in scripts.", "").strip()
        ok = status == QProcess.ExitStatus.NormalExit and code == 0
        if re.search(r"(?im)^(?:E:|W: (?:Failed to fetch|Some index files failed))", errors):
            ok = False
        if self.cancelled:
            ok, errors = False, "Canceled."
        elif self.prefix[:1] == [PKEXEC] and code in (126, 127):
            errors = ("Authentication canceled." if code == 126 else
                      "Authorization failed. Check the PolicyKit agent or launch from a terminal with --auth sudo.") + "\n" + errors
        elif not ok and code:
            errors = f"Command exited with code {code}.\n" + errors
        self.complete(ok, errors.strip())

    def complete(self, ok, detail):
        """Detach the old process before the next command starts and discard buffered bytes."""
        proc, self.proc = self.proc, None
        done, self.done = self.done, None
        for timer in proc.findChildren(QTimer):
            timer.stop()
        proc.deleteLater()
        text = self.stdout.decode("utf-8", "replace")
        self.stdout.clear()
        self.stderr.clear()
        self.protected = False
        if detail:
            self.window.write(detail, "warn" if ok or self.cancelled else "bad")
        done(ok, text, detail)


# ---- Visual components shared in style with PipLens and CargoLens ----
INK, MUTED, BORDER, ACCENT = "#202c3b", "#5f6d7e", "#d9dfe6", "#16764d"
COLORS = {  # Text and background colors for each change
    "Major": ("#b23440", "#fce8ea"), "Minor": ("#965500", "#fff0d6"),
    "Patch": ("#205eae", "#e5f0ff"), "Revision": ("#106a48", "#e0f4e9"),
    "Epoch": ("#933944", "#fce8ea"), "Upstream": ("#335981", "#e3f0fc"),
    "Updated": ("#23715e", "#dff5ee"), "Failed": ("#b23440", "#fce8ea"),
    "Running": ("#a84417", "#ffeadf"), UNKNOWN: ("#975300", "#fff0d6")
}
CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
STYLE = """
QMainWindow, QWidget#page { background:#f3f7f5; }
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
QPushButton#main { background:#13794c; color:white; border:1px solid #0e6e44;
    min-height:38px; padding:0 18px; }
QPushButton#main:hover { background:#0d6943; }
QPushButton#main:pressed { background:#095235; }
QPushButton#main:disabled { background:#bec6d0; border-color:#bec6d0; }
QPushButton#stop:enabled { color:#b52835; border-color:#e8b0b4; }
QPushButton#stop:enabled:hover { background:#fff0f1; }
QPushButton#flat { border:0; padding:0 9px; min-height:30px; }
QPushButton#tab { border-radius:0; border:0; border-bottom:3px solid transparent;
    color:#697689; padding:0 8px; min-height:48px; }
QPushButton#tab:checked { color:#096942; border-bottom:3px solid #148554; }
QPushButton:focus { border:1px solid #31a374; }
QCheckBox { spacing:8px; }
QCheckBox:disabled { color:#94a0af; }
QTableWidget { border:0; background:white; outline:0; }
QHeaderView::section { background:#f1f4f8; border:0; color:#566578;
    border-bottom:1px solid #e1e7ee; padding:0; }
QSplitter::handle { background:transparent; }
QSplitter::handle:hover { background:#d9dfe8; border-radius:4px; }
QProgressBar { background:#e6ebf1; border:0; }
QProgressBar::chunk { background:#21885e; }
QFrame#terminal { background:#162c26; border-radius:10px; }
QLabel#logTitle { color:#f0f5fa; }
QLabel#logInfo { color:#acbed1; }
QPushButton#logBtn { background:transparent; color:#c8d5e5; border:0;
    padding:0 9px; min-height:25px; font-weight:400; border-radius:4px; }
QPushButton#logBtn:hover { color:white; background:#354354; }
QPlainTextEdit { background:#162c26; color:#dce6f0; border:0;
    selection-background-color:#406188; selection-color:white; }
QLineEdit { border:1px solid #d2dae5; border-radius:6px; background:#fff;
    padding:0 9px; min-height:30px; color:#2b3e54; }
QLineEdit:focus { border-color:#59ae88; }
QLabel#badge { color:#126a45; background:#e2f5ea; border-radius:6px; padding:6px 10px; }
QLabel#stale { color:#925014; background:#fff0d5; border-radius:6px; padding:6px 10px; }
QPushButton#danger { background:#af3643; color:white; border-color:#9e2734; padding:0 16px; }
QPushButton#danger:hover { background:#972432; }
QPlainTextEdit#plan { background:#f3f7f5; color:#24382e; border:1px solid #d4e1d8; border-radius:6px; padding:10px; }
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
            stroke(p, "#37ac78", 1)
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
        state = entry.kind
        checked = entry.identity in w.selected
        dim = entry.eligible and not checked and state == entry.kind
        hover = opt.state & QStyle.StateFlag.State_MouseOver
        p.save()
        p.fillRect(rect, QColor("#effaf3" if hover and entry.eligible else
                               "#f5f7f9" if dim else "#ffffff"))
        p.setPen(QColor("#e9edf1"))
        p.drawLine(rect.bottomLeft(), rect.bottomRight())
        fg, bg = COLORS.get(state, (MUTED, "#eef1f5"))
        if entry.kind in ("Held", "Deferred", "Incomplete"):
            fg, bg = "#a04417", "#ffeadf"
        if dim:
            fg, bg = "#7a8899", "#e7ebf0"
        if col == 0:
            if entry.eligible and state not in ("Updated", "Failed", "Stopped"):
                s = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                checkmark(p, rect.center().x()-7, rect.center().y()-7, s,
                          w.valid and not w.busy())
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
            p.setFont(font(13 if col not in (6, 7) else 12, col == 1 or (col == 4 and checked),
                           col in (2, 4)))
            p.setPen(QColor("#8794a4" if dim else fg if col == 4 and entry.eligible else
                            INK if col == 1 else MUTED))
            if col == 7 and entry.security and not dim:
                p.setPen(QColor("#127245"))
                p.setFont(font(12, True))
            elide = Qt.TextElideMode.ElideMiddle if col in (2, 4) else Qt.TextElideMode.ElideRight
            text = p.fontMetrics().elidedText(index.data() or "", elide,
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


class Review(QDialog):
    """Display an exact APT transaction including automatically added dependencies."""

    def __init__(self, parent, plan: Plan, read_only=False):
        """Create a scrollable review with cancellation as the default action."""
        super().__init__(parent)
        self.setWindowTitle("Pacifica  ·  Review changes")
        self.resize(780, 450)
        self.setMinimumSize(530, 320)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        removing = plan.operation == "autoremove"
        count = len(plan.changes)
        title = "Review automatic removal" if removing else "Review upgrades"
        layout.addWidget(label(title, 19, True))
        if removing:
            detail = f"{count} to remove. APT reports that these packages are no longer required."
        else:
            other = count - len(plan.requests)
            detail = f"{len(plan.requests)} selected   /   {other} additional changes required by APT"
        note = label(detail, 13, name="muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        contents = QPlainTextEdit()
        contents.setObjectName("plan")
        contents.setReadOnly(True)
        contents.setFont(font(13, mono=True))
        contents.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        requested = {x.split("=", 1)[0] for x in plan.requests}
        lines = []
        for change in plan.changes:
            extra = "    [dependency]" if not removing and change.identity not in requested else ""
            lines.append(change.description() + extra)
        contents.setPlainText("\n".join(lines) + "\n\nCommand after approval\n" + shlex.join(plan.command(False)))
        layout.addWidget(contents, 1)
        hint = label("Read-only mode. No changes can be applied." if read_only else
                     "Review every entry. APT will recheck the plan before applying it to this system.", 13)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        actions = horizontal()
        actions.addStretch()
        cancel = button("Close" if read_only else "Cancel", self.reject)
        cancel.setDefault(True)
        actions.addWidget(cancel)
        if not read_only:
            approve = button("Remove packages" if removing else "Apply upgrades", self.accept,
                             "danger" if removing else "main")
            approve.setAutoDefault(False)
            actions.addWidget(approve)
        layout.addLayout(actions)
        cancel.setFocus()


class AptManager(QMainWindow):
    """Coordinate APT commands, immutable previews and the desktop package table."""

    def __init__(self, *, cached=False, read_only=False, auth="auto", auto_start=True):
        """Build the interface and queue the first refresh after the window becomes visible."""
        super().__init__()
        self.setWindowTitle("Pacifica 2.0")
        self.setWindowIcon(glyph("box"))
        self.setMinimumSize(940, 560)
        area = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1150, max(940, area.width()-30)), min(820, max(560, area.height()-60)))
        self.auth = auth
        self.redirected = any(os.environ.get(k) for k in ("APT_CONFIG", "DPKG_ROOT", "DPKG_ADMINDIR"))
        self.read_only = read_only or self.redirected
        self.runner = AptProcess(self)
        self.stage = ""
        self.valid = self.closing = False
        self.rows: list[Package] = []
        self.selected = set()
        self.inventory = {}
        self.candidates = {}
        self.filter_mode = "updates"
        self.plan = None
        self.completed = set()
        self.message = "Checking local packages…"
        self.last_refresh = ""
        self.summary = ""
        self.stale = False
        page = QWidget()
        page.setObjectName("page")
        self.setCentralWidget(page)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self.build_header())
        body = QVBoxLayout()
        body.setContentsMargins(24, 14, 24, 18)
        body.setSpacing(12)
        body.addWidget(self.build_overview())
        self.split = QSplitter(Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(14)
        self.split.addWidget(self.build_table())
        self.split.addWidget(self.build_log())
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        self.split.setSizes([480, 145])
        body.addWidget(self.split, 1)
        outer.addLayout(body, 1)
        self.setStyleSheet(STYLE)
        self.shortcuts = []
        for sequence, slot in [
            ("F5", self.check), ("Ctrl+R", self.reload), ("Ctrl+F", self.search.setFocus)
        ]:
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.activated.connect(slot)
            self.shortcuts.append(shortcut)
        self.space = QShortcut(QKeySequence("Space"), self.table)
        self.space.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.space.activated.connect(lambda: self.toggle(self.table.currentRow()))
        self.updates_tab.setFocus()
        if self.redirected:
            self.write("Custom APT or dpkg paths detected. Using read-only mode.", "warn")
        self.sync()
        if auto_start:
            QTimer.singleShot(0, self.reload if cached or self.read_only else self.check)

    def build_header(self):
        """Place desktop identity and the two distinct refresh actions in the header."""
        bar = QFrame()
        bar.setObjectName("bar")
        row = horizontal(bar, (25, 15, 25, 15), 11)
        logo = QLabel()
        logo.setPixmap(glyph("box").pixmap(36, 36))
        row.addWidget(logo)
        row.addWidget(label("Pacifica", 23, True))
        row.addWidget(label("v2.0", 12, True, "muted"))
        row.addSpacing(10)
        divider = QFrame()
        divider.setObjectName("rule")
        divider.setFixedSize(1, 23)
        row.addWidget(divider)
        self.system = label(system_name(), 13, True, "muted")
        self.system.setToolTip(self.system.text())
        row.addWidget(self.system)
        row.addStretch()
        self.reload_btn = button("Reload list", self.reload, "flat")
        self.reload_btn.setToolTip("Read the local package indexes without downloading anything (Ctrl+R).")
        self.refresh_btn = button(" Check for updates", self.check, icon=glyph("refresh", "#16764d"))
        self.refresh_btn.setToolTip("Refresh the APT indexes and reload the package list (F5).")
        row.addWidget(self.reload_btn)
        row.addWidget(self.refresh_btn)
        return bar

    def build_overview(self):
        """Show index freshness, session permissions, reboot hints and the cleanup action."""
        panel = QFrame()
        panel.setObjectName("targetPanel")
        row = horizontal(panel, (18, 12, 16, 12), 14)
        info = QVBoxLayout()
        info.setSpacing(4)
        self.overview = label("APT package manager", 15, True)
        self.index_label = label("Reading local package information…", 12, name="muted")
        info.addWidget(self.overview)
        info.addWidget(self.index_label)
        row.addLayout(info, 1)
        self.reboot = label("Restart required", 12, True, "stale")
        self.reboot.setToolTip("The system has created /run/reboot-required.")
        row.addWidget(self.reboot)
        self.mode = label("Read only" if self.read_only else "Local indexes", 12, True, "badge")
        row.addWidget(self.mode)
        self.remove_btn = button("Check autoremove…", self.autoremove)
        self.remove_btn.setToolTip("Simulate apt-get autoremove and review packages before removing anything.")
        row.addWidget(self.remove_btn)
        return panel

    def build_table(self):
        """Build the package filters, selectable table, empty state, progress bar and update controls."""
        panel = QFrame()
        panel.setObjectName("panel")
        box = QVBoxLayout(panel)
        box.setContentsMargins(1, 1, 1, 1)
        box.setSpacing(0)
        tools = horizontal(margins=(16, 3, 12, 0), gap=8)
        self.updates_tab = button("Updates", lambda: self.view("updates"), "tab")
        self.all_tab = button("All", lambda: self.view("all"), "tab")
        self.security_tab = button("Security", lambda: self.view("security"), "tab")
        self.security_tab.setToolTip("Filter by security archive labels. This is not a vulnerability scan.")
        for tab in [self.updates_tab, self.security_tab, self.all_tab]:
            tab.setCheckable(True)
            tab.setFont(font(14, True))
            tools.addWidget(tab)
        self.updates_tab.setChecked(True)
        tools.addStretch()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Package or archive")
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
        self.exclude.setToolTip("Deselect changes to the leading upstream number or Debian epoch.")
        tools.addWidget(self.all_btn)
        tools.addWidget(self.none_btn)
        rule = QFrame()
        rule.setObjectName("rule")
        rule.setFixedSize(1, 17)
        tools.addWidget(rule)
        tools.addWidget(self.exclude)
        box.addLayout(tools)

        t = self.table = QTableWidget(0, 8)
        t.setFrameShape(QFrame.Shape.NoFrame)
        t.setHorizontalHeaderLabels(["", "Package", "Installed", "", "Candidate", "Change", "Arch", "Archive"])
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
        for col, width in enumerate([56, 0, 162, 24, 162, 110, 80, 150]):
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
        self.counter = label("", 12, False, "muted")
        actions.addSpacing(5)
        actions.addWidget(self.counter)
        actions.addStretch()
        self.stop_btn = button(" Stop", self.stop, "stop", glyph("stop", "#b73640"))
        self.stop_btn.setMinimumHeight(38)
        self.update_btn = button("Review upgrades", self.upgrade, "main", glyph("up", "white"))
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
        icon.setPixmap(glyph("terminal", "#83d9b1").pixmap(19, 19))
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
        """Fit the empty-state message to the visible table area after a resize."""
        if event.type() == QEvent.Type.Resize and obj == self.table.viewport():
            self.placeholder.setGeometry(obj.rect().adjusted(18, 0, -18, 0))
        return super().eventFilter(obj, event)

    def copy_log(self):
        """Copy the current log text, including timestamps, to the system clipboard."""
        QApplication.clipboard().setText(self.log.toPlainText())

    def write(self, text, level="raw"):
        """Append a timestamped log entry and follow it only if the reader was already at the bottom."""
        colors = {"cmd": "#95e0bc", "ok": "#80d9bd", "warn": "#ffcb7c",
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
        """Return whether a check, dialog, authorization or live operation owns the interface."""
        return bool(self.stage)

    def view(self, mode):
        """Select updates, security-labeled candidates or the entire installed inventory."""
        self.filter_mode = mode
        self.updates_tab.setChecked(mode == "updates")
        self.security_tab.setChecked(mode == "security")
        self.all_tab.setChecked(mode == "all")
        self.filter_rows()

    def filter_rows(self, *_):
        """Filter the current inventory while retaining selections made on other tabs."""
        term = self.search.text().strip().casefold()
        self.visible = set()
        count = 0
        for i, row in enumerate(self.rows):
            include = (self.filter_mode == "all" or
                       (row.target != DASH and (self.filter_mode == "updates" or row.security)))
            show = include and term in f"{row.identity} {row.origin}".casefold()
            self.table.setRowHidden(i, not show)
            if show:
                count += 1
                if row.eligible:
                    self.visible.add(row.identity)
        self.displayed = count
        self.sync()

    def choose(self, mode):
        """Apply bulk selection to visible candidates or clear all selected rows."""
        if self.busy() or not self.valid:
            return
        if mode == "all":
            self.selected.update(self.visible)
        elif mode == "visible_none":
            self.selected.difference_update(self.visible)
        elif mode == "none":
            self.selected.clear()
        else:
            self.selected.difference_update(p.identity for p in self.rows if p.kind in ("Major", "Epoch"))
        self.sync()

    def toggle(self, index):
        """Toggle a single eligible architecture-specific package by click or Space."""
        if self.busy() or not self.valid or not 0 <= index < len(self.rows):
            return
        identity = self.rows[index].identity
        if identity in self.visible:
            self.selected.symmetric_difference_update([identity])
            self.sync()

    def populate(self, rows):
        """Fill the table with a consistent snapshot and preserve unchanged user exclusions."""
        omitted = {(p.identity, p.current, p.target) for p in self.rows
                   if p.eligible and p.identity not in self.selected}
        self.rows = rows
        self.valid = True
        self.selected = {p.identity for p in rows
                         if p.eligible and (p.identity, p.current, p.target) not in omitted}
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(0)
        self.table.setRowCount(len(rows))
        for i, p in enumerate(rows):
            tip = f"{p.identity}   {p.current}"
            if p.target != DASH:
                tip += f" → {p.target}\nArchive: {p.origin}"
            if p.held:
                tip += "\nHeld by dpkg. Pacifica will not change this package."
            elif p.kind == "Deferred":
                tip += "\nAPT did not propose this version in a normal upgrade."
            for j, value in enumerate(["", p.name, p.current, "", p.target, p.kind, p.arch, p.origin]):
                item = QTableWidgetItem(value)
                item.setToolTip(tip)
                self.table.setItem(i, j, item)
        self.table.setUpdatesEnabled(True)
        self.message = "No update candidates in the current local indexes."
        self.filter_rows()

    def sync(self):
        """Synchronize controls and counts without enabling work against stale results."""
        busy = self.busy()
        active = self.valid and not busy
        visible = getattr(self, "visible", set())
        marked = len(self.selected & visible)
        hidden = len(self.selected - visible)
        pending = sum(p.target != DASH for p in self.rows)
        security = sum(p.target != DASH and p.security for p in self.rows)
        self.updates_tab.setText(f"Updates   {pending}")
        self.security_tab.setText(f"Security   {security}")
        self.all_tab.setText(f"All   {len(self.rows):,}")
        self.master.setCheckState(Qt.CheckState.Unchecked if not marked else
                                  Qt.CheckState.Checked if marked == len(visible) else Qt.CheckState.PartiallyChecked)
        self.master.setEnabled(active and bool(visible))
        self.all_btn.setEnabled(active and marked < len(visible))
        self.none_btn.setEnabled(active and bool(self.selected))
        self.exclude.setEnabled(active and any(
            p.kind in ("Major", "Epoch") and p.identity in self.selected for p in self.rows))
        self.reload_btn.setEnabled(not busy)
        self.refresh_btn.setEnabled(not busy and not self.read_only)
        self.remove_btn.setEnabled(active)
        self.auto.setEnabled(not busy and not self.read_only)
        self.stop_btn.setEnabled(self.stage in ("inventory", "listing", "resolving", "preview", "recheck")
                                 and not self.runner.cancelled)
        self.stop_btn.setToolTip("Only read-only checks can be stopped.")
        self.counter.setText(f"{hidden} selected outside this view" if hidden else "")
        self.update_btn.setEnabled(active and bool(self.selected))
        self.update_btn.setText(" Review upgrades" + (f" ({len(self.selected)})" if self.selected else ""))
        self.reboot.setVisible(Path("/run/reboot-required").exists())
        placeholder = self.message
        if self.valid and self.search.text().strip():
            placeholder = "No matches. Try another package or archive name."
        elif self.valid and self.filter_mode == "security":
            placeholder = "No candidates with security archive labels."
        self.placeholder.setText(placeholder)
        self.placeholder.setVisible(not getattr(self, "displayed", 0))
        self.table.viewport().update()

    def phase(self, stage, text):
        """Advance to one named stage and show indeterminate progress until dpkg starts."""
        self.stage = stage
        self.status.setText(text)
        self.progress.setVisible(bool(stage) and stage != "review")
        self.progress.setRange(0, 0 if stage else 1)
        self.sync()

    def tick(self, line):
        """Count unique unpack, setup and removal events from complete log lines."""
        if self.stage != "apply" or not self.plan:
            return
        m = re.match(r"^(Unpacking|Setting up|Removing) (\S+)", line)
        if not m:
            return
        self.completed.add(m.groups())
        total = sum(1 if c.action == "Remove" else 2 for c in self.plan.changes)
        self.progress.setRange(0, total)
        self.progress.setValue(min(total, len(self.completed)))
        self.status.setText(f"{m[1]} {m[2]}…")

    def check(self):
        """Refresh indexes once and report any fallback to the local cache explicitly."""
        if self.busy() or self.closing:
            return
        if self.read_only:
            self.reload()
            return
        self.valid = False
        self.phase("indexes", "Refreshing package indexes…")
        self.index_label.setText("Refreshing package indexes…")
        self.runner.start(UPDATE_CMD, self.indexes_finished, privileged=True)

    def indexes_finished(self, ok, output, detail):
        """Distinguish a successful download from a canceled or partially failed refresh."""
        self.stale = not ok
        if ok:
            self.last_refresh = time.strftime("%H:%M:%S")
            self.write("Package indexes refreshed.", "ok")
        else:
            self.write("Index refresh failed or was canceled. Displaying cached results only.", "warn")
        self.begin_scan()

    def reload(self):
        """Read the local package database without requesting administrator access."""
        if not self.busy() and not self.closing:
            self.begin_scan()

    def begin_scan(self):
        """Start an unprivileged dpkg snapshot, discarding authorization from the last action."""
        self.valid = False
        self.message = "Reading installed packages…"
        self.index_label.setText("Reading installed versions and APT candidates…")
        self.phase("inventory", self.message)
        self.runner.start(QUERY_CMD, self.got_inventory)

    def scan_failure(self, reason):
        """Remove stale action targets and report errors separately from an empty update list."""
        self.inventory, self.candidates = {}, {}
        self.rows, self.selected, self.visible = [], set(), set()
        self.valid, self.displayed = False, 0
        self.summary = ""
        self.table.setRowCount(0)
        self.message = "Check canceled." if self.runner.cancelled else "Check failed. See the activity log."
        self.overview.setText("Package list unavailable")
        self.index_label.setText("Reload the local list or check for updates again.")
        if reason:
            self.write(reason, "warn" if self.runner.cancelled else "bad")
        self.finish(self.message)

    def got_inventory(self, ok, output, detail):
        """Proceed to apt list only after a complete dpkg inventory is available."""
        if not ok:
            self.scan_failure("Could not read installed packages.")
            return
        try:
            self.inventory = read_inventory(output)
        except ValueError as exc:
            self.scan_failure(str(exc))
            return
        self.phase("listing", "Reading available versions…")
        self.runner.start(LIST_CMD, self.got_candidates)

    def got_candidates(self, ok, output, detail):
        """Parse local candidates and check what APT would normally upgrade without removals."""
        if not ok:
            self.scan_failure("Could not retrieve APT candidates.")
            return
        try:
            self.candidates = read_candidates(output, self.inventory)
        except ValueError as exc:
            self.scan_failure(str(exc))
            return
        self.phase("resolving", "Checking holds and dependencies…")
        self.runner.start(SCAN_CMD, self.resolved)

    def resolved(self, ok, output, detail):
        """Publish one coherent inventory and explain held, deferred and cached results."""
        if not ok:
            self.scan_failure("APT could not resolve a normal upgrade.")
            return
        try:
            normal = read_plan(output, self.inventory, "scan")
            rows = merge_rows(self.inventory, self.candidates, normal)
        except ValueError as exc:
            self.scan_failure(str(exc))
            return
        self.populate(rows)
        count = sum(row.eligible for row in rows)
        skipped = len(self.candidates) - count
        self.overview.setText(f"{len(rows):,} installed    ·    {count} available    ·    {skipped} held or deferred")
        if self.stale:
            self.index_label.setText("Index refresh failed. These results may be out of date.")
        elif self.last_refresh:
            self.index_label.setText("Indexes refreshed at " + self.last_refresh + "    ·    Local package list verified")
        else:
            self.index_label.setText("Using local indexes. The last download time is unknown.")
        self.mode.setText("Read only" if self.read_only else "Cached" if self.stale or not self.last_refresh else "Indexes refreshed")
        self.mode.setObjectName("stale" if self.stale else "badge")
        self.mode.style().unpolish(self.mode)
        self.mode.style().polish(self.mode)
        self.write(self.overview.text(), "warn" if self.stale else "ok")
        self.finish(self.summary or ("Check complete" if not self.stale else "Cached results"))
        self.summary = ""

    def upgrade(self):
        """Request a dry run for the chosen architecture and candidate version of each row."""
        if self.busy() or not self.valid:
            return
        requests = tuple(p.request for p in self.rows if p.identity in self.selected and p.eligible)
        if requests:
            self.preview(Plan("upgrade", (), requests))

    def autoremove(self):
        """Inspect APT's automatic removal list without administrator access."""
        if not self.busy() and self.valid:
            self.preview(Plan("autoremove", ()))

    def preview(self, plan, recheck=False):
        """Run a fresh simulation either for review or to verify the accepted plan."""
        self.plan = plan
        self.phase("recheck" if recheck else "preview",
                   "Verifying the approved changes…" if recheck else "Simulating package changes…")
        self.runner.start(plan.command(), self.preview_finished)

    def preview_finished(self, ok, output, detail):
        """Require a parsed, confirmed and unchanged preview before a privileged transaction."""
        if not ok or self.closing:
            self.finish("Canceled" if self.runner.cancelled else "Simulation failed")
            return
        prior = self.plan
        try:
            proposed = read_plan(output, self.inventory, prior.operation, prior.requests)
        except ValueError as exc:
            self.write(str(exc), "bad")
            self.finish("Review unavailable. Reload the list.")
            return
        if self.stage == "recheck":
            if proposed != prior or self.read_only:
                self.valid = False
                self.write("The plan changed or access is read-only. No changes were applied.", "bad")
                self.finish("Reload before continuing")
                return
            self.completed.clear()
            self.valid = False
            self.phase("apply", "Applying reviewed changes…")
            self.runner.start(proposed.command(False), self.applied, privileged=True)
            return
        if not proposed.changes:
            self.write("No packages are eligible for automatic removal.", "ok")
            self.finish("Nothing to remove")
            return
        self.phase("review", "Review proposed changes")
        unit = "change" if len(proposed.changes) == 1 else "changes"
        self.write(f"APT proposed {len(proposed.changes)} package {unit}.", "raw")
        accepted = Review(self, proposed, self.read_only).exec() == QDialog.DialogCode.Accepted
        if accepted and not self.read_only and not self.closing:
            self.preview(proposed, recheck=True)
        else:
            self.finish("No changes applied")

    def applied(self, ok, output, detail):
        """Verify successful changes and invalidate any snapshot left by an interrupted command."""
        if not ok:
            self.valid = False
            self.summary = "Transaction failed or canceled. See the log."
            self.write("APT may have made partial changes. Reloading local state.", "warn")
            self.begin_scan()
            return
        self.phase("verify", "Verifying package versions…")
        self.runner.start(QUERY_CMD, self.verified)

    def verified(self, ok, output, detail):
        """Report success only after matching every changed package against the dpkg database."""
        failed = []
        if ok:
            try:
                failed = self.plan.verify(read_inventory(output))
            except ValueError as exc:
                self.write(str(exc), "bad")
                ok = False
        if not ok or failed:
            result = "Verification failed. Review the activity log."
            self.write("Could not verify installed state. " + ", ".join(failed), "bad")
        else:
            unit = "change" if len(self.plan.changes) == 1 else "changes"
            result = f"Verified {len(self.plan.changes)} package {unit}."
            self.write(result, "ok")
        if self.auto.isChecked() or not ok or failed or self.plan.operation == "autoremove":
            self.summary = result
            self.begin_scan()
        else:
            self.valid = False
            self.selected.clear()
            self.index_label.setText("Reload the list before making further changes.")
            self.overview.setText("Previous snapshot    ·    Reload required")
            self.finish(result)

    def finish(self, status):
        """Clear transaction state before accepting another action or a deferred close."""
        self.plan = None
        self.phase("", status)
        if self.closing:
            self.close()

    def stop(self):
        """Stop read-only work without sending termination signals to a live package manager."""
        if self.stop_btn.isEnabled():
            self.runner.stop()
            self.stop_btn.setEnabled(False)
            self.status.setText("Canceling…")

    def closeEvent(self, event):
        """Keep the GUI alive during system writes and close after pending probes stop."""
        if self.stage in ("apply", "indexes", "verify", "review"):
            self.status.setText("Wait for the current operation to finish before closing.")
            event.ignore()
        elif self.busy():
            self.closing = True
            self.runner.stop()
            event.ignore()
        else:
            event.accept()


def make_app():
    """Create the English desktop application using a predictable palette and font."""
    QLocale.setDefault(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
    app = QApplication(sys.argv)
    app.setApplicationName("Pacifica")
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())
    base = QFont()
    base.setFamilies(["Inter", "Noto Sans", "Ubuntu", "DejaVu Sans", app.font().family()])
    base.setPixelSize(13)
    app.setFont(base)
    return app


def main():
    """Parse startup and authentication preferences and enter the Qt event loop."""
    parser = argparse.ArgumentParser(description="Pacifica 2.0 — APT package manager for Debian and Ubuntu.")
    parser.add_argument("--cached", action="store_true", help="Start from local indexes without refreshing them")
    parser.add_argument("--read-only", action="store_true", help="Allow checks and simulations without system writes")
    parser.add_argument("--auth", choices=["auto", "sudo"], default="auto",
                        help="Prefer PolicyKit or use sudo from the launching terminal")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Pacifica requires Linux with APT and dpkg.")
    app = make_app()
    window = AptManager(cached=args.cached, read_only=args.read_only, auth=args.auth)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
