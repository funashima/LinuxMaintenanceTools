#!/usr/bin/env python3
"""NvimLens 1.0 — manage official Neovim releases on Linux x86_64.

Python 3.10+ and PyQt6. Start with: python3 NvimLens.py
An existing --root DIRECTORY other than /opt is always unprivileged.
Use --offline to skip the initial GitHub request. F5 requests a fresh check.
Only the standard-library section below is sent to the administrative process.
Never run this GUI with sudo. No GitHub token, shell, or stored password is used.
"""
from __future__ import annotations

# BEGIN FILESYSTEM HELPER
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
from contextlib import suppress
from pathlib import Path

BASE = "nvim-linux-x86_64"
OPT = Path("/opt")
NUMBER = r"(?:0|[1-9][0-9]{0,8})"
VERSION_RE = re.compile(rf"{NUMBER}\.{NUMBER}\.{NUMBER}")
# Nightly is a moving tag. The asset ID identifies one immutable inventory entry.
NIGHTLY_RE = re.compile(r"nightly-[0-9]{8}-[1-9][0-9]{0,19}")
ENTRY_RE = re.compile(rf"(?:{VERSION_RE.pattern}|{NIGHTLY_RE.pattern})")
DIR_RE = re.compile(rf"{BASE}_({ENTRY_RE.pattern})")
ARCHIVE_LIMIT = 96 * 1024 * 1024
TAR_LIMIT = 384 * 1024 * 1024


def version_dir(root, version):
    """Derive a direct child only from a release number or a pinned nightly ID."""
    if not isinstance(version, str) or not ENTRY_RE.fullmatch(version):
        raise ValueError("Invalid release number.")
    return root / (BASE + "_" + version)


def read_link(root):
    """Return the exact symlink text for compare-before-change, or None if absent."""
    link = root / BASE
    try:
        return os.readlink(link)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"Cannot manage {link}. It must be a symlink or absent. {exc}") from exc


def link_version(root, raw):
    """Accept only a direct relative name or an absolute child of this root."""
    if raw is None:
        return None
    target = Path(raw)
    if not target.is_absolute():
        target = root / target
    match = DIR_RE.fullmatch(target.name)
    if target.parent != root or not match:
        raise ValueError(f"Unmanaged link target: {raw}. Check {root / BASE} manually.")
    return match[1]


def valid_tree(path):
    """Recognize the release layout without running executables or following links."""
    try:
        for child in (path, path / "bin", path / "share", path / "share/nvim",
                      path / "share/nvim/runtime"):
            if not stat.S_ISDIR(child.lstat().st_mode):
                return False
        binary = (path / "bin/nvim").lstat()
        return (stat.S_ISREG(binary.st_mode) and bool(binary.st_mode & 0o111)
                and binary.st_size > 0)
    except OSError:
        return False


def unpack_verified(stream, digest, area):
    """Verify a bounded snapshot and expand only plain files and directories.

    The caller supplies a private staging directory on the destination filesystem.
    Archive names, owner IDs, special bits and link targets are never trusted.
    """
    if stream is None or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("A verified download and a SHA-256 digest are required.")
    data = stream.read(ARCHIVE_LIMIT + 1)
    if len(data) > ARCHIVE_LIMIT or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Archive size limit or SHA-256 check failed.")
    # Bound the *entire* tar including headers and extended metadata, and check gzip CRC.
    with tempfile.TemporaryFile(dir=area) as raw, gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
        while chunk := gz.read(1024 * 1024):
            if raw.tell() + len(chunk) > TAR_LIMIT:
                raise ValueError("Uncompressed archive is too large.")
            raw.write(chunk)
        raw.seek(0)
        total = 0
        with tarfile.open(fileobj=raw, mode="r:") as archive:
            for count, entry in enumerate(archive, 1):
                parts = Path(entry.name).parts
                if (count > 30000 or not parts or parts[0] != BASE or ".." in parts
                        or len(parts) > 64 or (len(parts) > 1 and
                        parts[1] not in {"bin", "lib", "share"})):
                    raise ValueError(f"Unexpected archive member: {entry.name[:160]}")
                dest = area.joinpath(*parts)
                if entry.isdir():
                    dest.mkdir(mode=0o755, parents=True, exist_ok=True)
                    continue
                total += entry.size
                if (entry.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or entry.issparse()
                        or entry.size < 0 or total > TAR_LIMIT):
                    raise ValueError(f"Unsupported archive member: {entry.name[:160]}")
                dest.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                with archive.extractfile(entry) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out, 256 * 1024)
                    os.fchmod(out.fileno(), 0o755 if entry.mode & 0o111 else 0o644)
    unpacked = area / BASE
    if not valid_tree(unpacked):
        raise ValueError("Missing a usable bin/nvim or share/nvim/runtime in the archive.")
    return unpacked


def has_mount(path):
    """Refuse to recurse through a mount, including a bind mount, on Linux."""
    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as mounts:
        for line in mounts:
            field = line.split(" ")[4]
            mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), field))
            if path == mount or path in mount.parents:
                return True
    return False


def running_binaries():
    """Collect observable running executable inodes. Never start a local nvim."""
    result = set()
    for pid in Path("/proc").iterdir():
        if pid.name.isdecimal():
            with suppress(OSError):
                info = (pid / "exe").stat()
                result.add((info.st_dev, info.st_ino))
    return result


def guard_removal(path, running):
    """Check real directories, active processes, and mounted subtrees before removal."""
    if (not valid_tree(path) or not shutil.rmtree.avoids_symlink_attacks
            or has_mount(path)):
        raise ValueError(f"Cannot safely remove {path}. Check its layout and mount points.")
    info = (path / "bin/nvim").lstat()
    if (info.st_dev, info.st_ino) in running:
        raise ValueError(f"{path.name} is still running. Close those sessions first.")


def manage(root, action, versions, expected, digest="", stream=None):
    """Perform one confirmed operation. Serialize cooperating instances on a directory FD."""
    if action not in ("install", "activate", "switch", "remove"):
        raise ValueError("Unknown action.")
    if (not isinstance(versions, list) or not 1 <= len(versions) <= 256
            or len(set(versions)) != len(versions) or (action != "remove" and len(versions) != 1)):
        raise ValueError("Invalid selection.")
    paths = [version_dir(root, v) for v in versions]
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another operation is in progress. Refresh and try again.") from None

        def unchanged():
            if read_link(root) != expected:
                raise RuntimeError("The active link changed. Refresh and review the selection.")

        unchanged()
        active = link_version(root, expected)
        if action == "install" and active in versions and not os.path.lexists(paths[0]):
            raise ValueError("This would restore a dangling active link. Confirm activation explicitly.")
        if action == "remove":
            if not active or active in versions or not valid_tree(version_dir(root, active)):
                raise ValueError("Removal requires a healthy active version outside the selection.")
            running = running_binaries()
            for path in paths:
                guard_removal(path, running)
            for path in paths:
                unchanged()
                if not valid_tree(version_dir(root, active)):
                    raise ValueError("The active installation has changed.")
                guard_removal(path, running_binaries())
                shutil.rmtree(path)
            return

        dest = paths[0]
        with tempfile.TemporaryDirectory(dir=root, prefix=".nvimlens-") as private:
            area = Path(private)
            if action in ("install", "activate"):
                if os.path.lexists(dest):
                    raise FileExistsError(f"Already exists: {dest}. No files were overwritten.")
                unpacked = unpack_verified(stream, digest, area)
                unchanged()
                if os.path.lexists(dest):
                    raise FileExistsError(f"Already exists: {dest}.")
                os.rename(unpacked, dest)
            if action in ("switch", "activate"):
                if not valid_tree(dest):
                    raise ValueError(f"Not a complete installation: {dest}.")
                temporary = area / "link"
                temporary.symlink_to(dest.name)
                unchanged()
                os.replace(temporary, root / BASE)
    finally:
        os.close(fd)


def helper_main():
    """Narrow command line for a separate isolated Python, without Qt or networking."""
    os.umask(0o022)
    action, root_name, versions, expected, digest = sys.argv[1:]
    root = Path(root_name)
    if not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError("The installation root must be an existing, canonical directory.")
    if os.geteuid() == 0:
        info = root.lstat()
        if root != OPT or info.st_uid != 0 or info.st_mode & 0o022:
            raise ValueError("Administrative changes require a root-owned, protected /opt.")
    manage(root, action, json.loads(versions), json.loads(expected), digest, sys.stdin.buffer)
# END FILESYSTEM HELPER


# Capture only the fixed stdlib code at startup. Do not run a user-writable script
# by pathname after authentication. No UI values are interpolated into this code.
_SOURCE = Path(__file__).read_text(encoding="utf-8")
HELPER_CODE = "# NvimLens filesystem helper\n" + _SOURCE.split("# BEGIN FILESYSTEM HELPER\n", 1)[1].split(
    "# END FILESYSTEM HELPER\n", 1)[0] + """
try:
    helper_main()
except Exception as exc:
    print(str(exc) or type(exc).__name__, file=sys.stderr)
    sys.exit(1)
"""
del _SOURCE

import argparse
import platform
import pwd
import subprocess
import threading
import time
from dataclasses import dataclass


class Cancelled(Exception):
    """The user cancelled a read-only operation or an authentication dialog."""


def semver(text):
    """Compare numeric components, so 0.12.10 sorts above 0.12.9."""
    return tuple(map(int, text.split(".")))


@dataclass(frozen=True)
class Local:
    version: str
    owner: str
    valid: bool
    date: str


@dataclass
class Inventory:
    entries: dict[str, Local]
    raw: str | None = None
    active: str | None = None
    error: str = ""

    @property
    def healthy(self):
        return bool(self.active in self.entries and self.entries[self.active].valid and not self.error)


def scan(root):
    """Respect mixed ownership. A malformed entry is visible but never actionable."""
    result = Inventory({})
    try:
        for path in root.iterdir():
            match = DIR_RE.fullmatch(path.name)
            if match is None:
                continue
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            try:
                owner = pwd.getpwuid(info.st_uid).pw_name
            except KeyError:
                owner = str(info.st_uid)
            date = time.strftime("%Y-%m-%d", time.localtime(info.st_mtime))
            valid = valid_tree(path) and os.access(path / "bin/nvim", os.X_OK)
            result.entries[match[1]] = Local(match[1], owner, valid, date)
        result.raw = read_link(root)
        result.active = link_version(root, result.raw)
    except (OSError, ValueError) as exc:
        result.error = str(exc)
    return result


def apply_change(root, action, versions, expected, digest="", archive=None, auth="pkexec"):
    """Run the same helper in isolated Python for both real and test installations."""
    prefix = []
    if root == OPT:
        if auth == "sudo":
            prefix = ["/usr/bin/sudo", "-n", "--"]
        else:
            prefix = ["/usr/bin/pkexec", "--disable-internal-agent"]
        if not os.access(prefix[0], os.X_OK):
            raise RuntimeError(f"{prefix[0]} is missing. Install it or see the authentication options in --help.")
    python = "/usr/bin/python3" if root == OPT else sys.executable
    command = prefix + [python, "-I", "-S", "-c", HELPER_CODE, action, str(root),
                        json.dumps(versions), json.dumps(expected), digest]
    # The helper sees only the already-open file as stdin. It cannot open an
    # arbitrary user-supplied archive path as root, and it checks the digest again.
    with (archive or Path(os.devnull)).open("rb") as source:
        result = subprocess.run(command, stdin=source, capture_output=True, check=False, cwd="/",
                                text=True, encoding="utf-8", errors="replace")
    if not result.returncode:
        return
    if prefix and auth == "pkexec" and result.returncode == 126:
        raise Cancelled()
    message = result.stderr.strip()[-1500:] or f"Helper exited with code {result.returncode}."
    if prefix and auth == "pkexec" and result.returncode == 127:
        message = "Authorization failed. Check your desktop polkit agent. " + message
    if prefix and auth == "sudo" and result.returncode == 1:
        message += "\nIf sudo needs authentication, run sudo -v in the launching terminal and retry."
    raise RuntimeError(message)


def nightly(v):
    return bool(v and NIGHTLY_RE.fullmatch(v))


def build_key(v):
    """Newest nightly first, followed by stable versions in numeric order."""
    if nightly(v):
        _, day, asset = v.split("-")
        return 1, int(day), int(asset)
    return (0, *semver(v))


def short_name(v):
    return "nightly" if nightly(v) else v or "—"


def build_label(v):
    if nightly(v):
        _, d, asset = v.split("-")
        return f"nightly {d[:4]}-{d[4:6]}-{d[6:]} (asset {asset})"
    return v or "none"


# ---------- GitHub release discovery and verification ----------
import urllib.error
import urllib.parse
import urllib.request


_NVIM_API = "https://api.github.com/repos/neovim/neovim/releases?per_page=100"
_NVIM_ASSET = BASE + ".tar.gz"
_NVIM_TAG = re.compile(rf"v({VERSION_RE.pattern})")
_NVIM_HASH = re.compile(r"[0-9a-f]{64}")
_NVIM_MAX_ASSET = ARCHIVE_LIMIT
_NVIM_NIGHTLY_API = "https://api.github.com/repos/neovim/neovim/releases/tags/nightly"
_NVIM_NIGHTLY_ID = NIGHTLY_RE


@dataclass(frozen=True)
class Release:
    """A numbered release or dated nightly paired with its Linux x86_64 tarball."""

    version: str
    published: str
    size: int
    sha256: str
    url: str


def _asset_url(version: str) -> str:
    tag = "nightly" if _NVIM_NIGHTLY_ID.fullmatch(version) else "v" + version
    return f"https://github.com/neovim/neovim/releases/download/{tag}/{_NVIM_ASSET}"


class _GitHubRedirect(urllib.request.HTTPRedirectHandler):
    """Allow a short redirect chain to GitHub's asset storage over TLS."""

    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        if target.scheme != "https" or target.netloc not in {
            "api.github.com", "github.com", "release-assets.githubusercontent.com",
            "objects.githubusercontent.com", "github-releases.githubusercontent.com",
        }:
            raise ValueError("Unexpected GitHub redirect. Download stopped.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _github_get(url, *, api=False):
    """Open an HTTPS response with normal certificate checks and a socket timeout."""
    accept = "application/vnd.github+json" if api else "application/octet-stream"
    req = urllib.request.Request(url, headers={"User-Agent": "NvimLens/1.0", "Accept": accept})
    try:
        response = urllib.request.build_opener(_GitHubRedirect()).open(req, timeout=25)
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code == 429 or (exc.code == 403 and exc.headers.get("X-RateLimit-Remaining") == "0"):
            raise RuntimeError("GitHub rate limit reached. Try again later.") from None
        raise RuntimeError(f"GitHub returned HTTP {exc.code}. Refresh and try again.") from None
    if response.status != 200:
        response.close()
        raise RuntimeError(f"Unexpected response from GitHub (HTTP {response.status}).")
    return response


def _release_entry(row, *, nightly=False) -> Release | None:
    """Skip mutable aliases and prereleases unless explicitly requesting nightly."""
    if not isinstance(row, dict) or row.get("draft"):
        return None
    if nightly:
        if row.get("tag_name") != "nightly" or row.get("prerelease") is not True:
            return None
    else:
        tag = _NVIM_TAG.fullmatch(str(row.get("tag_name")))
        if not tag or row.get("prerelease"):
            return None
        version = tag[1]
        published = str(row.get("published_at") or "")[:10]
    assets = [a for a in (row.get("assets") or []) if isinstance(a, dict)
              and a.get("name") == _NVIM_ASSET and a.get("state") == "uploaded"]
    if not assets:
        return None
    asset = assets[0]
    if nightly:
        # The nightly tag is mutable. An asset ID also distinguishes same-day rebuilds.
        stamp, number = str(asset.get("created_at")), asset.get("id")
        if (type(number) is not int or not 0 < number < 10**20
                or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", stamp)):
            raise ValueError("Invalid GitHub nightly timestamp or asset ID.")
        time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
        published = stamp[:10]
        version = f"nightly-{published.replace('-', '')}-{number}"
    size = asset.get("size")
    url = _asset_url(version)
    if (len(assets) != 1 or asset.get("browser_download_url") != url
            or type(size) is not int or not 0 < size <= _NVIM_MAX_ASSET):
        raise ValueError(f"Unexpected Neovim {version} asset metadata.")
    digest = asset.get("digest")
    if digest or nightly:
        match = re.fullmatch(r"sha256:([a-fA-F0-9]{64})", str(digest))
        sha = match[1].lower() if match else ""
        if nightly and not sha:
            raise ValueError("GitHub did not provide a valid SHA-256 for the nightly build.")
    else:
        # Through v0.11.2 the official SHA-256 is in the release notes.
        sums = {m[1].lower() for line in (row.get("body") or "").splitlines()
                if (m := re.fullmatch(r"([a-fA-F0-9]{64})\s+\*?" + re.escape(_NVIM_ASSET), line.strip()))}
        sha = sums.pop() if len(sums) == 1 else ""
    return Release(version, published, size, sha, url)


def _check_transfer(cancel, deadline):
    if cancel.is_set():
        raise Cancelled()
    if time.monotonic() > deadline:
        raise TimeoutError("GitHub transfer timed out.")


def fetch_releases(cancel, log) -> list[Release]:
    """Fetch numbered releases in descending numeric order, ignoring mutable aliases."""
    found = {}
    deadline = time.monotonic() + 90
    for page in range(1, 6):
        _check_transfer(cancel, deadline)
        url = _NVIM_API if page == 1 else f"{_NVIM_API}&page={page}"
        with _github_get(url, api=True) as reply:
            data = bytearray()
            while True:
                _check_transfer(cancel, deadline)
                block = reply.read(128 * 1024)
                if not block:
                    break
                data.extend(block)
                if len(data) > 12 * 1024 * 1024:
                    raise ValueError("GitHub release list exceeds the size limit.")
            has_next = 'rel="next"' in reply.headers.get("Link", "")
        rows = json.loads(data)
        if not isinstance(rows, list):
            raise ValueError("Unexpected release list from GitHub.")
        for row in rows:
            entry = _release_entry(row)
            if entry:
                found[entry.version] = entry
        if not has_next:
            break
    else:
        log("Showing releases from the first 500 GitHub entries.", "warn")
    _check_transfer(cancel, deadline)
    if not found:
        raise ValueError("No numbered Neovim releases with a Linux x86_64 tarball found.")
    if any(not r.sha256 for r in found.values()):
        log("Releases without a published SHA-256 cannot be installed.", "warn")
    return sorted(found.values(), key=lambda r: semver(r.version), reverse=True)


def fetch_nightly(cancel, log) -> Release:
    """Resolve the rolling nightly tag to a dated asset ID and its SHA-256."""
    deadline = time.monotonic() + 60
    _check_transfer(cancel, deadline)
    with _github_get(_NVIM_NIGHTLY_API, api=True) as reply:
        data = reply.read(2 * 1024 * 1024 + 1)
    _check_transfer(cancel, deadline)
    if len(data) > 2 * 1024 * 1024:
        raise ValueError("GitHub nightly metadata exceeds the size limit.")
    entry = _release_entry(json.loads(data), nightly=True)
    if entry is None:
        raise ValueError("The Linux x86_64 nightly build is unavailable. Try again later.")
    return entry


def download_release(release: Release, path: Path, cancel, log, progress) -> str:
    """Write a new private file, removing partial or unverified downloads on failure."""
    nightly = _NVIM_NIGHTLY_ID.fullmatch(release.version)
    if ((not nightly and not _NVIM_TAG.fullmatch("v" + release.version))
            or release.url != _asset_url(release.version)
            or type(release.size) is not int or not 0 < release.size <= _NVIM_MAX_ASSET):
        raise ValueError("Invalid Neovim download metadata.")
    if not _NVIM_HASH.fullmatch(release.sha256):
        raise ValueError(f"No published SHA-256 for Neovim {release.version}.")
    if nightly and fetch_nightly(cancel, log) != release:
        raise ValueError("The nightly build has changed. Refresh and review the new version.")
    deadline = time.monotonic() + 600
    _check_transfer(cancel, deadline)
    sha = hashlib.sha256()
    done = 0
    log(f"Downloading {release.url}", "cmd")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as out, _github_get(release.url) as reply:
            length = reply.headers.get("Content-Length")
            if length is not None and int(length) != release.size:
                raise ValueError("Download length differs from the GitHub release metadata.")
            while True:
                _check_transfer(cancel, deadline)
                block = reply.read(128 * 1024)
                if not block:
                    break
                done += len(block)
                if done > release.size:
                    raise ValueError("Download exceeds the expected size.")
                out.write(block)
                sha.update(block)
                progress(done, release.size)
        _check_transfer(cancel, deadline)
        if done != release.size:
            raise ValueError("Incomplete Neovim download.")
        if sha.hexdigest() != release.sha256:
            raise ValueError("SHA-256 mismatch. The download was rejected.")
        log(f"SHA-256 verified  {release.sha256}", "ok")
        return sha.hexdigest()
    except BaseException:
        path.unlink(missing_ok=True)
        raise


# ---------- Asynchronous work and GUI ----------
try:
    from PyQt6.QtCore import (QLocale, QPointF, QRectF, Qt, QThread,
                              QTimer, QUrl, pyqtSignal)
    from PyQt6.QtGui import (QColor, QDesktopServices, QFont, QIcon, QKeySequence,
                             QPainter, QPen, QPixmap, QShortcut, QTextCharFormat,
                             QTextCursor)
    from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QFileDialog,
                                 QFrame, QHeaderView, QHBoxLayout, QLabel, QLineEdit,
                                 QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                                 QPushButton, QSizePolicy, QSplitter, QStyle, QStyledItemDelegate,
                                 QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
except ImportError as exc:
    raise SystemExit(f"{exc}\nInstall PyQt6 in your Python environment:\n"
                     f"{sys.executable} -m pip install PyQt6") from None


class Job(QThread):
    """Allow cancellation during network I/O only. One job owns the mutation at a time."""
    note = pyqtSignal(str, str)
    progress = pyqtSignal(int, int)
    phase = pyqtSignal(str)

    def __init__(self, root, auth, action, expected=None, versions=(), release=None, output=None):
        super().__init__()
        self.root, self.auth, self.action = root, auth, action
        self.expected, self.versions = expected, list(versions)
        self.release, self.output = release, output
        self.abort = threading.Event()
        self.lock = threading.Lock()
        self.cancellable = action in {"check", "download", "install", "activate"}
        self.error, self.cancelled, self.releases = "", False, []

    def stop(self):
        """Return False when the job is already committing a change."""
        with self.lock:
            if self.cancellable:
                self.abort.set()
                return True
            return False

    def commit(self, digest="", archive=None):
        """Move past the cancellation point before authentication and filesystem updates."""
        with self.lock:
            if self.abort.is_set():
                raise Cancelled()
            self.cancellable = False
        if self.root == OPT:
            self.phase.emit("Authorizing and applying changes…")
            self.note.emit(f"Requesting {self.auth} authorization for /opt.", "raw")
        else:
            self.phase.emit("Applying changes…")
        if archive:
            self.note.emit(f"Verifying and extracting {build_label(self.versions[0])} in {self.root}.", "raw")
        apply_change(self.root, self.action, self.versions, self.expected, digest, archive, self.auth)

    def run(self):
        """Report errors to the UI. Always clean up a private installation download."""
        try:
            if self.action == "check":
                # A missing nightly during a rebuild must not hide usable stable releases.
                failures = []
                for channel, fetch in (("Stable", fetch_releases), ("Nightly", fetch_nightly)):
                    try:
                        result = fetch(self.abort, self.note.emit)
                        self.releases.extend(result if channel == "Stable" else [result])
                    except Cancelled:
                        raise
                    except Exception as exc:
                        failures.append(f"{channel}: {exc}")
                if self.abort.is_set():
                    raise Cancelled()
                if not self.releases:
                    raise RuntimeError("  ".join(failures))
                for detail in failures:
                    self.note.emit(detail, "warn")
            elif self.action == "download":
                download_release(self.release, self.output, self.abort, self.note.emit, self.progress.emit)
            elif self.action in ("install", "activate"):
                with tempfile.TemporaryDirectory(prefix="nvimlens-") as tmp:
                    archive = Path(tmp) / _NVIM_ASSET
                    digest = download_release(self.release, archive, self.abort,
                                              self.note.emit, self.progress.emit)
                    self.commit(digest, archive)
            else:
                self.commit()
        except Cancelled:
            self.cancelled = True
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


# The layout, log and widget helpers follow the supplied CargoLens desktop app.
INK, MUTED, BORDER, GREEN = "#1b2c3d", "#5f7183", "#d9e1e8", "#08755c"
CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
COLORS = {
    "Active": ("#096a50", "#d9f5e9"), "Installed": ("#586b7d", "#eef2f6"),
    "Available": ("#245fad", "#e5f0ff"), "Latest": ("#245fad", "#e5f0ff"),
    "Invalid": ("#a03634", "#ffebea"), "No digest": ("#935610", "#fff2d7"),
}
STYLE = """
QMainWindow, QWidget#page { background:#f3f6f8; }
QWidget { color:#1b2c3d; }
QFrame#bar { background:white; border-bottom:1px solid #dce4eb; }
QFrame#panel { background:white; border:1px solid #d7e0e7; border-radius:11px; }
QFrame#rule { background:#e0e7ed; border:0; }
QLabel#muted { color:#627486; }
QPushButton { color:#34495d; background:white; border:1px solid #cbd6e1;
    border-radius:7px; padding:0 14px; min-height:35px; font-weight:600; }
QPushButton:hover { background:#f3f7fa; border-color:#a1b1bd; }
QPushButton:pressed { background:#e7eff2; }
QPushButton:disabled { color:#95a2ae; background:#f8fafb; border-color:#e1e7ec; }
QPushButton#main { background:#08765d; color:white; border:1px solid #086d55;
    min-height:37px; padding:0 16px; }
QPushButton#main:hover { background:#075e4c; }
QPushButton#main:pressed { background:#044e3e; }
QPushButton#main:disabled { background:#b8c6cc; border-color:#b8c6cc; }
QPushButton#danger:enabled { color:#b1313e; border-color:#e6b9bd; }
QPushButton#danger:enabled:hover { background:#fff1f2; }
QPushButton#flat { border:0; padding:0 8px; min-height:30px; }
QPushButton#tab { border-radius:0; border:0; border-bottom:3px solid transparent;
    color:#697889; padding:0 8px; min-height:50px; }
QPushButton#tab:checked { color:#086f58; border-bottom:3px solid #0c9472; }
QPushButton:focus { border:1px solid #079374; }
QLineEdit { color:#24394b; background:white; padding:0 9px; min-height:30px;
    border:1px solid #d6dfe6; border-radius:6px; selection-background-color:#118565; }
QLineEdit:focus { border:1px solid #079374; }
QTableWidget { border:0; background:white; outline:0; }
QHeaderView::section { background:#f2f5f8; border:0; color:#526779;
    border-top:1px solid #e6edf1; border-bottom:1px solid #e0e8ed; padding:0px; }
QSplitter::handle { background:transparent; }
QSplitter::handle:hover { background:#d9e2ea; border-radius:4px; }
QProgressBar { background:#e4efec; border:0; }
QProgressBar::chunk { background:#159a79; }
QFrame#terminal { background:#172533; border-radius:10px; }
QLabel#logTitle { color:#f0f5fa; }
QLabel#logInfo { color:#b0c4d6; }
QPushButton#logBtn { background:transparent; color:#cee0ec; border:0;
    padding:0 9px; min-height:25px; font-weight:400; border-radius:4px; }
QPushButton#logBtn:hover { color:white; background:#314657; }
QPlainTextEdit { background:#172533; color:#deebf4; border:0;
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
    def lines(*points):
        p.drawPolyline([QPointF(x, y) for x, y in points])

    if name == "logo":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#096957"))
        p.drawRoundedRect(QRectF(0, 0, 24, 24), 5.8, 5.8)
        stroke(p, "#ffffff", 2.5)
        lines((6.5, 18), (6.5, 6), (17.5, 18))
        stroke(p, "#7ce2be", 2.5)
        lines((17.5, 18), (17.5, 6))
    elif name == "refresh":
        p.drawArc(QRectF(4, 4, 16, 16), 32*16, 293*16)
        lines((20, 3), (20, 9), (14, 9))
    elif name == "switch":
        lines((3, 7), (20, 7), (16, 3))
        lines((21, 17), (4, 17), (8, 21))
    elif name == "terminal":
        lines((3, 5), (10, 12), (3, 19))
        p.drawLine(12, 19, 21, 19)
    elif name == "trash":
        p.drawLine(4, 6, 20, 6)
        lines((6, 6), (7.5, 20.5), (16.5, 20.5), (18, 6))
        lines((9, 6), (9, 3), (15, 3), (15, 6))
        p.drawLine(10, 10, 10, 16)
        p.drawLine(14, 10, 14, 16)
    elif name == "download":
        p.drawLine(12, 3, 12, 15)
        lines((7, 10), (12, 15), (17, 10))
        lines((4, 16), (4, 20), (20, 20), (20, 16))
    elif name == "external":
        lines((14, 4), (20, 4), (20, 10))
        p.drawLine(20, 4, 10, 14)
        lines((9, 5), (4, 5), (4, 20), (19, 20), (19, 15))
    elif name == "search":
        p.drawEllipse(QRectF(4, 4, 12.5, 12.5))
        p.drawLine(15, 15, 20, 20)
    elif name == "lock":
        stroke(p, color, 1.7)
        p.drawRoundedRect(QRectF(5.5, 10, 13, 10.5), 2.1, 2.1)
        p.drawArc(QRectF(8, 3, 8, 8), 0, 180 * 16)
        p.drawLine(8, 7, 8, 10)
        p.drawLine(16, 7, 16, 10)
        p.drawLine(12, 14, 12, 16)
    p.end()
    return QIcon(pix)


def checkmark(p, x, y, state, enabled=True):
    """Draw a three-state checkbox at the given origin and restore the painter state."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    checked = state != Qt.CheckState.Unchecked
    fill = GREEN if enabled else "#b4bfcb"
    stroke(p, fill if checked else ("#97a5b6" if enabled else "#c0cad4"), 1.35)
    p.setBrush(QColor(fill if checked else "#ffffff"))
    p.drawRoundedRect(QRectF(x + .5, y + .5, 15, 15), 3.5, 3.5)
    stroke(p, "#ffffff", 1.8)
    if state == Qt.CheckState.Checked:
        p.drawPolyline([QPointF(x+3.8, y+8), QPointF(x+6.7, y+11), QPointF(x+12.1, y+5.3)])
    elif checked:
        p.drawLine(x+4, y+8, x+12, y+8)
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


def divider(height):
    """A fixed divider within a horizontal row."""
    line = QFrame()
    line.setObjectName("rule")
    line.setFixedSize(1, height)
    return line


class RowDelegate(QStyledItemDelegate):
    """Paint the checkbox or radio, status badge and keyboard focus without cell widgets."""
    def __init__(self, window):
        super().__init__(window.table)
        self.win = window
        self.lock_icon = glyph("lock", GREEN)

    def paint(self, p, opt, index):
        w, col, row = self.win, index.column(), index.row()
        if row >= len(w.rows):
            return
        v = w.rows[row]
        marked = v == w.picked if w.remote else v in w.selected
        state = w.table.item(row, 2).text()
        hover = bool(opt.state & QStyle.StateFlag.State_MouseOver)
        rect = opt.rect
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(rect, QColor("#e9f7f2" if marked else "#f3faf7" if hover else "#ffffff"))
        p.setPen(QColor("#e8edf1"))
        p.drawLine(rect.bottomLeft(), rect.bottomRight())
        x, y = rect.center().x(), rect.center().y()
        if col == 0:
            if w.remote:
                stroke(p, GREEN if marked else "#9aabbb", 1.45)
                p.drawEllipse(QPointF(x, y), 7.3, 7.3)
                if marked:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(GREEN))
                    p.drawEllipse(QPointF(x, y), 4.1, 4.1)
            elif state == "Active":
                self.lock_icon.paint(p, x-9, y-9, 18, 18)
            elif state == "Installed":
                checkmark(p, x-8, y-8, Qt.CheckState.Checked if marked else Qt.CheckState.Unchecked,
                          not w.inv.error and not w.job)
            if w.table.hasFocus() and w.table.currentRow() == row:
                p.fillRect(rect.left(), rect.top()+4, 3, rect.height()-8, QColor(GREEN))
        elif col == 2:
            fg, bg = COLORS[state]
            p.setFont(font(12, True))
            width = max(70, p.fontMetrics().horizontalAdvance(state) + 22)
            pill = QRectF(x - width/2, y-11.5, width, 23)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(bg))
            p.drawRoundedRect(pill, 6, 6)
            p.setPen(QColor(fg))
            p.drawText(pill, CENTER, state)
        else:
            p.setFont(font(14 if col == 1 else 13, col == 1, col in (1, 3)))
            p.setPen(QColor("#6c4caf" if col == 1 and nightly(v) else
                            GREEN if col == 1 and state == "Active" else
                            INK if col == 1 else "#41566a" if col == 3 else MUTED))
            text = p.fontMetrics().elidedText(index.data() or "", Qt.TextElideMode.ElideMiddle,
                                               max(0, rect.width()-8))
            p.drawText(rect, LEFT if col in (1, 3) else CENTER, text)
        p.restore()


class MainWindow(QMainWindow):
    """Share the installation inventory and one serialized worker between two tabs."""
    def __init__(self, root=OPT, auth="pkexec", auto_start=True):
        super().__init__()
        self.root, self.auth = root, auth
        self.job = None
        self.closing = self.remote = False
        self.inv = Inventory({})
        self.releases: dict[str, Release] = {}
        self.rows: list[str] = []
        self.selected: set[str] = set()
        self.picked = None
        self.checked = ""
        self.setWindowTitle("NvimLens 1.0")
        self.setWindowIcon(glyph("logo"))
        self.setMinimumSize(830, 535)
        self.resize(1080, 815)
        screen = QApplication.primaryScreen()
        if screen:
            area = screen.availableGeometry()
            self.resize(min(self.width(), area.width()-28), min(self.height(), area.height()-50))
        page = QWidget()
        page.setObjectName("page")
        self.setCentralWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.build_header())
        body = QVBoxLayout()
        body.setContentsMargins(24, 15, 24, 17)
        body.setSpacing(13)
        body.addWidget(self.build_summary())
        layout.addLayout(body, 1)
        self.split = QSplitter(Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(13)
        self.split.addWidget(self.build_table())
        self.split.addWidget(self.build_log())
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        self.split.setSizes([490, 110 if self.height() < 670 else 143])
        body.addWidget(self.split, 1)
        self.setStyleSheet(STYLE)
        self.local_tab.setFocus()
        self.shortcuts = []
        for key, fn in [("F5", self.refresh), ("Ctrl+F", self.search.setFocus),
                        ("Ctrl+R", self.rescan), ("Ctrl+1", lambda: self.view(False)),
                        ("Ctrl+2", lambda: self.view(True))]:
            short = QShortcut(QKeySequence(key), self)
            short.activated.connect(fn)
            self.shortcuts.append(short)
        self.space = QShortcut(QKeySequence("Space"), self.table)
        self.space.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.space.activated.connect(lambda: self.toggle(self.table.currentRow()))
        self.rescan()
        if auto_start:
            QTimer.singleShot(0, self.refresh)
        else:
            self.write("Local inventory only. Press F5 to check GitHub.", "raw")

    def build_header(self):
        """Show the persistent PATH entry separately from the current version."""
        bar = QFrame()
        bar.setObjectName("bar")
        row = horizontal(bar, (25, 14, 25, 14), 12)
        logo = QLabel()
        logo.setPixmap(glyph("logo").pixmap(38, 38))
        row.addWidget(logo)
        row.addWidget(label("NvimLens", 23, True))
        row.addWidget(label("v1.0", 12, True, "muted"))
        row.addSpacing(6)
        row.addWidget(divider(28))
        row.addSpacing(4)
        info = QVBoxLayout()
        info.setSpacing(2)
        info.addWidget(label("Neovim   /   Linux x86_64", 12, True))
        self.full_path = str(self.root / BASE / "bin/nvim")
        self.path = label(self.full_path, 12, name="muted", mono=True)
        self.path.setMinimumWidth(0)
        self.path.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.path.installEventFilter(self)
        info.addWidget(self.path)
        row.addLayout(info, 1)
        self.scan_btn = button("Rescan", self.rescan, "flat")
        self.scan_btn.setToolTip("Read the installation directory only  (Ctrl+R)")
        self.refresh_btn = button(" Check for updates", self.refresh, icon=glyph("refresh", "#46596b"))
        self.refresh_btn.setToolTip("Scan local versions and check GitHub Releases  (F5)")
        row.addWidget(self.scan_btn)
        row.addWidget(self.refresh_btn)
        return bar

    def build_summary(self):
        panel = QFrame()
        panel.setObjectName("panel")
        row = horizontal(panel, (21, 15, 16, 15), 16)

        def field(name):
            group = QVBoxLayout()
            group.setSpacing(3)
            group.addWidget(label(name, 12, name="muted"))
            val = label("—", 18, True, mono=True)
            val.setMinimumWidth(88)
            group.addWidget(val)
            row.addLayout(group, 1)
            return val

        self.active = field("Active version")
        row.addWidget(divider(33))
        self.latest = field("Latest stable")
        row.addWidget(divider(33))
        self.nightly_field = field("Latest nightly")
        self.badge = label("", 12, True)
        self.badge.setAlignment(CENTER)
        self.badge.setFixedHeight(27)
        row.addWidget(self.badge)
        row.addWidget(divider(35))
        self.quick = button("Release notes", self.quick_action, icon=glyph("external", "#526579"))
        row.addWidget(self.quick)
        return panel

    def build_table(self):
        """Use checkboxes for local batch removal and radio selection for releases."""
        panel = QFrame()
        panel.setObjectName("panel")
        box = QVBoxLayout(panel)
        box.setContentsMargins(1, 1, 1, 1)
        box.setSpacing(0)
        tabs = horizontal(margins=(15, 2, 13, 0), gap=10)
        self.local_tab = button("Installed", lambda: self.view(False), "tab")
        self.remote_tab = button("GitHub releases", lambda: self.view(True), "tab")
        for tab in (self.local_tab, self.remote_tab):
            tab.setCheckable(True)
            tab.setFont(font(14, True))
            tabs.addWidget(tab)
        tabs.addStretch()
        self.clear_btn = button("Clear selection", self.clear_selection, "flat")
        tabs.addWidget(self.clear_btn)
        self.search = QLineEdit()
        self.search.setFixedWidth(195)
        self.search.setPlaceholderText("Filter versions")
        self.search.addAction(glyph("search", "#8495a6"), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setToolTip("Filter by version number  (Ctrl+F)")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.populate)
        tabs.addWidget(self.search)
        box.addLayout(tabs)

        t = self.table = QTableWidget(0, 6)
        t.setFrameShape(QFrame.Shape.NoFrame)
        t.setShowGrid(False)
        t.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        t.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        t.setMouseTracking(True)
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(43)
        h = t.horizontalHeader()
        h.setFont(font(12, True))
        h.setFixedHeight(37)
        h.setHighlightSections(False)
        h.setSectionsClickable(False)
        h.setMinimumSectionSize(30)
        for col, width in enumerate([56, 115, 135, 0, 115, 144]):
            h.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed if width else QHeaderView.ResizeMode.Stretch)
            if width:
                t.setColumnWidth(col, width)
        t.setItemDelegate(RowDelegate(self))
        t.cellClicked.connect(lambda row, col: self.toggle(row))
        t.currentCellChanged.connect(self.on_current)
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
        actions = horizontal(margins=(18, 11, 15, 11), gap=10)
        self.hint = label("", 13, name="muted")
        self.hint.setMinimumWidth(0)
        self.hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        actions.addWidget(self.hint, 1)
        self.stop_btn = button("Cancel", self.stop, "danger")
        self.remove_btn = button(" Remove…", self.remove, "danger", glyph("trash", "#b1313e"))
        self.switch_btn = button(" Switch version…", self.switch, "main", glyph("switch", "white"))
        self.notes_btn = button("Release notes", lambda: self.notes(self.picked), icon=glyph("external"))
        self.save_btn = button(" Save archive…", self.download, icon=glyph("download"))
        self.install_btn = button(" Install…", self.install, "main", glyph("download", "white"))
        for btn in (self.stop_btn, self.remove_btn, self.switch_btn, self.notes_btn,
                    self.save_btn, self.install_btn):
            actions.addWidget(btn)
        self.remove_btn.setToolTip("Permanently remove selected inactive versions.")
        self.switch_btn.setToolTip("Change the link for future Neovim launches.")
        self.save_btn.setToolTip("Save a verified .tar.gz without installing it.")
        self.install_btn.setToolTip("Download, verify and extract the selected release.")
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
        icon.setPixmap(glyph("terminal", "#66d8ae").pixmap(19, 19))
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
                self.full_path, Qt.TextElideMode.ElideMiddle, max(0, event.size().width()-3)))
        if (hasattr(self, "placeholder") and event.type() == event.Type.Resize
                and obj == self.table.viewport()):
            self.placeholder.setGeometry(obj.rect().adjusted(18, 0, -18, 0))
        return super().eventFilter(obj, event)

    def copy_log(self):
        """Copy the current log text, including timestamps, to the system clipboard."""
        QApplication.clipboard().setText(self.log.toPlainText())

    def write(self, text, level="raw"):
        """Append a timestamped log entry and follow it only if the reader was already at the bottom."""
        colors = {"cmd": "#90c9fc", "ok": "#80d9bd", "warn": "#ffcb7c",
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


    def rescan(self, *args, quiet=False):
        """New scan invalidates all previous removal selections."""
        if self.job:
            return
        self.inv = scan(self.root)
        self.selected.clear()
        self.path.setToolTip(self.full_path + "\n" + (self.inv.raw or "No active link"))
        if self.inv.error:
            self.write(self.inv.error, "bad")
        elif self.inv.raw and not self.inv.healthy:
            self.write(f"Broken active link to {self.inv.raw}. Select a valid version to repair it.", "warn")
        elif not quiet:
            self.write(f"Found {len(self.inv.entries)} local entries in {self.root}.")
            if self.inv.active:
                self.write(f"{self.root / BASE}  →  {self.inv.raw}", "ok")
            if self.root == OPT and self.inv.healthy:
                path = shutil.which("nvim")
                try:
                    matches = path and os.path.samefile(path, self.full_path)
                except OSError:
                    matches = False
                if not matches:
                    self.write(f"PATH resolves nvim to {path or 'nothing'}. Check your shell PATH.", "warn")
        self.populate()

    def view(self, remote):
        if self.job:
            return
        self.remote = remote
        self.selected.clear()
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.populate()
        self.table.scrollToTop()

    def state(self, v):
        if v in self.inv.entries:
            if not self.inv.entries[v].valid:
                return "Invalid"
            return "Active" if self.inv.active == v else "Installed"
        return "Available" if self.releases[v].sha256 else "No digest"

    def populate(self, *_):
        """Group the optional nightly separately. Default to the latest stable release."""
        query = self.search.text().strip().casefold().removeprefix("v")
        versions = self.releases if self.remote else self.inv.entries
        self.rows = [v for v in sorted(versions, key=build_key, reverse=True)
                     if query in v or query in build_label(v)]
        self.selected.intersection_update(self.rows)
        if self.remote and self.picked not in self.rows:
            self.picked = next((v for v in self.rows if not nightly(v)), next(iter(self.rows), None))
        self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(0)
        heads = (["", "Version", "Status", "SHA-256", "Archive", "Published (UTC)"] if self.remote else
                 ["", "Version", "Status", "Directory", "Owner", "Modified"])
        self.table.setHorizontalHeaderLabels(heads)
        for col in (1, 3):
            self.table.horizontalHeaderItem(col).setTextAlignment(LEFT)
        self.table.setRowCount(len(self.rows))
        for i, v in enumerate(self.rows):
            status = self.state(v)
            if self.remote:
                entry = self.releases[v]
                checksum = entry.sha256[:16] + "…" + entry.sha256[-12:] if entry.sha256 else "—"
                cells = ["", short_name(v), status, checksum,
                         f"{entry.size / 1048576:.1f} MiB", entry.published]
                tip = f"{build_label(v)}\n{entry.url}\nSHA-256: {entry.sha256 or 'Unavailable'}"
            else:
                local = self.inv.entries[v]
                dest = str(version_dir(self.root, v))
                cells = ["", short_name(v), status, dest, local.owner, local.date]
                tip = build_label(v) + "\n" + dest
                if status == "Active":
                    tip += "\nActive versions are protected."
                if status == "Invalid":
                    tip += "\nCheck bin/nvim and share/nvim/runtime. This entry cannot be changed."
            for j, value in enumerate(cells):
                item = QTableWidgetItem(value)
                item.setToolTip(tip)
                self.table.setItem(i, j, item)
        if self.rows:
            current = self.rows.index(self.picked) if self.remote and self.picked in self.rows else 0
            self.table.setCurrentCell(current, 1)
        self.table.blockSignals(False)
        self.table.setUpdatesEnabled(True)
        self.placeholder.setVisible(not self.rows)
        self.sync()

    def on_current(self, row, col, old_row, old_col):
        """Match the release radio button to keyboard navigation as well as mouse clicks."""
        if self.remote and row != old_row and row >= 0:
            self.toggle(row)

    def toggle(self, i):
        if self.job or not 0 <= i < len(self.rows):
            return
        v = self.rows[i]
        if self.remote:
            self.picked = v
        elif self.state(v) == "Installed" and not self.inv.error:
            self.selected.symmetric_difference_update({v})
        self.sync()

    def clear_selection(self):
        self.selected.clear()
        self.sync()

    def paint_summary(self):
        """Keep the two update channels independent, including when GitHub is offline."""
        active = self.inv.active
        stable = next((v for v in self.releases if not nightly(v)), None)
        dev = next((v for v in self.releases if nightly(v)), None)
        active_name = f"nightly {active[12:14]}/{active[14:16]}" if nightly(active) else short_name(active)
        self.active.setText(active_name if self.inv.healthy else
                            "Check link" if self.inv.error or active else "None")
        self.active.setToolTip(build_label(active) if not self.inv.error else self.inv.error)
        self.latest.setText(stable or "—")
        self.nightly_field.setText(self.releases[dev].published if dev else "—")
        self.nightly_field.setToolTip(build_label(dev))
        self.nightly_field.setStyleSheet("color:#6c4caf;")
        target = dev if nightly(active) else stable
        self.target = target
        self.quick_mode = "notes"
        fg, bg = "#52697b", "#edf2f6"
        if self.inv.error or (active and not self.inv.healthy):
            title, fg, bg = "Check link", "#a03634", "#ffebea"
        elif self.job and self.job.action == "check":
            title = "Checking…"
        elif not target:
            title = "Local only" if not self.releases else "Unavailable"
        elif not self.inv.healthy:
            title = "No active version"
        elif active == target:
            title, fg, bg = "Up to date", "#096a50", "#d9f5e9"
        elif build_key(active) > build_key(target):
            title = "Ahead of GitHub"
        else:
            title, fg, bg = "Update available", "#245fad", "#e5f0ff"
        if target and not self.inv.error and (not active or build_key(active) < build_key(target)):
            if target not in self.inv.entries and self.releases[target].sha256:
                self.quick_mode = "install"
            elif self.state(target) == "Installed":
                self.quick_mode = "switch"
        name, icon = {"install": ("Install latest…", "download"), "switch": ("Switch to latest…", "switch"),
                      "notes": ("Nightly notes" if nightly(target) else "Stable notes", "external")}[self.quick_mode]
        self.quick.setText(" " + name)
        self.quick.setIcon(glyph(icon, GREEN if self.quick_mode != "notes" else "#46596b"))
        self.quick.setEnabled(not self.job and bool(target))
        self.quick.setToolTip(build_label(target) if target else "Check for updates first.")
        self.badge.setText(title)
        self.badge.setStyleSheet(f"background:{bg}; color:{fg}; padding:0 11px; border-radius:6px;")

    def sync(self):
        """Recompute availability after every change of inventory, filter or job state."""
        free = self.job is None
        self.local_tab.setText(f"Installed  ({len(self.inv.entries)})")
        self.remote_tab.setText(f"GitHub releases  ({len(self.releases)})" if self.releases else "GitHub releases")
        self.local_tab.setChecked(not self.remote)
        self.remote_tab.setChecked(self.remote)
        for obj in (self.local_tab, self.remote_tab, self.refresh_btn, self.scan_btn, self.search):
            obj.setEnabled(free)
        self.paint_summary()
        if self.search.text():
            empty = "No versions match this filter."
        elif self.remote:
            empty = "Checking GitHub…" if not free else "Press F5 to load stable releases and the latest nightly."
        else:
            empty = f"No installations found in {self.root}.\nChoose a build in GitHub releases to install it."
        self.placeholder.setText(empty)
        self.placeholder.setGeometry(self.table.viewport().rect().adjusted(18, 0, -18, 0))
        self.clear_btn.setVisible(bool(self.selected) and not self.remote and free)
        self.stop_btn.setVisible(not free and self.job.cancellable)
        self.progress.setVisible(not free)
        for obj in (self.switch_btn, self.remove_btn):
            obj.setVisible(free and not self.remote)
        for obj in (self.save_btn, self.notes_btn, self.install_btn):
            obj.setVisible(free and self.remote)
        n = len(self.selected)
        self.switch_btn.setEnabled(free and n == 1 and not self.inv.error)
        self.remove_btn.setEnabled(free and n > 0 and self.inv.healthy)
        self.remove_btn.setText(f" Remove ({n})…" if n else " Remove…")
        release = self.releases.get(self.picked)
        self.notes_btn.setEnabled(free and bool(release))
        self.save_btn.setEnabled(free and bool(release and release.sha256))
        self.install_btn.setEnabled(self.save_btn.isEnabled() and self.picked not in self.inv.entries
                                    and not self.inv.error)
        if free:
            if self.inv.error:
                hint = "Changes blocked. Check the active link and activity log."
            elif self.remote:
                hint = (build_label(self.picked) if nightly(self.picked) else
                        f"Neovim {self.picked}  ·  Stable release" if release else "Choose a release.")
            elif n:
                hint = (f"Selected  ·  {build_label(next(iter(self.selected)))}" if n == 1 else
                        f"{n} versions selected for removal")
                if not self.inv.healthy:
                    hint = "Choose one version to set the active link."
            elif not self.inv.healthy:
                hint = "Choose a version to activate or install a new release."
            else:
                hint = "Select one version to switch, or several to remove."
            self.hint.setText(hint)
            self.hint.setToolTip(hint)
            self.status.setText(self.checked)
        self.table.viewport().update()

    def notes(self, v):
        if self.job or v not in self.releases:
            return
        tag = "nightly" if nightly(v) else "v" + v
        url = QUrl("https://github.com/neovim/neovim/releases/tag/" + tag)
        if not QDesktopServices.openUrl(url):
            self.write(f"Could not open {url.toString()}", "warn")

    def quick_action(self):
        """An update always stays on the active channel."""
        if self.quick_mode == "install":
            self.install(version=self.target)
        elif self.quick_mode == "switch":
            self.switch(version=self.target)
        else:
            self.notes(self.target)

    def confirm(self, title, info, verb, *, activate=False, force=False, details=""):
        """Make Cancel the default. Activation is a separate, explicit choice."""
        box = QMessageBox(self)
        box.setWindowTitle("NvimLens")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(title)
        box.setInformativeText(info)
        if details:
            box.setDetailedText(details)
        if activate:
            check = QCheckBox("Make this version active after installation")
            check.setChecked(force)
            check.setEnabled(not force)
            box.setCheckBox(check)
        accept = box.addButton(verb, QMessageBox.ButtonRole.AcceptRole)
        if verb == "Remove":
            accept.setObjectName("danger")
        cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        return box.clickedButton() == accept, activate and check.isChecked()

    def download(self):
        """Save a versioned archive without writing under /opt or replacing an existing file."""
        rel = self.releases.get(self.picked)
        if self.job or not rel or not rel.sha256:
            return
        name = f"{BASE}_{rel.version}.tar.gz"
        folder = QFileDialog.getExistingDirectory(self, "Save " + name + " in…",
                                                   str(Path.home() / "Downloads"))
        if not folder:
            return
        dest = Path(folder) / name
        if os.path.lexists(dest):
            QMessageBox.warning(self, "File already exists", f"Choose another directory.\n{dest}")
            return
        self.launch(Job(self.root, self.auth, "download", release=rel, output=dest))

    def install(self, *args, version=None):
        v = version or self.picked
        rel = self.releases.get(v)
        if self.job or self.inv.error or not rel or not rel.sha256 or v in self.inv.entries:
            return
        forced = self.inv.active == v
        target = version_dir(self.root, v)
        msg = (f"Download {rel.size/1048576:.1f} MiB, verify SHA-256 and extract to\n"
               f"{target}\n\nCurrent link: {build_label(self.inv.active)}")
        if nightly(v):
            msg += "\nThis is a development build. Each nightly is kept separately."
        if forced:
            msg += "\nThis will restore the missing target of the active link."
        else:
            msg += "\nLeave the box clear to keep the link unchanged."
        ok, activate = self.confirm(f"Install Neovim {build_label(v)}?", msg, "Install",
                                    activate=True, force=forced, details=f"{rel.url}\nSHA-256: {rel.sha256}")
        if ok:
            self.launch(Job(self.root, self.auth, "activate" if activate else "install",
                            self.inv.raw, [v], rel))

    def switch(self, *args, version=None):
        """Atomically replace only the managed symlink after confirming its old target."""
        if self.job or self.inv.error or (not version and len(self.selected) != 1):
            return
        v = version or next(iter(self.selected))
        if v not in self.inv.entries or self.state(v) != "Installed":
            return
        msg = (f"{self.root / BASE}\n\nFrom: {self.inv.raw or '(no link)'}\n"
               f"To:      {version_dir(self.root, v).name}\n\n"
               "New launches will use this version. No installation will be deleted.")
        if nightly(v):
            msg += "\nThe selected nightly is a development build."
        if self.confirm(f"Switch to Neovim {build_label(v)}?", msg, "Switch")[0]:
            self.launch(Job(self.root, self.auth, "switch", self.inv.raw, [v]))

    def remove(self):
        """No automatic pruning. Confirm the actual list of directories before removal."""
        if self.job or not self.inv.healthy or not self.selected:
            return
        versions = sorted(self.selected, key=build_key, reverse=True)
        if not all(v in self.inv.entries and self.state(v) == "Installed" for v in versions):
            return
        paths = [str(version_dir(self.root, v)) for v in versions]
        message = "\n".join(paths[:8])
        if len(paths) > 8:
            message += f"\n… and {len(paths)-8} more. See details for the full list."
        message += (f"\n\nActive version kept: {build_label(self.inv.active)}\n"
                    "Close sessions using the selected versions first.\n"
                    "All files in these directories will be permanently deleted.")
        title = f"Remove {len(paths)} inactive version{'s' if len(paths) != 1 else ''}?"
        if self.confirm(title, message, "Remove", details="\n".join(paths) if len(paths) > 8 else "")[0]:
            self.launch(Job(self.root, self.auth, "remove", self.inv.raw, versions))

    def refresh(self):
        if self.job or self.closing:
            return
        self.rescan(quiet=True)
        self.write("Checking stable releases and nightly on GitHub…", "cmd")
        self.launch(Job(self.root, self.auth, "check"))

    def launch(self, job):
        if self.job or self.closing:
            return
        self.job = job
        job.note.connect(self.write)
        job.progress.connect(self.on_progress)
        job.phase.connect(self.on_phase)
        job.finished.connect(self.finished)
        self.stop_btn.setEnabled(True)
        if job.versions:
            self.write(f"{job.action.capitalize()}  ·  " + ", ".join(job.versions), "cmd")
        self.on_phase("Checking GitHub…" if job.action == "check" else
                      "Preparing download…" if job.release else "Preparing changes…")
        job.start()

    def on_progress(self, done, total):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.hint.setText(f"Downloading  ·  {done/1048576:.1f} / {total/1048576:.1f} MiB"
                          f"  ({100*done//total}%)")

    def on_phase(self, msg):
        self.progress.setRange(0, 0)
        self.status.setText(msg)
        self.hint.setText(msg)
        self.sync()

    def stop(self):
        if self.job and self.job.stop():
            self.stop_btn.setEnabled(False)
            self.status.setText("Cancelling…")
            self.hint.setText("Waiting for network I/O to finish…")

    def finished(self):
        """Re-read disk on errors too, since earlier removals or an install may have completed."""
        job, self.job = self.job, None
        op = job.action
        success = not job.cancelled and not job.error
        if job.cancelled:
            self.write("Operation cancelled.", "warn")
        elif job.error:
            self.write(job.error, "bad")
        if op == "check":
            self.releases = {r.version: r for r in job.releases} if success else {}
            self.picked = None
            self.checked = ("Checked at " + time.strftime("%H:%M:%S")) if success else "Local inventory"
            if success:
                latest = next((v for v in self.releases if not nightly(v)), None)
                dev = next((v for v in self.releases if nightly(v)), None)
                if latest:
                    self.write(f"Latest stable  ·  {latest}", "ok")
                if dev:
                    self.write(f"Latest {build_label(dev)}", "ok")
            self.populate()
        elif op == "download":
            if success:
                self.write(f"Saved  {job.output}", "ok")
            self.sync()
        else:
            self.rescan(quiet=True)
            if success:
                if op == "remove":
                    self.write("Removed  " + ", ".join(job.versions), "ok")
                else:
                    v = job.versions[0]
                    if op in ("activate", "install"):
                        self.write(f"Installed  {version_dir(self.root, v)}", "ok")
                    if op in ("switch", "activate"):
                        self.write(f"{self.root / BASE}  →  {self.inv.raw}", "ok")
                    self.view(False)
                    if op == "install" and v in self.rows and self.state(v) == "Installed":
                        self.selected = {v}
                        self.table.setCurrentCell(self.rows.index(v), 1)
                        self.sync()
            elif job.error:
                self.write("Local list refreshed. Check the current state before retrying.", "warn")
        job.deleteLater()
        if self.closing:
            self.close()
        elif job.error and op != "check":
            message = QMessageBox(self)
            message.setWindowTitle("NvimLens")
            message.setTextFormat(Qt.TextFormat.PlainText)
            message.setText("Could not complete the operation.")
            message.setInformativeText(job.error)
            message.exec()

    def closeEvent(self, event):
        """Do not interrupt extraction, authorization or a change of the active link."""
        if not self.job:
            event.accept()
            return
        event.ignore()
        if self.job.stop():
            self.closing = True
            self.stop()
        else:
            self.write("Wait for the current change to finish before closing.", "warn")


def make_app():
    """Match the English locale, typography and Fusion palette used in CargoLens."""
    QLocale.setDefault(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
    app = QApplication(sys.argv[:1])
    app.setApplicationName("NvimLens")
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())
    f = QFont()
    f.setFamilies(["Inter", "Segoe UI", "Noto Sans", "Helvetica Neue", app.font().family()])
    f.setPixelSize(13)
    app.setFont(f)
    return app


def main():
    parser = argparse.ArgumentParser(description="Neovim release manager for Linux x86_64.")
    parser.add_argument("--root", type=Path, default=OPT,
                        help="existing installation directory (default: /opt). Other roots never elevate.")
    parser.add_argument("--offline", action="store_true", help="skip startup network check. F5 checks GitHub.")
    parser.add_argument("--auth", choices=["pkexec", "sudo"], default="pkexec",
                        help="for /opt use the polkit dialog, or sudo -n after sudo -v in the same terminal")
    args = parser.parse_args()
    if os.geteuid() == 0:
        parser.error("Launch NvimLens as your normal desktop user, without sudo.")
    if not sys.platform.startswith("linux") or platform.machine().lower() not in ("x86_64", "amd64"):
        parser.error("This build manages Neovim for Linux x86_64.")
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Installation directory does not exist: {root}")
    app = make_app()
    window = MainWindow(root, args.auth, auto_start=not args.offline)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
