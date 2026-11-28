"""Remote half of ``modelctl push --transport rsyncd``.

``receive-listen`` opens a short-lived rsync daemon for one transfer so the
bulk data does not pass through ssh. It is started over the ssh control
channel ``push`` already trusts, and it is deliberately narrow:

* it binds only the addresses it is given (never a wildcard address);
* it accepts connections only from the addresses it is given;
* it serves one write-only module rooted at this transfer's staging
  directory, which must be a modelctl staging directory inside the cache;
* it requires a per-transfer secret read from stdin, never from argv;
* it stops when stdin closes (the ssh session ended), on a signal, or at a
  hard timeout, and removes its configuration and secret.

The data stream is not encrypted. What arrives is still verified by
``receive-cache`` against the retained Hugging Face ETags before anything is
published.
"""

from __future__ import annotations

import ctypes
import ipaddress
import json
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, TextIO

from .errors import ModelctlError, ValidationError
from .hf_cache import canonical_cache

LISTEN_PROTO = 1
RSYNC_MODULE = "push"
RSYNC_USER = "modelctl"
#: Ports tried, in order, for each bound address.
PORT_RANGE = range(18730, 18794)
DEFAULT_TIMEOUT_S = 6 * 3600
MAX_TIMEOUT_S = 24 * 3600
MAX_STREAMS = 64
_READY_TIMEOUT_S = 10.0
_STAGING_DIR = ".modelctl-staging"
#: A transfer's staging entry: ``<40-hex commit>-<selection>``.
_STAGING_ENTRY_RE = re.compile(r"^[0-9a-f]{40}-[A-Za-z0-9._-]+$")
#: Characters that would change the meaning of a line in rsyncd.conf.
_CONFIG_UNSAFE_RE = re.compile(r"[\x00-\x1f%#;]")


def validate_listen_address(value: str, *, label: str) -> str:
    """An IP literal a daemon may bind or allow; never a wildcard."""
    try:
        if "%" in value:  # a scoped IPv6 address names an interface of the sender
            raise ValueError(value)
        address = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValidationError(f"{label} must be an IP address, got {value!r}") from exc
    if address.is_unspecified or address.is_multicast:
        raise ValidationError(f"{label} must be a specific host address, got {value!r}")
    return str(address)


def validate_listen_staging(cache_dir: Path, staging: Path) -> Path:
    """The staging directory must be a real modelctl staging directory of this
    cache: ``<cache>/models--ORG--REPO/.modelctl-staging/<entry>``."""
    cache = canonical_cache(cache_dir)
    if not staging.is_absolute():
        raise ValidationError(f"staging path must be absolute: {staging}")
    if staging.is_symlink() or not staging.is_dir():
        raise ValidationError(f"staged transfer is not a real directory: {staging}")
    resolved = staging.resolve()
    parent = resolved.parent
    if (
        resolved != staging
        or not _STAGING_ENTRY_RE.fullmatch(resolved.name)
        or _CONFIG_UNSAFE_RE.search(str(resolved))
        or parent.name != _STAGING_DIR
        or parent.parent.parent != cache
        or not parent.parent.name.startswith("models--")
    ):
        raise ValidationError(
            f"{staging} is not a modelctl staging directory of the cache {cache}"
        )
    return resolved


def _die_with_parent() -> None:  # pragma: no cover - runs in the child
    """Linux: deliver SIGTERM to the daemon when this process dies, so a
    killed ``receive-listen`` never leaves a listener behind."""
    try:
        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        pass


def _free_port(address: str, taken: set[int]) -> int:
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    for port in PORT_RANGE:
        if port in taken:
            continue
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((address, port))
            except OSError:
                continue
        return port
    raise ModelctlError(
        f"no free port in {PORT_RANGE.start}-{PORT_RANGE.stop - 1} on {address}; "
        "is the address assigned to this host?"
    )


def _wait_listening(address: str, port: int, process: Any, log: Path) -> None:
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    deadline = time.monotonic() + _READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            try:
                probe.connect((address, port))
            except OSError:
                time.sleep(0.05)
                continue
        # Something accepted on the port. It is ours only if our daemon is
        # still running a moment later: had another process taken the port
        # first, rsync would have failed to bind and exited by now.
        time.sleep(0.2)
        if process.poll() is None:
            return
        break
    detail = ""
    try:
        detail = log.read_text(encoding="utf-8", errors="replace").strip()[-400:]
    except OSError:
        pass
    raise ModelctlError(
        f"the rsync daemon did not start on {address}:{port}"
        + (f": {detail}" if detail else "")
    )


def _daemon_config(
    workdir: Path, staging: Path, allows: list[str], streams: int, secrets: Path
) -> Path:
    """One daemon's private configuration. Each daemon gets its own directory:
    rsync locks its pid and lock files, so two daemons cannot share them."""
    lines = [
        f"log file = {workdir / 'rsyncd.log'}",
        f"lock file = {workdir / 'rsyncd.lock'}",
        "use chroot = no",
        "reverse lookup = no",
        "timeout = 600",
        f"max connections = {streams}",
    ]
    if os.geteuid() == 0:
        # A daemon started by root would otherwise drop to "nobody" and could
        # not write into root's cache. Keep the invoking user, as over ssh.
        lines += [f"uid = {os.geteuid()}", f"gid = {os.getegid()}"]
    lines += [
        f"[{RSYNC_MODULE}]",
        f"    path = {staging}",
        "    read only = no",
        "    write only = yes",
        "    list = no",
        "    numeric ids = yes",
        "    munge symlinks = yes",
        f"    auth users = {RSYNC_USER}",
        f"    secrets file = {secrets}",
        "    strict modes = yes",
        f"    hosts allow = {' '.join(allows)}",
        "    hosts deny = *",
        "",
    ]
    config = workdir / "rsyncd.conf"
    config.write_text("\n".join(lines), encoding="utf-8")
    return config


def _stop_daemons(daemons: list[Any]) -> None:
    """Stop each daemon with its whole process group: rsync forks one child
    per connection, and a connection must not keep writing after the
    listener is gone."""
    for process in daemons:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (OSError, AttributeError):
            if process.poll() is None:
                process.terminate()
    for process in daemons:
        try:
            process.wait(timeout=5)
        except Exception:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (OSError, AttributeError):
                process.kill()


def _wait_for_end(stdin: TextIO, daemons: list[Any], timeout: int) -> None:
    """Block until stdin closes (the ssh session ended). Raises on the hard
    timeout or when a daemon exits early."""
    deadline = time.monotonic() + timeout
    try:
        descriptor: int | None = stdin.fileno()
    except (AttributeError, OSError, ValueError):
        descriptor = None
    closed = threading.Event()
    if descriptor is None:
        # No real file descriptor (tests): drain on a helper thread.
        def _drain() -> None:
            try:
                while stdin.read(4096):
                    pass
            except (OSError, ValueError):
                pass
            closed.set()

        threading.Thread(target=_drain, daemon=True).start()
    while True:
        if descriptor is None:
            if closed.wait(0.2):
                return
        else:
            # Polling the descriptor keeps the main thread in charge, so a
            # signal or the timeout can end the process cleanly.
            ready, _, _ = select.select([descriptor], [], [], 0.2)
            if ready and not os.read(descriptor, 4096):
                return
        if time.monotonic() >= deadline:
            raise ModelctlError(f"receive-listen timed out after {timeout} seconds")
        if any(process.poll() is not None for process in daemons):
            raise ModelctlError("the rsync daemon exited before the transfer ended")


def serve_receive(
    cache_dir: Path,
    staging: Path,
    *,
    binds: list[str],
    allows: list[str],
    streams: int = 1,
    timeout: int = DEFAULT_TIMEOUT_S,
    rsync: str = "rsync",
    stdin: TextIO,
    stdout: TextIO,
    popen: Callable[..., Any] = subprocess.Popen,
) -> None:
    """Serve one transfer, then clean up. Blocks until stdin closes, a daemon
    exits, or the timeout passes."""
    if not binds:
        raise ValidationError("receive-listen needs at least one --bind address")
    if not allows:
        raise ValidationError("receive-listen needs at least one --allow address")
    bind_addresses = list(dict.fromkeys(validate_listen_address(a, label="--bind") for a in binds))
    allow_addresses = list(dict.fromkeys(validate_listen_address(a, label="--allow") for a in allows))
    if not 1 <= streams <= MAX_STREAMS:
        raise ValidationError(f"--streams must be between 1 and {MAX_STREAMS}")
    if not 1 <= timeout <= MAX_TIMEOUT_S:
        raise ValidationError(f"--timeout must be between 1 and {MAX_TIMEOUT_S} seconds")
    resolved = validate_listen_staging(cache_dir, staging)
    if shutil.which(rsync) is None:
        raise ModelctlError(f"{rsync} is not installed on this host")

    secret = stdin.readline().rstrip("\r\n")
    if len(secret) < 32 or any(c.isspace() or c == ":" for c in secret):
        raise ValidationError("receive-listen needs a transfer secret on stdin")

    workdir = Path(tempfile.mkdtemp(prefix="modelctl-listen-"))
    daemons: list[Any] = []
    try:
        os.chmod(workdir, 0o700)
        secrets = workdir / "secrets"
        descriptor = os.open(secrets, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(f"{RSYNC_USER}:{secret}\n")
        listening: list[dict[str, Any]] = []
        taken: set[int] = set()
        for index, address in enumerate(bind_addresses):
            daemon_dir = workdir / f"daemon-{index}"
            daemon_dir.mkdir(mode=0o700)
            config = _daemon_config(daemon_dir, resolved, allow_addresses, streams, secrets)
            log = daemon_dir / "rsyncd.log"
            port = _free_port(address, taken)
            taken.add(port)
            process = popen(
                [
                    rsync,
                    "--daemon",
                    "--no-detach",
                    f"--config={config}",
                    f"--address={address}",
                    f"--port={port}",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=_die_with_parent,
                start_new_session=True,
            )
            daemons.append(process)
            _wait_listening(address, port, process, log)
            listening.append({"address": address, "port": port})

        stdout.write(
            json.dumps(
                {
                    "proto": LISTEN_PROTO,
                    "module": RSYNC_MODULE,
                    "user": RSYNC_USER,
                    "listen": listening,
                }
            )
            + "\n"
        )
        stdout.flush()

        # The ssh session is the lease: when the pusher goes away, so do we.
        _wait_for_end(stdin, daemons, timeout)
    finally:
        _stop_daemons(daemons)
        shutil.rmtree(workdir, ignore_errors=True)
