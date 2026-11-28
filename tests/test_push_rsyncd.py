"""``push --transport rsyncd``: the bulk data leaves ssh for a one-shot rsync
daemon on the remote. The end-to-end cases run a real rsync daemon on
loopback; ssh is emulated by running the remote command locally."""

from __future__ import annotations

import io
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from modelctl.errors import ModelctlError, ValidationError
from modelctl.hf_cache import load_record, receive_staged_cache, staging_path_for
from modelctl.receive_listen import (
    PORT_RANGE,
    serve_receive,
    validate_listen_address,
    validate_listen_staging,
)
from modelctl.remote import _balanced_chunks, push_model

from test_remote import COMMIT, FakeRunner, _local_cache

@pytest.fixture(autouse=True)
def isolate_state(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    # Each test gets its own temp root, so leftover listener directories of
    # one test cannot hide behind another's.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


needs_rsync = pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync not installed")
SECRET = "s" * 48


def _port_open(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.3)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _staging(cache: Path) -> Path:
    record = load_record(cache, "demo")
    staging = Path(staging_path_for(cache, record.repo, record.commit, record.files))
    staging.mkdir(parents=True, exist_ok=True)
    return staging


class _Pipe(io.StringIO):
    """stdin that stays open until the test closes it."""

    def __init__(self, first_line: str) -> None:
        super().__init__()
        self._first = first_line
        self._release = threading.Event()

    def readline(self, *args):  # type: ignore[override]
        line, self._first = self._first, ""
        return line

    def read(self, *args):  # type: ignore[override]
        self._release.wait()
        return ""

    def release(self) -> None:
        self._release.set()


def _serve_in_thread(cache: Path, staging: Path, **kwargs):
    stdin = _Pipe(kwargs.pop("secret", SECRET) + "\n")
    stdout = io.StringIO()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            serve_receive(cache, staging, stdin=stdin, stdout=stdout, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - reported to the test
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and not stdout.getvalue() and thread.is_alive():
        time.sleep(0.05)
    payload = json.loads(stdout.getvalue()) if stdout.getvalue() else None
    return thread, stdin, payload, errors


def test_balanced_chunks_spread_bytes_not_file_counts():
    sizes = {"a": 176, "b": 73, "c": 73, "d": 73, "e": 40, "f": 40, "tiny": 0}
    chunks = _balanced_chunks(list(sizes), sizes, 4)
    totals = sorted(sum(sizes[name] for name in chunk) for chunk in chunks)
    # Round-robin by name would put 176 + 40 on one stream; the largest file
    # now travels alone and the rest level out.
    assert totals == [73, 113, 113, 176]
    assert sorted(name for chunk in chunks for name in chunk) == sorted(sizes)
    assert all(chunk == sorted(chunk) for chunk in chunks)
    assert _balanced_chunks(["x"], {"x": 1}, 1) == [["x"]]
    # Deterministic for equal sizes.
    assert _balanced_chunks(["b", "a", "c"], {}, 2) == _balanced_chunks(["c", "b", "a"], {}, 2)


def test_listen_address_must_be_a_specific_ip():
    assert validate_listen_address("10.100.118.1", label="--bind") == "10.100.118.1"
    for bad in ("0.0.0.0", "::", "dgx1.lan", "", "224.0.0.1", "10.0.0.1/24", "-oProxyCommand=x"):
        with pytest.raises(ValidationError):
            validate_listen_address(bad, label="--bind")


def test_listen_staging_must_be_a_staging_directory_of_the_cache(tmp_path):
    cache = _local_cache(tmp_path)
    staging = _staging(cache)
    assert validate_listen_staging(cache, staging) == staging
    outside = tmp_path / "elsewhere" / ".modelctl-staging" / "x"
    outside.mkdir(parents=True)
    link = staging.parent / "link"
    link.symlink_to(staging)
    for bad in (cache, staging.parent, cache / "models--org--demo", outside, link, Path("relative"), staging / "missing"):
        with pytest.raises(ValidationError):
            validate_listen_staging(cache, bad)


def test_listen_refuses_bad_arguments_before_opening_anything(tmp_path):
    cache = _local_cache(tmp_path)
    staging = _staging(cache)
    base = dict(stdin=io.StringIO(SECRET + "\n"), stdout=io.StringIO())
    with pytest.raises(ValidationError):
        serve_receive(cache, staging, binds=[], allows=["127.0.0.1"], **base)
    with pytest.raises(ValidationError):
        serve_receive(cache, staging, binds=["127.0.0.1"], allows=[], **base)
    with pytest.raises(ValidationError):
        serve_receive(cache, staging, binds=["0.0.0.0"], allows=["127.0.0.1"], **base)
    with pytest.raises(ValidationError):
        serve_receive(cache, staging, binds=["127.0.0.1"], allows=["127.0.0.1"], streams=0, **base)
    with pytest.raises(ValidationError):
        serve_receive(cache, staging, binds=["127.0.0.1"], allows=["127.0.0.1"], timeout=10**9, **base)
    for secret in ("", "short", "has space " * 6, "colon:" * 8):
        with pytest.raises(ValidationError):
            serve_receive(cache, staging, binds=["127.0.0.1"], allows=["127.0.0.1"], stdin=io.StringIO(secret + "\n"), stdout=io.StringIO())
    assert not any(_port_open(port) for port in list(PORT_RANGE)[:4])


@needs_rsync
def test_listener_accepts_only_the_secret_and_the_allowed_peer_then_goes_away(tmp_path):
    cache = _local_cache(tmp_path)
    staging = _staging(cache)
    source = tmp_path / "src"
    source.mkdir()
    (source / "hello.txt").write_text("hi")

    thread, stdin, payload, errors = _serve_in_thread(cache, staging, binds=["127.0.0.1"], allows=["127.0.0.1"], streams=2)
    assert errors == [] and payload is not None
    port = payload["listen"][0]["port"]
    assert payload == {"proto": 1, "module": "push", "user": "modelctl", "listen": [{"address": "127.0.0.1", "port": port}]}
    url = f"rsync://modelctl@127.0.0.1:{port}/push/"

    def rsync(secret: str, *extra: str, src: str = f"{source}/", dst: str = url):
        pw = tmp_path / "pw"
        pw.write_text(secret + "\n")
        pw.chmod(0o600)
        return subprocess.run(["rsync", "-a", f"--password-file={pw}", *extra, src, dst], capture_output=True, text=True)

    try:
        assert rsync("wrong" * 10).returncode != 0
        assert not (staging / "hello.txt").exists()
        assert rsync(SECRET).returncode == 0
        assert (staging / "hello.txt").read_text() == "hi"
        # Write-only: nothing can be read back, and nothing outside the module.
        assert rsync(SECRET, src=url, dst=f"{tmp_path}/stolen/").returncode != 0
        assert not (tmp_path / "stolen" / "hello.txt").exists()
        assert rsync(SECRET, dst=f"rsync://modelctl@127.0.0.1:{port}/other/").returncode != 0
    finally:
        stdin.release()
        thread.join(15)
    assert not thread.is_alive()
    assert not _port_open(port)
    assert list(Path(tempfile.gettempdir()).glob("modelctl-listen-*")) == []


@needs_rsync
def test_listener_refuses_a_peer_that_is_not_allowed(tmp_path):
    cache = _local_cache(tmp_path)
    staging = _staging(cache)
    thread, stdin, payload, errors = _serve_in_thread(cache, staging, binds=["127.0.0.1"], allows=["192.0.2.7"])
    assert errors == [] and payload is not None
    port = payload["listen"][0]["port"]
    pw = tmp_path / "pw"
    pw.write_text(SECRET + "\n")
    pw.chmod(0o600)
    (tmp_path / "f").write_text("x")
    try:
        result = subprocess.run(["rsync", "-a", f"--password-file={pw}", str(tmp_path / "f"), f"rsync://modelctl@127.0.0.1:{port}/push/"], capture_output=True, text=True)
        assert result.returncode != 0
        assert not (staging / "f").exists()
    finally:
        stdin.release()
        thread.join(15)
    assert not _port_open(port)


@needs_rsync
def test_listener_stops_at_its_timeout(tmp_path):
    cache = _local_cache(tmp_path)
    staging = _staging(cache)
    thread, _stdin, payload, errors = _serve_in_thread(cache, staging, binds=["127.0.0.1"], allows=["127.0.0.1"], timeout=1)
    assert payload is not None
    port = payload["listen"][0]["port"]
    thread.join(15)
    assert not thread.is_alive()
    assert len(errors) == 1 and "timed out" in str(errors[0])
    assert not _port_open(port)


class LocalNode:
    """ssh emulated locally: remote commands run on this machine, rsync runs
    for real against the daemon the emulated remote opened."""

    def __init__(self) -> None:
        self.rsync_calls: list[list[str]] = []
        self.popen_calls: list[list[str]] = []
        self.processes: list[subprocess.Popen] = []

    @staticmethod
    def _remote(command: list[str]) -> list[str]:
        args = [argument.strip("'") for argument in command[2:]]
        return args

    def run(self, command, **kwargs):
        if command[0] == "rsync":
            self.rsync_calls.append(command)
            return subprocess.run(command, check=kwargs.get("check", False), capture_output=True, text=True)
        if any(isinstance(argument, str) and "cd; for p in " in argument for argument in command):
            return SimpleNamespace(returncode=0, stdout="/usr/local/bin/modelctl\n", stderr="")
        args = self._remote(command)
        if args[0] == "sh":
            return subprocess.run(["sh", "-c", args[2], "sh", *args[4:]], capture_output=True, text=True)
        return subprocess.run([sys.executable, "-m", "modelctl", *args[1:]], capture_output=True, text=True)

    def popen(self, command, **kwargs):
        self.popen_calls.append(command)
        args = self._remote(command)
        process = subprocess.Popen([sys.executable, "-m", "modelctl", *args[1:]], **kwargs)
        self.processes.append(process)
        return process


@needs_rsync
def test_push_rsyncd_end_to_end_through_a_real_daemon(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    files = {"config.json": b"{}", "big.safetensors": b"B" * 300_000, "mid.safetensors": b"M" * 100_000, "README.md": b"#"}
    cache = _local_cache(tmp_path, files=files)
    node = LocalNode()
    messages: list[str] = []

    result = push_model(
        cache, "demo", host="op@127.0.0.1", jobs=3, transport="rsyncd",
        runner=node.run, popen=node.popen, local_address=lambda _a: "127.0.0.1", progress=messages.append,
    )

    snapshot = cache / "models--org--demo" / "snapshots" / COMMIT
    assert result == str(snapshot)
    for name, content in files.items():
        assert (snapshot / name).read_bytes() == content
    assert load_record(cache, "demo").snapshot == snapshot.resolve()

    # Control stayed on ssh; the data went to the daemon, never through -e ssh.
    listen = node.popen_calls[0]
    assert listen[:2] == ["ssh", "op@127.0.0.1"]
    assert listen[3] == "receive-listen"
    assert listen[listen.index("--bind") + 1] == "127.0.0.1"
    assert listen[listen.index("--allow") + 1] == "127.0.0.1"
    assert listen[listen.index("--streams") + 1] == "3"
    assert len(node.rsync_calls) == 3
    for call in node.rsync_calls:
        assert "-e" not in call
        assert call[-1].startswith("rsync://modelctl@127.0.0.1:") and call[-1].endswith("/push/")
        assert any(argument.startswith("--password-file=") for argument in call)
    # The secret is on no command line and its file is gone.
    secret_files = [Path(a.split("=", 1)[1]) for call in node.rsync_calls for a in call if a.startswith("--password-file=")]
    assert all(not path.exists() for path in secret_files)
    assert all("secret" not in " ".join(call).lower().replace(".secret", "") for call in node.popen_calls)
    assert any("not encrypted" in message for message in messages)
    # The listener is gone once the push returns.
    port = int(node.rsync_calls[0][-1].split(":")[2].split("/")[0])
    assert node.processes[0].poll() is not None
    assert not _port_open(port)


def test_push_rsyncd_falls_back_to_ssh_for_an_older_remote(tmp_path):
    cache = _local_cache(tmp_path)
    fake = FakeRunner(cache)  # its probe payload lists no transports
    messages: list[str] = []

    def no_popen(*args, **kwargs):
        raise AssertionError("an older remote must not be asked to listen")

    result = push_model(cache, "demo", host="10.0.0.2", transport="rsyncd", runner=fake, popen=no_popen, progress=messages.append)
    assert result.endswith(COMMIT)
    rsync = next(call for call in fake.calls if call[0] == "rsync")
    assert "-e" in rsync and rsync[-1].startswith("10.0.0.2:")
    assert any("using ssh" in message for message in messages)


def test_push_rsyncd_needs_ip_hosts_and_a_known_transport(tmp_path):
    cache = _local_cache(tmp_path)

    class Offers(FakeRunner):
        def __call__(self, command, **kwargs):
            if "receive-cache" in command and "--probe" in command:
                return SimpleNamespace(returncode=0, stdout=json.dumps({"proto": 1, "cache": str(self.cache), "transports": ["ssh", "rsyncd"]}), stderr="")
            return super().__call__(command, **kwargs)

    def no_popen(*args, **kwargs):
        raise AssertionError("no listener for a host name")

    with pytest.raises(ModelctlError, match="needs IP addresses"):
        push_model(cache, "demo", host="op@node-b", transport="rsyncd", runner=Offers(cache), popen=no_popen)
    with pytest.raises(ModelctlError, match="unknown push transport"):
        push_model(cache, "demo", host="10.0.0.2", transport="ftp", runner=Offers(cache))


def test_push_rsyncd_reports_a_remote_that_does_not_open_the_listener(tmp_path):
    cache = _local_cache(tmp_path)

    class Offers(FakeRunner):
        def __call__(self, command, **kwargs):
            if "receive-cache" in command and "--probe" in command:
                return SimpleNamespace(returncode=0, stdout=json.dumps({"proto": 1, "cache": str(self.cache), "transports": ["rsyncd"]}), stderr="")
            return super().__call__(command, **kwargs)

    closed: list[bool] = []

    class Dead:
        stdin = io.StringIO()
        stdout = io.StringIO("")
        stderr = io.StringIO("modelctl: --bind must be a specific host address")

        def poll(self):
            return 2

        def wait(self, timeout=None):
            closed.append(True)
            return 2

        def terminate(self):
            pass

        def kill(self):
            pass

    fake = Offers(cache)
    with pytest.raises(ModelctlError, match="did not open the rsyncd listener: modelctl: --bind"):
        push_model(cache, "demo", host="10.0.0.2", transport="rsyncd", runner=fake, popen=lambda *a, **k: Dead(), local_address=lambda _a: "10.0.0.1")
    assert closed == [True]
    assert not any(call[0] == "rsync" for call in fake.calls)


def test_probe_advertises_the_transports(tmp_path):
    cache = _local_cache(tmp_path)
    assert receive_staged_cache(cache, "demo", probe=True)["transports"] == ["ssh", "rsyncd"]
