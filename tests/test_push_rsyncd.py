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
        self.lists: dict[str, list[str]] = {}
        self.listener_closed_before_metadata: bool | None = None

    @staticmethod
    def _remote(command: list[str]) -> list[str]:
        args = [argument.strip("'") for argument in command[2:]]
        return args

    def run(self, command, **kwargs):
        if command[0] == "rsync":
            self.rsync_calls.append(command)
            list_path = next(a.split("=", 1)[1] for a in command if a.startswith("--files-from="))
            self.lists[list_path] = [n.decode() for n in Path(list_path).read_bytes().split(b"\0") if n]
            if "-e" in command and self.processes:
                self.listener_closed_before_metadata = self.processes[0].poll() is not None
            if "-e" in command:
                # An ssh stream: same rsync, with the "remote" path local.
                at = command.index("-e")
                local = command[:at] + command[at + 2 : -1] + [command[-1].split(":", 1)[1]]
                return subprocess.run(local, check=kwargs.get("check", False), capture_output=True, text=True)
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
    data_calls, trusted_call = node.rsync_calls[:-1], node.rsync_calls[-1]
    assert len(data_calls) == 3
    for call in data_calls:
        assert "-e" not in call
        assert call[-1].startswith("rsync://modelctl@127.0.0.1:") and call[-1].endswith("/push/")
        assert any(argument.startswith("--password-file=") for argument in call)
    # Only repository files went through the daemon. The metadata that
    # receive-cache trusts went over ssh, last, after the listener closed.
    def listed(call):
        path = next(a.split("=", 1)[1] for a in call if a.startswith("--files-from="))
        return path

    assert "-e" in trusted_call and trusted_call[-1].startswith("op@127.0.0.1:")
    assert "modelctl-push-meta-" in listed(trusted_call)
    assert node.listener_closed_before_metadata is True
    # The secret is on no command line and its file is gone.
    secret_files = [Path(a.split("=", 1)[1]) for call in node.rsync_calls for a in call if a.startswith("--password-file=")]
    assert all(not path.exists() for path in secret_files)
    assert all("secret" not in " ".join(call).lower().replace(".secret", "") for call in node.popen_calls)
    assert any("not encrypted" in message for message in messages)
    # The listener is gone once the push returns.
    sent = [node.lists[listed(call)] for call in data_calls]
    assert sorted(name for names in sent for name in names) == sorted(files)
    assert sorted(node.lists[listed(trusted_call)]) == [
        ".cache/huggingface/download/README.md.metadata",
        ".cache/huggingface/download/big.safetensors.metadata",
        ".cache/huggingface/download/config.json.metadata",
        ".cache/huggingface/download/mid.safetensors.metadata",
        ".modelctl.json",
    ]
    assert ["big.safetensors"] in sent  # the largest file travels alone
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


def test_push_rsyncd_falls_back_to_ssh_when_no_listener_opens(tmp_path):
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
        stderr = io.StringIO("modelctl: no free port in 18730-18793 on 10.0.0.2")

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
    messages: list[str] = []
    result = push_model(cache, "demo", host="10.0.0.2", transport="rsyncd", runner=fake, popen=lambda *a, **k: Dead(), local_address=lambda _a: "10.0.0.1", progress=messages.append)
    assert result.endswith(COMMIT)
    assert closed == [True]
    rsync_calls = [call for call in fake.calls if call[0] == "rsync"]
    # One ordinary ssh stream carrying everything; no secret file, no daemon URL.
    assert len(rsync_calls) == 1 and "-e" in rsync_calls[0]
    assert not any(a.startswith("--password-file=") for a in rsync_calls[0])
    assert any("rsyncd transport unavailable" in m and "no free port" in m and "using ssh" in m for m in messages)
    assert list(Path(tempfile.gettempdir()).glob("modelctl-push-*.secret")) == []


def test_probe_advertises_the_transports(tmp_path):
    cache = _local_cache(tmp_path)
    assert receive_staged_cache(cache, "demo", probe=True)["transports"] == ["ssh", "rsyncd"]


def test_listen_rejects_odd_staging_names_and_scoped_addresses(tmp_path):
    cache = _local_cache(tmp_path)
    staging = _staging(cache)
    for name in (".snapshot-x", "not-a-commit", "d" * 40, "d" * 40 + "-a b", "d" * 40 + "-x%y"):
        odd = staging.parent / name
        odd.mkdir()
        with pytest.raises(ValidationError):
            validate_listen_staging(cache, odd)
    with pytest.raises(ValidationError):
        validate_listen_address("fe80::1%eth0", label="--bind")


def test_daemon_keeps_the_invoking_user_when_started_by_root(tmp_path, monkeypatch):
    from modelctl import receive_listen

    conf = receive_listen._daemon_config(tmp_path, tmp_path / "s", ["10.0.0.1"], 4, tmp_path / "secrets").read_text()
    assert "uid =" not in conf and "pid file" not in conf
    assert "    hosts allow = 10.0.0.1\n    hosts deny = *" in conf
    assert "    write only = yes" in conf and "    list = no" in conf and "    munge symlinks = yes" in conf
    monkeypatch.setattr(receive_listen.os, "geteuid", lambda: 0)
    monkeypatch.setattr(receive_listen.os, "getegid", lambda: 0)
    rooted = receive_listen._daemon_config(tmp_path, tmp_path / "s", ["10.0.0.1"], 4, tmp_path / "secrets").read_text()
    # Without this an rsync daemon started by root drops to "nobody".
    assert "uid = 0\ngid = 0\n[push]" in rooted


def _loopback_alias() -> bool:
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.2", 0))
        except OSError:
            return False
    return True


@needs_rsync
@pytest.mark.skipif(not _loopback_alias(), reason="127.0.0.2 is not bindable here")
def test_listener_serves_two_addresses_at_once(tmp_path):
    """One --host per fabric lane: two daemons, each with its own files."""
    cache = _local_cache(tmp_path)
    staging = _staging(cache)
    thread, stdin, payload, errors = _serve_in_thread(cache, staging, binds=["127.0.0.1", "127.0.0.2"], allows=["127.0.0.1", "127.0.0.2"], streams=2)
    assert errors == [] and payload is not None
    assert [entry["address"] for entry in payload["listen"]] == ["127.0.0.1", "127.0.0.2"]
    ports = [entry["port"] for entry in payload["listen"]]
    assert len(set(ports)) == 2
    pw = tmp_path / "pw"
    pw.write_text(SECRET + "\n")
    pw.chmod(0o600)
    try:
        for index, (address, port) in enumerate(zip(["127.0.0.1", "127.0.0.2"], ports)):
            source = tmp_path / f"lane{index}"
            source.write_text(str(index))
            done = subprocess.run(["rsync", "-a", f"--password-file={pw}", f"--address={address}", str(source), f"rsync://modelctl@{address}:{port}/push/"], capture_output=True, text=True)
            assert done.returncode == 0, done.stderr
            assert (staging / f"lane{index}").read_text() == str(index)
    finally:
        stdin.release()
        thread.join(15)
    assert not any(_port_open(port) for port in ports)


@needs_rsync
def test_listener_confines_a_hostile_writer_to_the_staging_directory(tmp_path):
    cache = _local_cache(tmp_path)
    staging = _staging(cache)
    outside = tmp_path / "outside"
    outside.mkdir()
    source = tmp_path / "evil"
    source.mkdir()
    (source / "f").write_text("one")
    thread, stdin, payload, errors = _serve_in_thread(cache, staging, binds=["127.0.0.1"], allows=["127.0.0.1"], streams=4)
    assert errors == [] and payload is not None
    port = payload["listen"][0]["port"]
    url = f"rsync://modelctl@127.0.0.1:{port}/push/"
    pw = tmp_path / "pw"
    pw.write_text(SECRET + "\n")
    pw.chmod(0o600)

    def rsync(*args: str):
        return subprocess.run(["rsync", "-a", f"--password-file={pw}", *args], capture_output=True, text=True)

    try:
        assert rsync(f"{source}/", url).returncode == 0
        (source / "f").write_text("two!")
        rsync("--backup", "--backup-dir=../../../../outside", f"{source}/", url)
        rsync("--backup", f"--backup-dir={outside}", f"{source}/", url)
        rsync(f"--temp-dir={outside}", f"{source}/", url)
        rsync(f"--partial-dir={outside}", f"{source}/", url)
        rsync(str(source / "f"), f"rsync://modelctl@127.0.0.1:{port}/push/../../outside/x")
        # A symlink out of the module, then a write "through" it.
        (source / "link").symlink_to(outside)
        rsync(f"{source}/", url)
        through = tmp_path / "through"
        (through / "link").mkdir(parents=True)
        (through / "link" / "pwn").write_text("x")
        rsync("--keep-dirlinks", f"{through}/", url)
    finally:
        stdin.release()
        thread.join(15)
    assert list(outside.iterdir()) == []
    link = staging / "link"
    assert not link.is_symlink() or not Path(str(link.readlink())).is_absolute() or str(link.readlink()).startswith("/rsyncd-munged/")


def _listen_cli(cache: Path, staging: Path, *extra: str) -> subprocess.Popen:
    process = subprocess.Popen(
        [sys.executable, "-m", "modelctl", "receive-listen", "--cache-dir", str(cache), "--staging", str(staging), "--bind", "127.0.0.1", "--allow", "127.0.0.1", *extra],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    process.stdin.write(SECRET + "\n")
    process.stdin.flush()
    return process


@needs_rsync
@pytest.mark.parametrize("ending", ["stdin-eof", "sigterm", "sighup", "timeout"])
def test_listen_cli_always_takes_the_listener_and_its_files_down(tmp_path, ending):
    """The real command, with a real pipe on stdin, ended every way it can end."""
    import signal as signals

    cache = _local_cache(tmp_path)
    staging = _staging(cache)
    process = _listen_cli(cache, staging, *(["--timeout", "1"] if ending == "timeout" else []))
    try:
        port = json.loads(process.stdout.readline())["listen"][0]["port"]
        assert _port_open(port)
        if ending == "stdin-eof":
            process.stdin.close()
        elif ending == "sigterm":
            process.send_signal(signals.SIGTERM)
        elif ending == "sighup":
            process.send_signal(signals.SIGHUP)
        code = process.wait(timeout=20)
        stderr = process.stderr.read()
    finally:
        if process.poll() is None:
            process.kill()
    assert not _port_open(port)
    assert list(Path(tempfile.gettempdir()).glob("modelctl-listen-*")) == []
    # A clean end, not an interpreter crash on a blocked stdin reader.
    assert "Fatal Python error" not in stderr
    assert code == {"stdin-eof": 0, "sigterm": 143, "sighup": 129}.get(ending, code)
    if ending == "timeout":
        assert code != 0 and "timed out" in stderr


@needs_rsync
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="parent-death signal is Linux-only")
def test_daemon_dies_when_the_listen_process_is_killed(tmp_path):
    cache = _local_cache(tmp_path)
    staging = _staging(cache)
    process = _listen_cli(cache, staging)
    try:
        port = json.loads(process.stdout.readline())["listen"][0]["port"]
        assert _port_open(port)
        process.kill()  # no cleanup code runs
        process.wait(timeout=10)
        deadline = time.monotonic() + 10
        while _port_open(port) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _port_open(port)
    finally:
        if process.poll() is None:
            process.kill()
