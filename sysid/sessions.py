"""Small, durable session allocator for a local dataset (no transport imports).

The ledger is authoritative: reserving an index burns it before any recording or
transport starts. flock serializes independent CLI processes; atomic replacement
and fsync protect the ledger from partial JSON writes. Use a local filesystem
with POSIX flock/rename semantics, not an object-store mount. A killed process
leaves a reserved (incomplete) entry, which is never automatically recycled.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_json(path, value):
    # Each writer needs its own temp file, including status updates from concurrent
    # sessions. Never use a shared '.tmp' filename or truncate the live ledger.
    fd, temporary = tempfile.mkstemp(prefix=".session-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


class SessionStore:
    """Counter scoped to dataset, source, and exact physical-robot identity.

    The readable slug is cosmetic; a full identity digest avoids collisions from
    escaping, truncation or punctuation. Simulator and dry-run sources are also
    separated from each other so neither can advance the hardware counter.
    """

    def __init__(self, root, robot_id, source):
        if source not in {"dry-run", "isaaclab", "hardware"}:
            raise ValueError("Unknown collection source")
        if not isinstance(robot_id, str) or not robot_id.strip():
            raise ValueError("Robot identity required")
        slug = re.sub(r"[^A-Za-z0-9_.-]", "_", robot_id)[:40]
        identity = hashlib.sha256(robot_id.encode()).hexdigest()
        self.scope = Path(root).resolve() / source / f"robot_{slug}-{identity}"
        self.path = self.scope / ".sessions.json"
        self.robot_id, self.source = robot_id, source

    @contextmanager
    def _lock(self):
        self.scope.mkdir(parents=True, exist_ok=True)
        with (self.scope / ".sessions.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _read(self):
        if not self.path.exists():
            # A deleted counter must never silently restart over existing data.
            if self.scope.exists() and any(self.scope.glob("session_*")):
                raise ValueError("Session directories exist but counter is missing")
            return dict(
                version=1,
                robot_id=self.robot_id,
                source=self.source,
                next_index=0,
                sessions={},
            )
        state = json.loads(self.path.read_text())
        if (
            state["version"] != 1
            or state["robot_id"] != self.robot_id
            or state["source"] != self.source
            or type(state["next_index"]) is not int
            or state["next_index"] < 0
            or set(state["sessions"]) != {str(i) for i in range(state["next_index"])}
        ):
            raise ValueError("Invalid session counter; refusing to reset it")
        return state

    def preview(self):
        """Nonbinding read only: no directory, lock, ledger or index is created."""
        index = self._read()["next_index"]
        name = f"session_{index:04d}"
        return index, name, self.scope / name

    def reserve(self):
        with self._lock():
            state = self._read()
            index = state["next_index"]
            name = f"session_{index:04d}"
            out = self.scope / name
            entry = dict(
                session_id=name,
                session_index=index,
                output=str(out),
                status="reserved",
                reserved_at=_now(),
            )
            state["next_index"] = index + 1
            state["sessions"][str(index)] = entry
            # Persist the burn first. Even a crash before mkdir cannot reuse it.
            _atomic_json(self.path, state)
            try:
                out.mkdir(exist_ok=False)
                _sync_directory(self.scope)
            except BaseException as error:
                entry.update(
                    status="aborted",
                    finished_at=_now(),
                    error=f"{type(error).__name__}: {error}",
                )
                _atomic_json(self.path, state)
                raise
        return Reservation(index, name, out, self.path, self)

    def finish(self, index, status, error=None):
        with self._lock():
            state = self._read()
            entry = state["sessions"][str(index)]
            if entry["status"] != "reserved":
                raise ValueError("Session already finalized")
            entry.update(status=status, finished_at=_now(), error=error)
            _atomic_json(self.path, state)


class Reservation:
    """One invocation's status, also used by the legacy explicit-output mode."""

    def __init__(self, index, name, out, status_path, store=None):
        self.index, self.name, self.out = index, name, Path(out)
        self.status_path, self.store = Path(status_path), store

    @classmethod
    def explicit(cls, out, name, index, robot_id, source):
        # Explicit overrides retain the original direct --out layout and do not
        # advance automatic counters. Exclusive creation rejects duplicate runs.
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "session_status.json"
        entry = dict(
            session_id=name,
            session_index=index,
            output=str(out.resolve()),
            robot_id=robot_id,
            source=source,
            status="reserved",
            reserved_at=_now(),
        )
        with path.open("x") as stream:
            json.dump(entry, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(out)
        return cls(index, name, out, path)

    def finish(self, status, error=None):
        if status not in {"completed", "aborted"}:
            raise ValueError("Invalid terminal session status")
        if self.store:
            self.store.finish(self.index, status, error)
        else:
            entry = json.loads(self.status_path.read_text())
            if entry["status"] != "reserved":
                raise ValueError("Session already finalized")
            entry.update(status=status, finished_at=_now(), error=error)
            _atomic_json(self.status_path, entry)
