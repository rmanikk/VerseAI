import json
import queue
import shutil
import sqlite3
import threading
import uuid
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import settings


def now():
    return datetime.now(timezone.utc).isoformat()


class JobManager:
    def __init__(self):
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.threads = []
        self.lock = threading.RLock()
        self.heavy_work = threading.Lock()

    @contextmanager
    def db(self):
        settings.database_path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(settings.database_path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, idem TEXT, status TEXT NOT NULL, stage TEXT NOT NULL, progress INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, payload TEXT NOT NULL, error TEXT, result TEXT, parent_job_id TEXT, attempt INTEGER NOT NULL DEFAULT 1)")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_idem ON jobs(idem) WHERE idem IS NOT NULL")
        db.execute("CREATE TABLE IF NOT EXISTS attempts (job_id TEXT NOT NULL, attempt INTEGER NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY(job_id, attempt))")

        # Backward-compatible migration for existing local databases.
        columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
        if "source_released_at" not in columns:
            db.execute("ALTER TABLE jobs ADD COLUMN source_released_at TEXT")

        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def start(self):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            # Processing cannot safely resume after a crash; retain its inputs and report the interruption.
            db.execute("UPDATE jobs SET status='FAILED', stage='interrupted', error=?, updated_at=? WHERE status='PROCESSING'", (json.dumps({"code": "WORKER_RESTARTED", "message": "Processing stopped during service restart; submit a revision to retry."}), now()))
            pending = db.execute("SELECT job_id FROM jobs WHERE status='QUEUED'").fetchall()
        self.stop_event.clear()
        self.threads = [threading.Thread(target=self._worker, daemon=True, name=f"verseai-worker-{i}") for i in range(max(1, settings.max_concurrent_jobs))]
        for t in self.threads: t.start()
        for row in pending: self.q.put(row[0])

    def stop(self):
        self.stop_event.set()
        for _ in self.threads: self.q.put(None)
        for t in self.threads: t.join(timeout=5)

    def create(self, request_id, idem, payload, audio_path, parent=None, attempt=1):
        job_id = str(uuid.uuid4())
        payload.update({"audio_path": str(audio_path), "attempt_dir": str(settings.data_dir / job_id / f"attempt-{attempt}")})
        with self.lock, self.db() as db:
            if idem:
                existing = db.execute("SELECT job_id FROM jobs WHERE idem=?", (idem,)).fetchone()
                if existing: return existing[0], True
            stamp = now()
            db.execute("INSERT INTO jobs(job_id,request_id,idem,status,stage,progress,created_at,updated_at,payload,parent_job_id,attempt) VALUES(?,?,?,'QUEUED','queued',0,?,?,?,?,?)", (job_id, request_id, idem, stamp, stamp, json.dumps(payload), parent, attempt))
            db.execute("INSERT INTO attempts(job_id,attempt,payload,created_at) VALUES(?,?,?,?)", (job_id, attempt, json.dumps(payload), stamp))
        self.q.put(job_id)
        return job_id, False

    def get(self, job_id):
        with self.db() as db: row = db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    def status(self, job_id):
        row = self.get(job_id)
        if not row: return None
        return {k: row[k] for k in ("job_id", "request_id", "status", "stage", "progress", "created_at", "updated_at")} | {"error": json.loads(row["error"]) if row["error"] else None, "result_url": f"/v1/jobs/{job_id}/result" if row["status"] == "COMPLETED" else None}

    def update(self, job_id, status=None, stage=None, progress=None, result=None, error=None):
        row = self.get(job_id)
        if not row: return
        with self.db() as db:
            db.execute("UPDATE jobs SET status=?,stage=?,progress=?,updated_at=?,result=COALESCE(?,result),error=? WHERE job_id=?", (status or row["status"], stage or row["stage"], progress if progress is not None else row["progress"], now(), json.dumps(result) if result is not None else None, json.dumps(error) if error else None, job_id))

    def cancel(self, job_id):
        row = self.get(job_id)
        if not row: return False, "missing"
        with self.db() as db:
            changed = db.execute(
                "UPDATE jobs SET status='CANCELLED',stage='cancelled',updated_at=? WHERE job_id=? AND status='QUEUED'",
                (now(), job_id),
            ).rowcount
        return (True, "cancelled") if changed else (False, "not_queued")

    def revise(self, parent_id, revision, idem):
        # Serialize revision creation with source release.
        with self.lock:
            parent = self.get(parent_id)
            if not parent:
                return None, False

            if idem:
                with self.db() as db:
                    old = db.execute(
                        "SELECT job_id FROM jobs WHERE idem=?", (idem,)
                    ).fetchone()
                if old:
                    return old[0], True

            if parent["status"] not in ("COMPLETED", "FAILED"):
                return "", False

            if parent["source_released_at"]:
                return "source_released", False

            previous = json.loads(parent["payload"])
            audio = Path(previous["audio_path"])

            if not audio.is_file():
                return "source_released", False

            data = dict(previous)
            data["revision"] = revision
            data["lyrics"] = revision.get("corrected_lyrics") or data.get("lyrics")
            data["romanized_lyrics"] = revision.get("corrected_romanized_lyrics") or data.get("romanized_lyrics")

            if revision.get("category") is not None:
                data["category"] = revision["category"]

            if revision.get("language") is not None:
                data["language"] = revision["language"]

            if revision.get("synchronization_offset_ms") is not None:
                data["synchronization_offset_ms"] = revision["synchronization_offset_ms"]

            if revision.get("visual_instructions") is not None:
                data["visual_instructions"] = revision["visual_instructions"]

            if revision.get("background_provider") is not None:
                data["background_provider"] = revision["background_provider"]

            if revision.get("start_seconds") is not None:
                data["start_seconds"] = revision["start_seconds"]
                data["end_seconds"] = revision["end_seconds"]

            if revision["reason"] == "unsuitable_section":
                data["start_seconds"] = data["end_seconds"] = None
                old_result = json.loads(parent["result"]) if parent["result"] else {}
                old_sections = [
                    old_result.get("selected_section"),
                    *(old_result.get("alternatives") or []),
                ]
                data["excluded_centers"] = [
                    (section["start_seconds"] + section["end_seconds"]) / 2
                    for section in old_sections
                    if section
                ]

            return self.create(
                parent["request_id"],
                idem,
                data,
                audio,
                parent_id,
                int(parent["attempt"]) + 1,
            )

    def attempts(self, job_id):
        with self.db() as db:
            return [dict(r) for r in db.execute("WITH RECURSIVE lineage(id) AS (SELECT ? UNION ALL SELECT j.job_id FROM jobs j JOIN lineage l ON j.parent_job_id=l.id) SELECT j.job_id,j.parent_job_id,j.attempt,j.created_at,j.payload,j.status FROM jobs j JOIN lineage l ON j.job_id=l.id ORDER BY j.created_at", (job_id,)).fetchall()]

    def _worker(self):
        last_cleanup=0.0
        while not self.stop_event.is_set():
            try: job_id = self.q.get(timeout=5)
            except queue.Empty:
                if time.time()-last_cleanup>3600: self.cleanup_expired(); last_cleanup=time.time()
                continue
            try:
                if job_id is None:
                    break
                # Keep all expensive stages serialized even if more queue workers
                # are configured. A waiting job remains cancellable.
                with self.heavy_work:
                    if self.stop_event.is_set():
                        break
                    with self.db() as db:
                        claimed = db.execute(
                            "UPDATE jobs SET status='PROCESSING',stage='audio_validation',progress=5,updated_at=? "
                            "WHERE job_id=? AND status='QUEUED'", (now(), job_id),
                        ).rowcount
                    if not claimed:
                        continue
                    row = self.get(job_id)
                    payload = json.loads(row["payload"])
                    payload["job_id"] = job_id
                    payload["attempt"] = row["attempt"]
                    try:
                        from app.services.pipeline import process_job
                        result = process_job(payload, lambda stage, progress: self.update(job_id, stage=stage, progress=progress))
                        self.update(job_id, status="COMPLETED", stage="completed", progress=100, result=result)
                    except Exception as exc:
                        # The source is shared by revisions. Only remove this
                        # attempt's incomplete outputs.
                        shutil.rmtree(Path(payload["attempt_dir"]), ignore_errors=True)
                        error = {
                            "code": getattr(exc, "code", "PROCESSING_FAILED"), "message": str(exc)[:1000],
                        }
                        if getattr(exc, "processing_diagnostics", None):
                            error["processing_diagnostics"] = exc.processing_diagnostics
                        self.update(job_id, status="FAILED", stage="failed", error=error)
            finally:
                self.q.task_done()
                if time.time()-last_cleanup>3600:
                    self.cleanup_expired(); last_cleanup=time.time()

    def acknowledge(self, job_id):
        """Remove rendered artifacts after VerseServer stores them.

        Keep the original uploaded audio until normal job retention cleanup.
        Revision jobs depend on that source audio.
        """
        row = self.get(job_id)
        if not row:
            return None
        if row["status"] != "COMPLETED":
            return False

        payload = json.loads(row["payload"])
        attempt_dir = Path(payload["attempt_dir"])

        # Remove only this rendered attempt. Preserve the original audio.
        shutil.rmtree(attempt_dir, ignore_errors=True)

        return {
            "job_id": job_id,
            "artifacts": "rendered_artifacts_deleted",
            "source_audio": "retained_until_expiration",
            "status": row["status"],
        }

    def release_source(self, job_id):
        """Release source audio for a finished job and its entire revision history."""
        with self.lock:
            row = self.get(job_id)
            if not row:
                return None

            root_id = job_id
            while True:
                current = self.get(root_id)
                if not current or not current["parent_job_id"]:
                    break
                root_id = current["parent_job_id"]

            with self.db() as db:
                rows = db.execute(
                    """
                    WITH RECURSIVE lineage(job_id) AS (
                        SELECT job_id FROM jobs WHERE job_id=?
                        UNION ALL
                        SELECT j.job_id FROM jobs j
                        JOIN lineage l ON j.parent_job_id=l.job_id
                    )
                    SELECT job_id,status,payload FROM jobs
                    WHERE job_id IN (SELECT job_id FROM lineage)
                    """,
                    (root_id,),
                ).fetchall()

                if not rows:
                    return None

                active = [
                    r["job_id"] for r in rows
                    if r["status"] in ("QUEUED", "PROCESSING")
                ]
                if active:
                    return {
                        "released": False,
                        "reason": "active_jobs",
                        "active_jobs": active,
                    }

                stamp = now()
                db.execute(
                    """
                    WITH RECURSIVE lineage(job_id) AS (
                        SELECT job_id FROM jobs WHERE job_id=?
                        UNION ALL
                        SELECT j.job_id FROM jobs j
                        JOIN lineage l ON j.parent_job_id=l.job_id
                    )
                    UPDATE jobs SET source_released_at=?
                    WHERE job_id IN (SELECT job_id FROM lineage)
                    """,
                    (root_id, stamp),
                )

                source_paths = {
                    json.loads(r["payload"])["audio_path"] for r in rows
                }

            # Keep the lock until files are deleted so no revision can
            # be created between the release check and file deletion.
            for source_path in source_paths:
                source = Path(source_path)
                source.unlink(missing_ok=True)
                if source.parent.exists() and not any(source.parent.iterdir()):
                    source.parent.rmdir()

            return {
                "released": True,
                "root_job_id": root_id,
                "jobs_released": len(rows),
            }

    def cleanup_expired(self):
        from datetime import timedelta

        cutoff = datetime.now(timezone.utc) - timedelta(
            hours=settings.job_retention_hours
        )

        with self.db() as db:
            rows = db.execute(
                """
                SELECT job_id,payload,updated_at,source_released_at
                FROM jobs
                WHERE status IN ('COMPLETED','FAILED','CANCELLED')
                """
            ).fetchall()

        for row in rows:
            try:
                if datetime.fromisoformat(row["updated_at"]) >= cutoff:
                    continue

                payload = json.loads(row["payload"])

                # Rendered artifacts are temporary, regardless of source retention.
                shutil.rmtree(
                    Path(payload["attempt_dir"]).parent,
                    ignore_errors=True,
                )

                # Original audio is deleted only after explicit release.
                if row["source_released_at"]:
                    source = Path(payload["audio_path"])
                    source.unlink(missing_ok=True)

                    if source.parent.exists() and not any(source.parent.iterdir()):
                        source.parent.rmdir()

            except (ValueError, KeyError, OSError):
                continue


manager = JobManager()
