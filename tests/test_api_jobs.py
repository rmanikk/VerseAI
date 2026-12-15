import asyncio
import json
import queue
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException

from app.api import routes as routes_module
from app.main import health
from app.core import security
from app.services.jobs import manager as manager_module
from app.services.jobs.manager import manager

if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class ApiRouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); base=Path(self.tmp.name)
        self.old_manager_settings=manager_module.settings
        self.old_route_settings=routes_module.settings
        manager_module.settings=SimpleNamespace(database_path=base/"jobs.sqlite3",data_dir=base,max_concurrent_jobs=1,job_retention_hours=72)
        routes_module.settings=SimpleNamespace(data_dir=base,max_upload_bytes=1024*1024)
        self.old_q=manager.q; manager.q=queue.Queue()

    def tearDown(self):
        manager_module.settings=self.old_manager_settings; routes_module.settings=self.old_route_settings; manager.q=self.old_q; self.tmp.cleanup()

    def upload(self,data,name="song.wav"):
        class StubUpload:
            filename=name
            async def read(self,limit): return data
        return StubUpload()

    def drive(self,coroutine):
        try: coroutine.send(None)
        except StopIteration as result: return result.value
        raise AssertionError("Route unexpectedly awaited external I/O")

    def test_job_submit_status_and_idempotency(self):
        wav=b"RIFF"+b"\x00\x00\x00\x00"+b"WAVE"+b"fmt "+b"\x00\x00\x00\x00"
        first=self.drive(routes_module.submit_job("flow-123",json.dumps({"start_seconds":1,"end_seconds":5}),self.upload(wav),"request-1"))
        status=routes_module.get_status(first.job_id)
        self.assertEqual(status["status"],"QUEUED")
        replay=self.drive(routes_module.submit_job("flow-123","{}",self.upload(wav),"request-1"))
        self.assertEqual(replay.job_id,first.job_id)
        self.assertTrue(replay.idempotent_replay)

    def test_invalid_audio_is_rejected(self):
        with self.assertRaises(HTTPException) as ctx:
            self.drive(routes_module.submit_job("flow","{}",self.upload(b"not an audio file"),None))
        self.assertEqual(ctx.exception.status_code,415)

    def test_job_cancellation_and_revision_state(self):
        base=Path(self.tmp.name); audio=base/"input.wav"; audio.write_bytes(b"audio")
        job_id,_=manager.create("flow",None,{"target_duration_seconds":30},audio)
        ok,reason=manager.cancel(job_id)
        self.assertTrue(ok); self.assertEqual(reason,"cancelled")
        completed_id,_=manager.create("flow",None,{"target_duration_seconds":30},audio)
        manager.update(completed_id,status="COMPLETED",result={"video":{}})
        new_id,_=manager.revise(completed_id,{"reason":"general","feedback":"retry"},"revision-key")
        self.assertTrue(new_id)

    def test_acknowledgement_removes_rendered_files_but_preserves_source_audio(self):
        base=Path(self.tmp.name); audio=base/"input.wav"; audio.write_bytes(b"audio")
        job_id,_=manager.create("flow",None,{"target_duration_seconds":30},audio)
        manager.update(job_id,status="COMPLETED",result={"video":{}})
        row=manager.get(job_id); payload=__import__("json").loads(row["payload"])
        Path(payload["attempt_dir"]).mkdir(parents=True)
        (Path(payload["attempt_dir"])/"lyric_reel.mp4").write_bytes(b"video")

        result=manager.acknowledge(job_id)

        self.assertEqual(result["source_audio"],"retained_until_expiration")
        self.assertTrue(audio.exists())
        self.assertFalse(Path(payload["attempt_dir"]).exists())

        revision_id,replay=manager.revise(
            job_id,
            {"reason":"general","feedback":"Please correct the video."},
            "revision-after-acknowledgement",
        )

        self.assertTrue(revision_id)
        self.assertFalse(replay)

        revision=manager.get(revision_id)
        revision_payload=__import__("json").loads(revision["payload"])
        self.assertEqual(Path(revision_payload["audio_path"]),audio)
        self.assertTrue(audio.exists())

    def test_expired_unreleased_job_keeps_original_audio(self):
        from datetime import datetime, timedelta, timezone

        base = Path(self.tmp.name)
        audio = base / "long_review.wav"
        audio.write_bytes(b"audio")

        job_id, _ = manager.create(
            "flow-long-review", None, {"target_duration_seconds": 30}, audio
        )
        manager.update(job_id, status="COMPLETED", result={"video": {}})

        old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        with manager.db() as db:
            db.execute("UPDATE jobs SET updated_at=? WHERE job_id=?", (old, job_id))

        manager.cleanup_expired()

        self.assertTrue(audio.exists())
        self.assertTrue(manager.get(job_id))

    def test_source_release_covers_entire_revision_history(self):
        base = Path(self.tmp.name)
        audio = base / "revision_source.wav"
        audio.write_bytes(b"audio")

        first, _ = manager.create(
            "flow-revisions", None, {"target_duration_seconds": 30}, audio
        )
        manager.update(first, status="COMPLETED", result={"video": {}})

        second, _ = manager.revise(
            first,
            {"reason": "general", "feedback": "First correction"},
            "revision-one",
        )
        manager.update(second, status="COMPLETED", result={"video": {}})

        third, _ = manager.revise(
            second,
            {"reason": "general", "feedback": "Second correction"},
            "revision-two",
        )
        manager.update(third, status="COMPLETED", result={"video": {}})

        result = manager.release_source(second)

        self.assertTrue(result["released"])
        self.assertEqual(result["root_job_id"], first)
        self.assertEqual(result["jobs_released"], 3)
        self.assertFalse(audio.exists())

        for job_id in (first, second, third):
            self.assertIsNotNone(manager.get(job_id)["source_released_at"])

        # Releasing again is safe.
        replay = manager.release_source(first)
        self.assertTrue(replay["released"])

    def test_revision_rejected_after_source_release(self):
        base = Path(self.tmp.name)
        audio = base / "released_source.wav"
        audio.write_bytes(b"audio")

        job_id, _ = manager.create(
            "flow-released", None, {"target_duration_seconds": 30}, audio
        )
        manager.update(job_id, status="COMPLETED", result={"video": {}})

        released = manager.release_source(job_id)
        self.assertTrue(released["released"])
        self.assertFalse(audio.exists())

        revision_id, replay = manager.revise(
            job_id,
            {"reason": "general", "feedback": "Too late"},
            "revision-after-release",
        )

        self.assertEqual(revision_id, "source_released")
        self.assertFalse(replay)

        with manager.db() as db:
            count = db.execute(
                "SELECT COUNT(*) FROM jobs WHERE parent_job_id=?",
                (job_id,),
            ).fetchone()[0]

        self.assertEqual(count, 0)

    def test_source_release_rejected_while_revision_is_active(self):
        base = Path(self.tmp.name)
        audio = base / "active_revision.wav"
        audio.write_bytes(b"audio")

        first, _ = manager.create(
            "flow-active", None, {"target_duration_seconds": 30}, audio
        )
        manager.update(first, status="COMPLETED", result={"video": {}})

        second, _ = manager.revise(
            first,
            {"reason": "general", "feedback": "Correction"},
            "active-revision",
        )

        result = manager.release_source(first)

        self.assertFalse(result["released"])
        self.assertIn(second, result["active_jobs"])
        self.assertTrue(audio.exists())

    def test_auth_rejects_missing_secret_configuration(self):
        old=security.settings
        security.settings=SimpleNamespace(service_token="secret")
        try:
            with self.assertRaises(HTTPException) as ctx: security.require_service_auth("Bearer wrong")
            self.assertEqual(ctx.exception.status_code,401)
            self.assertEqual(security.require_service_auth("Bearer secret"),"verse-server")
        finally: security.settings=old

    def test_health_response(self):
        self.assertEqual(health(),{"status":"ok","service":"verseai","api_version":"v1"})


if __name__=="__main__": unittest.main()
