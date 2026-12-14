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

    def test_acknowledgement_removes_temporary_files(self):
        base=Path(self.tmp.name); audio=base/"input.wav"; audio.write_bytes(b"audio")
        job_id,_=manager.create("flow",None,{"target_duration_seconds":30},audio)
        manager.update(job_id,status="COMPLETED",result={"video":{}})
        row=manager.get(job_id); payload=__import__("json").loads(row["payload"])
        Path(payload["attempt_dir"]).mkdir(parents=True)
        (Path(payload["attempt_dir"])/"lyric_reel.mp4").write_bytes(b"video")
        manager.acknowledge(job_id)
        self.assertFalse(audio.exists())
        self.assertFalse(Path(payload["attempt_dir"]).exists())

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
