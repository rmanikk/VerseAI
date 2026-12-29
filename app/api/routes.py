import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import settings
from app.core.security import require_service_auth
from app.models.schemas import JobAccepted, JobOptions, RevisionRequest
from app.services.jobs.manager import manager
from app.services.karaoke import ASSETS

router=APIRouter(prefix="/v1", dependencies=[Depends(require_service_auth)])
MAGIC=(b"RIFF",b"\x1aE\xdf\xa3",b"OggS",b"fLaC",b"ID3",b"\xff\xfb",b"\xff\xf3",b"\xff\xf2",b"\xff\xf1",b"\xff\xf9")


@router.get("/health")
def v1_health(): return {"status":"ok","service":"verseai","api_version":"v1"}


@router.post("/jobs",status_code=202,response_model=JobAccepted)
async def submit_job(request_id: str=Form(...,min_length=1,max_length=200), options: str=Form("{}"), audio: UploadFile=File(...), idempotency_key: str|None=Header(default=None,alias="Idempotency-Key")):
    try: parsed=JobOptions.model_validate_json(options)
    except Exception as exc: raise HTTPException(422,detail={"code":"INVALID_OPTIONS","message":str(exc)[:500]}) from exc
    suffix=Path(audio.filename or "audio.bin").suffix.lower()
    if suffix not in {".wav",".mp3",".m4a",".aac",".flac",".ogg",".opus",".mp4",".webm"}:
        raise HTTPException(415,detail={"code":"UNSUPPORTED_AUDIO","message":"Supported filename extensions: wav, mp3, m4a, aac, flac, ogg, opus, mp4, webm."})
    data=await audio.read(settings.max_upload_bytes+1)
    if len(data)>settings.max_upload_bytes: raise HTTPException(413,detail={"code":"UPLOAD_TOO_LARGE","message":"Audio exceeds the configured upload limit."})
    if len(data)<12 or not any(data.startswith(sig) for sig in MAGIC) and data[4:8]!=b"ftyp":
        raise HTTPException(415,detail={"code":"INVALID_AUDIO_CONTENT","message":"File content does not match a supported audio/container signature."})
    reqdir=settings.data_dir/"uploads"/str(uuid.uuid4()); reqdir.mkdir(parents=True,exist_ok=True)
    source=reqdir/f"source{suffix}"; source.write_bytes(data)
    payload=parsed.model_dump(); payload.update({"original_filename":Path(audio.filename or "audio").name,"request_id":request_id})
    job_id,replay=manager.create(request_id,idempotency_key,payload,source)
    if replay:
        source.unlink(missing_ok=True)
        if source.parent.exists() and not any(source.parent.iterdir()): source.parent.rmdir()
    return JobAccepted(job_id=job_id,request_id=request_id,status="QUEUED",status_url=f"/v1/jobs/{job_id}",idempotent_replay=replay)


@router.get("/jobs/{job_id}")
def get_status(job_id: str):
    status=manager.status(job_id)
    if not status: raise HTTPException(404,detail={"code":"JOB_NOT_FOUND","message":"Job was not found."})
    return status


@router.delete("/jobs/{job_id}",status_code=202)
def cancel_job(job_id: str):
    ok,reason=manager.cancel(job_id)
    if reason=="missing": raise HTTPException(404,detail={"code":"JOB_NOT_FOUND","message":"Job was not found."})
    if not ok: raise HTTPException(409,detail={"code":"CANCELLATION_UNSAFE","message":"Only queued work can be cancelled safely."})
    return manager.status(job_id)


@router.get("/jobs/{job_id}/result")
def get_result(job_id: str):
    row=manager.get(job_id)
    if not row: raise HTTPException(404,detail={"code":"JOB_NOT_FOUND","message":"Job was not found."})
    if row["status"]!="COMPLETED": raise HTTPException(409,detail={"code":"RESULT_NOT_READY","message":f"Job status is {row['status']}."})
    result=json.loads(row["result"]); result["video"]["download_url"]=f"/v1/jobs/{job_id}/video"
    for key in ASSETS:
        asset = result.get("karaoke", {}).get(key)
        if asset:
            asset["download_url"] = f"/v1/jobs/{job_id}/karaoke/{key}"
            if key in {"instrumental", "video"}:
                # Retain service-to-service downloads for existing integrations.
                asset["user_visible"] = key == "video"
    result["video"]["user_visible"] = True
    return result


@router.get("/jobs/{job_id}/karaoke/{asset}")
def get_karaoke_asset(job_id: str, asset: str):
    result = get_result(job_id)
    if asset not in ASSETS or asset not in result.get("karaoke", {}):
        raise HTTPException(404, detail={"code": "ARTIFACT_UNAVAILABLE", "message": "Asset unavailable."})
    filename, media_type = ASSETS[asset]
    payload = json.loads(manager.get(job_id)["payload"])
    path = Path(payload["attempt_dir"]) / filename
    if not path.is_file():
        raise HTTPException(410, detail={"code": "ARTIFACT_EXPIRED", "message": "Asset expired."})
    return FileResponse(path, media_type=media_type, filename=f"verseai-{job_id}-{filename}")


@router.get("/jobs/{job_id}/video")
def get_video(job_id: str):
    row=manager.get(job_id)
    if not row: raise HTTPException(404,detail={"code":"JOB_NOT_FOUND","message":"Job was not found."})
    if row["status"]!="COMPLETED": raise HTTPException(409,detail={"code":"RESULT_NOT_READY","message":"Video is not ready."})
    payload=json.loads(row["payload"]); path=Path(payload["attempt_dir"])/"lyric_reel.mp4"
    if not path.is_file(): raise HTTPException(410,detail={"code":"ARTIFACT_EXPIRED","message":"The temporary result is no longer available."})
    return FileResponse(path,media_type="video/mp4",filename=f"verseai-{job_id}.mp4")


@router.get("/jobs/{job_id}/attempts")
def get_attempts(job_id: str):
    if not manager.get(job_id): raise HTTPException(404,detail={"code":"JOB_NOT_FOUND","message":"Job was not found."})
    out=[]
    for attempt in manager.attempts(job_id):
        payload=json.loads(attempt["payload"])
        out.append({"job_id":attempt["job_id"],"parent_job_id":attempt["parent_job_id"],"attempt":attempt["attempt"],"created_at":attempt["created_at"],"revision":payload.get("revision"),"status":attempt["status"]})
    return {"job_id":job_id,"attempts":out}


@router.post("/jobs/{job_id}/acknowledge")
def acknowledge(job_id: str):
    """VerseServer calls after downloading and durably storing the outputs."""
    result=manager.acknowledge(job_id)
    if result is None: raise HTTPException(404,detail={"code":"JOB_NOT_FOUND","message":"Job was not found."})
    if result is False: raise HTTPException(409,detail={"code":"ACKNOWLEDGEMENT_NOT_ALLOWED","message":"Only completed jobs can be acknowledged."})
    return result


@router.post("/jobs/{job_id}/release-source")
def release_source(job_id: str):
    """VerseServer calls after the Flow review/revision lifecycle is finished."""
    result = manager.release_source(job_id)

    if result is None:
        raise HTTPException(
            404,
            detail={"code": "JOB_NOT_FOUND", "message": "Job was not found."},
        )

    if not result["released"]:
        raise HTTPException(
            409,
            detail={
                "code": "SOURCE_RELEASE_NOT_ALLOWED",
                "message": "A job in this revision history is still active.",
                "active_jobs": result["active_jobs"],
            },
        )

    return {"job_id": job_id, **result}


@router.post("/jobs/{job_id}/revisions",status_code=202)
def revise(job_id: str, body: RevisionRequest, idempotency_key: str|None=Header(default=None,alias="Idempotency-Key")):
    revision=body.model_dump()
    idem=idempotency_key or f"revision:{job_id}:{body.revision_idempotency_key}"
    new_id,replay=manager.revise(job_id,revision,idem)
    if new_id == "source_released":
        raise HTTPException(
            409,
            detail={
                "code": "SOURCE_AUDIO_RELEASED",
                "message": "The original audio has been released; this job can no longer be revised.",
            },
        )
    if new_id == "":
        raise HTTPException(
            409,
            detail={
                "code": "REVISION_NOT_ALLOWED",
                "message": "Only completed or failed jobs can be revised.",
            },
        )
    if new_id is None:
        raise HTTPException(
            404,
            detail={"code": "JOB_NOT_FOUND", "message": "Job was not found."},
        )
    row=manager.get(new_id)
    return {"job_id":new_id,"parent_job_id":job_id,"request_id":row["request_id"],"status":row["status"],"status_url":f"/v1/jobs/{new_id}","idempotent_replay":replay}
