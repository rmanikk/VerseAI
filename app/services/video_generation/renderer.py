import json
import subprocess
from pathlib import Path

from app.core.config import settings


class RenderError(Exception):
    code = "RENDER_FAILED"


def _ass_time(seconds):
    cs=max(0,int(round(seconds*100)))
    return f"{cs//360000}:{(cs//6000)%60:02d}:{(cs//100)%60:02d}.{cs%100:02d}"


def _safe_ass(text):
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def render(audio_path, karaoke, out_path, width, height, fps, font="", background="dark_gradient"):
    out_path=Path(out_path); out_path.parent.mkdir(parents=True,exist_ok=True)
    ass_path=out_path.with_suffix(".ass")
    # ASS karaoke tags consume centiseconds and share the exact word timestamps returned by the API.
    header=f"""[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Main,{font or 'Arial'},{max(34,int(width*0.065))},&H00FFFFFF,&H0066D9B7,&H70000000,&H50000000,0,0,1,3,0,5,55,55,{int(height*0.24)},1\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"""
    rows=[]
    for seg in karaoke["segments"]:
        words=seg.get("words",[])
        if words:
            parts=[]
            for index,word in enumerate(words):
                next_start=words[index+1]["start_seconds"] if index+1<len(words) else word["end_seconds"]
                duration=max(1,int(round((next_start-word["start_seconds"])*100)))
                parts.append(f"{{\\k{duration}}}{_safe_ass(word['text'])} ")
            text="".join(parts).strip()
            start=min(w["start_seconds"] for w in words); end=max(w["end_seconds"] for w in words)
        else:
            text=_safe_ass(seg["text"]); start=seg["start_seconds"]; end=seg["end_seconds"]
        if end>start: rows.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Main,,0,0,0,,{text}")
    if not rows: raise RenderError("No timed lyrics are available to render.")
    ass_path.write_text(header+"\n".join(rows)+"\n",encoding="utf-8")
    # Generate a small raw gradient background locally; no image service or extra imaging package is needed.
    bg_path=out_path.with_suffix(".ppm")
    pixels=bytearray()
    for y in range(height):
        t=y/max(1,height-1)
        top=(8,10,24) if background=="dark_gradient" else (8,10,16)
        bottom=(20,24,42) if background=="dark_gradient" else top
        rgb=bytes(round(top[i]*(1-t)+bottom[i]*t) for i in range(3))
        pixels.extend(rgb*width)
    bg_path.write_bytes(f"P6\\n{width} {height}\\n255\\n".encode()+pixels)
    cmd=[settings.ffmpeg,"-y","-v","error","-loop","1","-framerate",str(fps),"-i",bg_path.name,"-ss",f"{karaoke['source_start_seconds']:.3f}","-i",str(audio_path),"-t",f"{karaoke['duration_seconds']:.3f}","-vf",f"ass={ass_path.name}","-map","0:v:0","-map","1:a:0","-c:v","libx264","-preset","ultrafast","-pix_fmt","yuv420p","-c:a","aac","-b:a","128k","-shortest",str(out_path)]
    try:
        subprocess.run(cmd,cwd=out_path.parent,capture_output=True,text=True,timeout=max(120,int(karaoke["duration_seconds"]*8)),check=True)
    except FileNotFoundError as exc: raise RenderError("FFmpeg was not found. Install FFmpeg and add it to PATH.") from exc
    except subprocess.TimeoutExpired as exc: raise RenderError("FFmpeg rendering timed out.") from exc
    except subprocess.CalledProcessError as exc: raise RenderError("FFmpeg rendering failed. Confirm the FFmpeg build includes libass, libfreetype and H.264 support.") from exc
    return {"path":str(out_path),"filename":out_path.name,"content_type":"video/mp4","width":width,"height":height,"duration_seconds":karaoke["duration_seconds"],"codec":"h264/aac","background_template":background}
