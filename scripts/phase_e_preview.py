"""Render the two sets of timed highlights over a single unchanged song timeline."""
import json
import subprocess

from scripts.phase_e import OUT, source, router


def timestamp(t):
    m,cs = divmod(round(t*100),6000)
    return f"0:{m:02}:{cs//100:02}.{cs%100:02}"


def preview():
    audio,_,_ = source()
    data = json.loads((OUT/"refined.json").read_text(encoding="utf8"))
    ass = ["""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 480
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,Segoe UI,40,&H00B5ABA1,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""]
    def cue(start,end,x,y,size,text):
        if end>start:
            ass.append(f"Dialogue: 0,{timestamp(start)},{timestamp(end)},Main,,0,0,0,,"
                       +r"{\pos("+f"{x},{y}"+r")\fs"+str(size)+"}"+text)
    for y,key,color,title in [(165,"ctc_end_seconds","69CCFF","01   /   ORIGINAL CTC"),
                              (355,"end_seconds","C0E676","02   /   REFINED")]:
        cue(0,420,540,y-70,22,r"{\b1\c&H"+color+r"&}"+title)
        for line in data["segments"]:
            text = line["text"]
            if any(c in text for c in "{}\\"):
                raise ValueError("ASS control characters in source")
            words = [w for w in line["words"] if w["timestamp_assigned"]]
            if not words:
                continue
            size = min(46, 1600//max(len(text),1))
            cursor = words[0]["start_seconds"]
            for w in words:
                a,b = w["source_span"]
                cue(cursor,w["start_seconds"],540,y,size,text)
                marked = text[:a]+r"{\c&H"+color+r"&}"+text[a:b]+r"{\c&HB5ABA1&}"+text[b:]
                cue(w["start_seconds"],w[key],540,y,size,marked)
                cursor = w[key]
            cue(cursor,line["end_seconds"],540,y,size,text)
    duration = (data["audio_frames_20ms"]+1)/50
    for i in range(int(duration*10)+1):
        cue(i/10,(i+1)/10,540,435,20,f"{i//600:02}:{(i//10)%60:02}.{i%10}")
    script = OUT/"compare.ass"
    script.write_text("\n".join(ass)+"\n",encoding="utf-8-sig")
    filters = "drawbox=x=80:y=246:w=920:h=1:color=0x384457:t=fill,ass="+script.as_posix()
    subprocess.run([router.ctc.settings.ffmpeg,"-y","-v","error","-f","lavfi","-i",
                    f"color=c=0x101823:s=1080x480:r=50:d={duration}","-i",str(audio),"-map","0:v","-map","1:a:0",
                    "-vf",filters,"-c:v","libx264","-crf","19","-preset","veryfast","-threads","3",
                    "-c:a","aac","-b:a","192k","-shortest","-movflags","+faststart",
                    str(OUT/"comparison.mp4")],check=True)


if __name__ == "__main__":
    preview()
