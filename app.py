#!/usr/bin/env python3
"""AI Auto Social — server clipping backend.
User pastes a link in the app; this server downloads (yt-dlp), finds
interesting moments (scene changes + audio energy), cuts vertical clips
(ffmpeg), and serves them back to the app gallery.

Only clip content you own or have permission to use. The app enforces a
permission checkbox + creator credit; this server adds the credit to captions.
"""
import os, re, json, uuid, time, math, shutil, subprocess, threading, sys
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DATA_DIR", BASE / "data"))
DATA.mkdir(parents=True, exist_ok=True)
MAX_DURATION = int(os.environ.get("MAX_DURATION_SEC", "1800"))   # 30 min cap (free tier)
MAX_HEIGHT = int(os.environ.get("MAX_HEIGHT", "720"))
JOB_TTL = int(os.environ.get("JOB_TTL_SEC", str(6 * 3600)))     # clips deleted after 6h
# A paid plan alone does not stop crashes: without a limit, every request
# starts its own download + ffmpeg at once and a small machine runs out of
# RAM/disk. Default to one clipping job at a time (raise via env on a
# bigger plan); extra requests wait in queue instead of taking it down.
MAX_CONCURRENT_JOBS = max(1, int(os.environ.get("MAX_CONCURRENT_JOBS", "1")))
MAX_QUEUED_JOBS = max(1, int(os.environ.get("MAX_QUEUED_JOBS", "20")))
job_slots = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)

HOOKS = {
    "Viral": ["Wait for the end!", "Nobody expected this!", "This broke the internet", "Watch till the end!"],
    "Aggressive": ["He lost it completely", "No mercy. Full rage mode.", "This went too far", "Angry moment of the day"],
    "Romantic": ["This moment melts hearts", "Pure love, no words needed", "The sweetest scene ever", "Love wins again"],
    "Action": ["Non-stop action!", "This fight is insane!", "Adrenaline overload", "Best action moment"],
}
TAGS = {
    "Viral": "#viral #fyp #trending #clips #shorts #usa #america",
    "Aggressive": "#aggressive #rage #intense #clips #fyp #usa #america",
    "Romantic": "#romantic #love #couplegoals #clips #fyp #usa #america",
    "Action": "#action #fight #adrenaline #clips #fyp #usa #america",
}
STYLES = list(HOOKS.keys())

app = FastAPI(title="AI Auto Social Clipping Server")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

jobs = {}          # job_id -> dict
jobs_lock = threading.Lock()

class ClipRequest(BaseModel):
    url: str
    styles: list = ["Viral"]
    clip_length: int = 30
    count: int = 4
    credit: str = ""

def set_job(jid, **kw):
    with jobs_lock:
        jobs.setdefault(jid, {}).update(kw)

def run(cmd, timeout=1200):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p

def probe_duration(path):
    p = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)], timeout=60)
    try:
        return float(p.stdout.strip())
    except Exception:
        return 0.0

def download(url, workdir):
    """Download with yt-dlp, capped quality/duration. Returns (path, title)."""
    out = str(workdir / "source.%(ext)s")
    fmt = f"bv*[height<={MAX_HEIGHT}]+ba/b[height<={MAX_HEIGHT}]/b"
    cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-warnings", "-f", fmt,
           "--merge-output-format", "mp4", "--max-filesize", "300M",
           "--socket-timeout", "30", "--retries", "3",
           "--print", "after_move:%(filepath)s", "--print", "%(title)s",
           "--print", "%(duration)s", "-o", out, url]
    p = run(cmd, timeout=900)
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "download failed").strip().splitlines()
        raise RuntimeError("Download failed: " + (tail[-1][:300] if tail else "unknown error"))
    lines = [l for l in p.stdout.strip().splitlines() if l.strip()]
    path = None; title = "Clipped video"
    for l in lines:
        if os.path.exists(l):
            path = l
    if len(lines) >= 2:
        title = lines[-2][:120] if os.path.exists(lines[-1]) else lines[0][:120]
    if title in ("NA","None",""):
        title = "Clipped video"
    if not path:
        cands = sorted(workdir.glob("source.*"))
        if not cands:
            raise RuntimeError("Download failed: no file produced")
        path = str(cands[0])
    dur = probe_duration(path)
    if dur <= 0:
        raise RuntimeError("Downloaded file is not a playable video")
    if dur > MAX_DURATION:
        raise RuntimeError(f"Video is {int(dur//60)} min — free server limit is {MAX_DURATION//60} min. "
                           "Use a shorter video or a live-stream segment link.")
    return path, title, dur

def scene_times(path, limit=400):
    """Scene-change timestamps via ffmpeg select filter."""
    p = run(["ffmpeg", "-i", str(path), "-an", "-filter:v",
             "fps=3,scale=320:-2,select='gt(scene,0.35)',showinfo", "-f", "null", "-"], timeout=600)
    times = []
    for m in re.finditer(r"pts_time:([0-9.]+)", p.stderr or ""):
        times.append(float(m.group(1)))
        if len(times) >= limit:
            break
    return times

def audio_peaks(path, duration, buckets=60):
    """RMS energy per bucket from astats, returns list of (time, rms_db)."""
    p = run(["ffmpeg", "-i", str(path), "-af",
             "astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level",
             "-f", "null", "-"], timeout=600)
    vals = []
    cur_t = None
    for line in (p.stderr or "").splitlines():
        m = re.search(r"pts_time:([0-9.]+)", line)
        if m:
            cur_t = float(m.group(1))
        m = re.search(r"RMS_level=(-?[0-9.]+|-inf)", line)
        if m and cur_t is not None:
            v = m.group(1)
            vals.append((cur_t, -90.0 if v == "-inf" else float(v)))
    if not vals:
        return []
    # bucket-max
    out = []
    span = max(duration, 1) / buckets
    for i in range(buckets):
        seg = [v for t, v in vals if i * span <= t < (i + 1) * span]
        if seg:
            out.append((i * span + span / 2, max(seg)))
    return out

def pick_starts(duration, clip_len, count, scenes, peaks):
    """Score candidate starts: scene density + audio energy; spread them out."""
    if duration <= clip_len:
        return [0.0]
    latest = duration - clip_len
    step = max(2.0, latest / 120.0)
    cands = []
    t = 0.0
    while t <= latest:
        sc = sum(1 for s in scenes if t <= s < t + clip_len)
        pk = [v for pt, v in peaks if t <= pt < t + clip_len]
        energy = (max(pk) + 60) / 60.0 if pk else 0.0   # roughly 0..1
        cands.append((sc * 1.0 + energy * 2.0, t))
        t += step
    cands.sort(reverse=True)
    chosen = []
    min_gap = max(clip_len * 0.8, duration / (count * 1.6))
    for score, t in cands:
        if all(abs(t - c) >= min_gap for c in chosen):
            chosen.append(t)
        if len(chosen) >= count:
            break
    if len(chosen) < count:  # fall back to even spread
        for i in range(count):
            t = latest * (i + 0.5) / count
            if all(abs(t - c) > 1 for c in chosen):
                chosen.append(t)
            if len(chosen) >= count:
                break
    return sorted(chosen[:count])

def esc_drawtext(s):
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace("%", "\\%")

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
]
def font_path():
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            return f
    return None

def cut_clip(src, start, length, hook, out_path):
    """Vertical 720x1280, blurred fill background, burned hook text."""
    vf = ("split[a][b];"
          "[a]scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,boxblur=20:2[bg];"
          "[b]scale=720:1280:force_original_aspect_ratio=decrease[fg];"
          "[bg][fg]overlay=(W-w)/2:(H-h)/2,fps=30")
    font = font_path()
    if font and hook:
        vf += (f",drawtext=fontfile='{font}':text='{esc_drawtext(hook)}':fontsize=44:"
               "fontcolor=white:borderw=3:bordercolor=black:x=(w-text_w)/2:y=90")
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-i", str(src),
           "-t", f"{length:.2f}", "-vf", vf,
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-threads", "2",
           "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
           "-movflags", "+faststart", str(out_path)]
    p = run(cmd, timeout=900)
    if p.returncode != 0 or not os.path.exists(out_path):
        # retry without audio (silent source) and without drawtext
        vf2 = ("split[a][b];"
               "[a]scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,boxblur=20:2[bg];"
               "[b]scale=720:1280:force_original_aspect_ratio=decrease[fg];"
               "[bg][fg]overlay=(W-w)/2:(H-h)/2,fps=30")
        p = run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-i", str(src),
                 "-t", f"{length:.2f}", "-vf", vf2, "-an",
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-threads", "2",
                 "-movflags", "+faststart", str(out_path)], timeout=900)
        if p.returncode != 0 or not os.path.exists(out_path):
            raise RuntimeError("Clip cutting failed: " + (p.stderr or "")[-300:])

def make_thumb(clip_path, thumb_path):
    run(["ffmpeg", "-y", "-v", "error", "-ss", "1", "-i", str(clip_path),
         "-frames:v", "1", "-vf", "scale=360:640", str(thumb_path)], timeout=120)

def process_job(jid, req: ClipRequest, base_url):
    workdir = DATA / jid
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        styles = [s for s in req.styles if s in STYLES] or ["Viral"]
        clip_len = max(5, min(60, int(req.clip_length or 30)))
        count = max(1, min(8, int(req.count or 4)))
        set_job(jid, status="downloading", progress=10,
                message="Downloading video from link… (free server can be slow)")
        src, title, duration = download(req.url.strip(), workdir)
        set_job(jid, status="analyzing", progress=40,
                message="Finding best moments (scene changes + audio energy)…",
                source_title=title, source_duration=round(duration, 1))
        scenes = scene_times(src)
        peaks = audio_peaks(src, duration)
        starts = pick_starts(duration, clip_len, count, scenes, peaks)
        clips = []
        for i, start in enumerate(starts):
            style = styles[i % len(styles)]
            hook = HOOKS[style][i % len(HOOKS[style])]
            set_job(jid, status="cutting",
                    progress=50 + int(45 * i / max(1, len(starts))),
                    message=f"Cutting clip {i+1} of {len(starts)} ({style})…")
            cid = f"clip{i+1}"
            out = workdir / f"{cid}.mp4"
            length = min(clip_len, max(3.0, duration - start))
            cut_clip(src, start, length, hook, out)
            thumb = workdir / f"{cid}.jpg"
            make_thumb(out, thumb)
            credit = (req.credit or "").strip()
            caption = hook + (f"\nCredit: {credit}" if credit else "") + "\n" + TAGS[style]
            clips.append({
                "id": cid, "style": style, "title": hook, "caption": caption,
                "hashtags": TAGS[style], "duration": round(probe_duration(out), 1),
                "start": round(start, 1), "size_kb": round(out.stat().st_size / 1024),
                "download_url": f"{base_url}/files/{jid}/{cid}.mp4",
                "thumbnail_url": f"{base_url}/files/{jid}/{cid}.jpg",
            })
        # remove source to save free-tier disk
        try:
            os.remove(src)
        except Exception:
            pass
        set_job(jid, status="done", progress=100, message="Clips ready",
                clips=clips, finished_at=time.time())
    except Exception as e:
        set_job(jid, status="error", progress=0, message=str(e)[:500], clips=[])

def run_job(jid, req, base_url):
    """Run at most MAX_CONCURRENT_JOBS clipping jobs at once; queue the rest."""
    if not job_slots.acquire(blocking=False):
        set_job(jid, status="queued", progress=2,
                message="Queue mein hai — pehle wale clips ban jayen to aap ke shuru honge…")
        job_slots.acquire()
    try:
        process_job(jid, req, base_url)
    finally:
        job_slots.release()

def cleanup_old():
    while True:
        time.sleep(1800)
        now = time.time()
        with jobs_lock:
            old = [j for j, d in jobs.items()
                   if now - d.get("created_at", now) > JOB_TTL]
            for j in old:
                jobs.pop(j, None)
        for j in old:
            shutil.rmtree(DATA / j, ignore_errors=True)

threading.Thread(target=cleanup_old, daemon=True).start()

@app.get("/")
def root():
    return {"service": "AI Auto Social Clipping Server", "status": "ok",
            "endpoints": ["/api/health", "POST /api/clip", "GET /api/jobs/{id}"]}

@app.get("/api/health")
def health():
    return {"ok": True, "service": "ai-auto-social-clipping",
            "max_duration_min": MAX_DURATION // 60, "time": int(time.time())}

@app.post("/api/clip")
def create_clip(req: ClipRequest, request: Request):
    url = (req.url or "").strip()
    if not re.match(r"^https?://", url):
        raise HTTPException(400, "Paste a valid http(s) video link")
    with jobs_lock:
        active = sum(1 for d in jobs.values()
                     if d.get("status") in ("queued", "downloading", "analyzing", "cutting"))
    if active >= MAX_CONCURRENT_JOBS + MAX_QUEUED_JOBS:
        raise HTTPException(429, "Server busy hai, thodi dair baad phir try karen")
    jid = uuid.uuid4().hex[:12]
    base_url = str(request.base_url).rstrip("/")
    set_job(jid, status="queued", progress=2, message="Queued…", clips=[],
            created_at=time.time())
    threading.Thread(target=run_job, args=(jid, req, base_url), daemon=True).start()
    return {"job_id": jid, "status": "queued"}

@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found (server may have restarted — free tier storage is temporary)")
        return dict(job, job_id=job_id)

@app.api_route("/files/{job_id}/{filename}", methods=["GET","HEAD"])
def serve_file(job_id: str, filename: str):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", filename) or ".." in filename:
        raise HTTPException(400, "Bad filename")
    path = DATA / job_id / filename
    if not path.exists():
        raise HTTPException(404, "File not found or expired")
    media = "video/mp4" if filename.endswith(".mp4") else "image/jpeg"
    return FileResponse(path, media_type=media, filename=filename)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
