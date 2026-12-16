import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

from src.channel_fetcher import (
    get_cc_popular_candidates,
    is_blocked_bg_title,
    mark_non_cc_video,
    verify_video_is_creative_commons,
)
from src.config import (
    ALLOW_BG_LOOP,
    AUDIO_SPEED,
    BG_DELETE_THRESHOLD_SEC,
    BG_LONG_VIDEO_MIN_SEC,
    BG_MIN_DURATION_SEC,
    BG_MIN_HEIGHT,
    BG_TRIM_EDGE_SEC,
    BG_VIDEO_SOURCE,
    FFMPEG_CRF,
    FFMPEG_PRESET,
    MIRROR_BG_VIDEO,
    PROXY_URL,
    SUBTITLE_ENABLED,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    YOUTUBE_COOKIES,
    load_bg_channel_links,
)
from src.gdrive_uploader import (
    download_bg_video,
    list_bg_videos,
    serve_bg_folder_http,
)
from src.music_maker import mix_background_music
from src.subtitle_maker import generate_animated_ass_subtitles


def _get_media_info(target: str) -> tuple[float, int, int]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height:format=duration",
        "-of",
        "json",
        target,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe দিয়ে ভিডিওর তথ্য পড়া যায়নি: {proc.stderr}")
    data = json.loads(proc.stdout or "{}")
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    streams = data.get("streams") or []
    v_stream = streams[0] if streams else {}
    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    if dur <= 0:
        raise RuntimeError("ভিডিওটির ডিউরেশন সঠিক নয়।")
    return dur, width, height


def _get_media_duration(target: str) -> float:
    dur, _, _ = _get_media_info(target)
    return dur


def _prepare_mastered_audio(raw_wav: Path, mastered_wav: Path) -> float:
    speed = max(0.5, min(2.0, float(AUDIO_SPEED)))
    filters = []
    if abs(speed - 1.0) > 0.005:
        filters.append(f"atempo={speed:.4f}")
    # শেষে ০.৭০ সেকেন্ড স্মুথ টেইল যোগ যাতে ভিডিও শেষ শব্দের সাথেই হুট করে না কাটে
    filters.extend([
        "highpass=f=65",
        "loudnorm=I=-14:TP=-1.5:LRA=9",
        "aresample=48000",
        "apad=pad_dur=0.70",
    ])
    af_chain = ",".join(filters)

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_wav),
        "-af",
        af_chain,
        "-ar",
        "48000",
        "-ac",
        "2",
        str(mastered_wav),
    ]
    print(f"[Audio] পরিচ্ছন্ন মাস্টারিং ও স্পিড ({speed:.2f}x) প্রয়োগ হচ্ছে...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg অডিও মাস্টারিং ব্যর্থ:\n{proc.stderr[-1500:]}")

    dur = float(sf.info(str(mastered_wav)).duration)
    print(f"[Audio] ফাইনাল অডিও প্রস্তুত: {dur:.2f} সেকেন্ড (48kHz Stereo)", flush=True)
    return dur


def _choose_clip_window(full_dur: float, remaining_audio: float) -> tuple[float, float, float] | None:
    edge = max(0.0, float(BG_TRIM_EDGE_SEC))
    usable_dur = full_dur - (2.0 * edge)
    if usable_dur <= 0.5:
        return None

    use_dur = min(usable_dur, remaining_audio)
    safe_start = edge
    safe_end = full_dur - edge

    if full_dur >= BG_LONG_VIDEO_MIN_SEC and (usable_dur - use_dur) > 5.0:
        slack = usable_dur - use_dur
        min_start = max(safe_start, min(60.0, safe_start + slack * 0.10))
        max_start = max(min_start, safe_end - use_dur - min(20.0, slack * 0.05))
        start_sec = round(random.uniform(min_start, max_start), 2)
    else:
        start_sec = safe_start

    return start_sec, use_dur, usable_dur


def _slice_remote_video_segment(stream_url: str, start_sec: float, use_dur: float, dest_path: Path) -> bool:
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        stream_url,
        "-t",
        f"{use_dur + 4.0:.3f}",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        str(dest_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dest_path.exists() or dest_path.stat().st_size < 10_000:
        return False

    try:
        sliced_dur = _get_media_duration(str(dest_path))
        return sliced_dur >= (use_dur * 0.90)
    except Exception:
        return False


def _select_and_download_gdrive_clips(audio_duration: float, bg_tmp_dir: Path) -> dict:
    remote_videos = list_bg_videos()
    if not remote_videos:
        raise RuntimeError("Google Drive-এর গেমপ্লে ফোল্ডারে কোনো ভিডিও পাওয়া যায়নি!")

    random.shuffle(remote_videos)
    bg_tmp_dir.mkdir(parents=True, exist_ok=True)

    remaining = audio_duration
    segments: list[dict] = []
    usable_duration_map: dict[str, float] = {}
    full_duration_map: dict[str, float] = {}
    usage_totals: dict[str, float] = {}

    with serve_bg_folder_http() as get_stream_url:
        for idx, item in enumerate(remote_videos):
            if remaining <= 0.05:
                break
            remote_name = item["Name"]
            stream_url = get_stream_url(remote_name)
            safe_local_name = f"bg_{idx:03d}_{Path(remote_name).name}"
            local_path = bg_tmp_dir / safe_local_name

            full_dur = 0.0
            try:
                full_dur = _get_media_duration(stream_url)
            except Exception as err:
                print(f"[Video] স্ট্রিম থেকে ডিউরেশন পড়া যায়নি ({remote_name}): {err}", flush=True)

            if full_dur > 0.5:
                window = _choose_clip_window(full_dur, remaining)
                if window is None:
                    print(
                        f"[Video] প্রথম ও শেষ {BG_TRIM_EDGE_SEC:.0f}s বাদ দিলে ভিডিওটি খুব ছোট ({full_dur:.1f}s), স্কিপ করা হলো: {remote_name}",
                        flush=True,
                    )
                    continue
                start_sec, use_dur, usable_dur = window
                print(
                    f"[Video] নির্বাচিত Drive ক্লিপ '{remote_name}' | পূর্ণ দৈর্ঘ্য: {full_dur/60:.1f}m | "
                    f"অংশ: {start_sec/60:.2f}m -> {(start_sec + use_dur)/60:.2f}m ({use_dur:.1f}s, শুরু/শেষ ১০s স্কিপ)...",
                    flush=True,
                )

                sliced_ok = _slice_remote_video_segment(stream_url, start_sec, use_dur, local_path)
                if sliced_ok:
                    local_start = 0.0
                else:
                    if local_path.exists():
                        local_path.unlink()
                    download_bg_video(remote_name, local_path)
                    local_start = start_sec
            else:
                download_bg_video(remote_name, local_path)
                full_dur = _get_media_duration(str(local_path))
                window = _choose_clip_window(full_dur, remaining)
                if window is None:
                    continue
                local_start, use_dur, usable_dur = window

            segments.append(
                {
                    "remote_name": remote_name,
                    "local_path": local_path,
                    "start_sec": local_start,
                    "used_duration": use_dur,
                    "full_duration": full_dur,
                    "usable_duration": usable_dur,
                }
            )
            full_duration_map[remote_name] = full_dur
            usable_duration_map[remote_name] = usable_dur
            usage_totals[remote_name] = usage_totals.get(remote_name, 0.0) + use_dur
            remaining -= use_dur

    if remaining > 0.5:
        if not ALLOW_BG_LOOP or not segments:
            raise RuntimeError(
                f"অডিওর দৈর্ঘ্য ({audio_duration:.1f}s) অনুযায়ী পর্যাপ্ত গেমপ্লে ভিডিও নেই! "
                f"আরও {remaining:.1f}s ভিডিও Google Drive ফোল্ডারে যোগ করুন।"
            )
        base_segments = list(segments)
        while remaining > 0.5:
            for seg in base_segments:
                if remaining <= 0.05:
                    break
                use_dur = min(seg["used_duration"], remaining)
                segments.append({**seg, "used_duration": use_dur})
                usage_totals[seg["remote_name"]] += use_dur
                remaining -= use_dur

    to_delete: list[dict] = []
    to_keep: list[dict] = []
    for r_name, used_sec in usage_totals.items():
        full_sec = full_duration_map[r_name]
        usable_sec = usable_duration_map[r_name]
        entry = {"remote_name": r_name, "used_sec": used_sec, "full_sec": full_sec}
        if used_sec >= (usable_sec - 0.5) or used_sec > BG_DELETE_THRESHOLD_SEC:
            to_delete.append(entry)
        else:
            to_keep.append(entry)

    first_seg = segments[0]
    return {
        "bg_source": "gdrive",
        "segments": segments,
        "to_delete": to_delete,
        "to_keep": to_keep,
        "used_bg_youtube": [],
        "thumb_source_video": first_seg["local_path"],
        "thumb_seek_sec": first_seg["start_sec"] + min(first_seg["used_duration"] * 0.25, 15.0),
    }


def _download_youtube_cc_clip(
    video_url: str,
    out_template: Path,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> Path:
    with tempfile.TemporaryDirectory() as tmpdir:
        clients = "web,mweb" if YOUTUBE_COOKIES else "android_vr,web,mweb"
        fmt_selector = (
            "bv*[height=1080]/bv*[height>=720][height<=1080]/"
            "bv*[height>=720]/best[height>=720][height<=1080]/bv*"
        )
        cmd = [
            "yt-dlp",
            "--no-warnings",
            "-f",
            fmt_selector,
            "--extractor-args",
            f"youtube:player_client={clients}",
            "-o",
            str(out_template),
        ]
        if start_sec is not None and end_sec is not None:
            cmd.extend(["--download-sections", f"*{start_sec:.2f}-{end_sec:.2f}"])

        if shutil.which("node"):
            cmd.extend(["--js-runtimes", "node"])
        if PROXY_URL:
            cmd.extend(["--proxy", PROXY_URL])
        if YOUTUBE_COOKIES:
            c_file = Path(tmpdir) / "cookies.txt"
            c_file.write_text(YOUTUBE_COOKIES, encoding="utf-8")
            cmd.extend(["--cookies", str(c_file)])

        cmd.append(video_url)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-1000:])

        parent = out_template.parent
        prefix = out_template.name.split(".")[0]
        matches = [p for p in parent.iterdir() if p.is_file() and p.name.startswith(prefix)]
        if not matches:
            raise RuntimeError("ডাউনলোড শেষে ভিডিও ফাইল পাওয়া যায়নি।")
        return matches[0]


def _select_and_download_youtube_cc_clips(
    audio_duration: float,
    bg_tmp_dir: Path,
    history: dict,
) -> dict:
    channel_links = load_bg_channel_links()
    if not channel_links:
        raise ValueError(
            "BG_VIDEO_SOURCE='youtube' সেট করা আছে, কিন্তু BG_CHANNEL_LINKS-এ কোনো চ্যানেলের লিংক দেওয়া হয়নি!"
        )

    candidates = get_cc_popular_candidates(channel_links, history)
    if not candidates:
        raise RuntimeError("প্রদত্ত চ্যানেলগুলোতে অব্যবহৃত ও উপযুক্ত কোনো Creative Commons ব্যাকগ্রাউন্ড ভিডিও পাওয়া যায়নি!")

    bg_tmp_dir.mkdir(parents=True, exist_ok=True)
    remaining = audio_duration
    segments: list[dict] = []
    used_youtube_items: dict[str, dict] = {}
    consecutive_bot_blocks = 0

    for idx, cand in enumerate(candidates):
        if remaining <= 0.05:
            break

        vid = cand["video_id"]
        v_url = cand["url"]
        cached_title = str(cand.get("title", ""))

        if is_blocked_bg_title(cached_title):
            print(f"[CC-Filter] টাইটেলে 'GTA' বা '#shorts' থাকায় স্কিপ করা হলো: {cached_title}", flush=True)
            continue

        print(f"[CC-Check] লাইসেন্স ও টাইটেল যাচাই হচ্ছে: {vid} (Rank #{cand.get('rank')}) - {cached_title[:50]}", flush=True)
        is_cc, license_str, live_dur, live_title = verify_video_is_creative_commons(vid)
        final_title = live_title or cached_title

        if is_blocked_bg_title(final_title):
            print(f"[CC-Filter] লাইভ টাইটেলে 'GTA' বা '#shorts' থাকায় স্কিপ করা হলো: {final_title}", flush=True)
            continue

        if not is_cc:
            mark_non_cc_video(history, vid, license_str)
            continue

        full_dur = float(live_dur or cand.get("duration_sec") or 0)
        if full_dur < BG_MIN_DURATION_SEC:
            print(f"[CC-BG] ভিডিওটি {BG_MIN_DURATION_SEC}s-এর কম ({full_dur:.0f}s), স্কিপ করা হলো: {vid}", flush=True)
            continue

        window = _choose_clip_window(full_dur, remaining)
        if window is None:
            continue

        start_sec, use_dur, _ = window
        print(
            f"[CC-BG] নিশ্চিত Creative Commons! HD ডাউনলোড হচ্ছে: {vid} | দৈর্ঘ্য: {full_dur/60:.1f}m | "
            f"অংশ: {start_sec/60:.2f}m -> {(start_sec + use_dur)/60:.2f}m ({use_dur:.1f}s)",
            flush=True,
        )

        out_tmpl = bg_tmp_dir / f"ytbg_{idx:03d}_{vid}.%(ext)s"
        local_path = None
        local_start = start_sec
        last_err_text = ""

        if full_dur >= 1200.0:
            try:
                local_path = _download_youtube_cc_clip(
                    v_url,
                    out_tmpl,
                    start_sec=start_sec,
                    end_sec=start_sec + use_dur + 4.0,
                )
                sliced_dur = _get_media_duration(str(local_path))
                if sliced_dur >= use_dur * 0.88:
                    local_start = 0.0
                else:
                    local_path = None
            except Exception as slice_err:
                last_err_text = str(slice_err)
                for old in bg_tmp_dir.glob(f"ytbg_{idx:03d}_{vid}.*"):
                    old.unlink(missing_ok=True)
                local_path = None

        if local_path is None:
            try:
                local_path = _download_youtube_cc_clip(v_url, out_tmpl)
                local_start = start_sec
                consecutive_bot_blocks = 0
            except Exception as dl_err:
                err_msg = f"{last_err_text} {dl_err}".strip()
                print(f"[CC-BG] ভিডিওটি ডাউনলোড ব্যর্থ হয়েছে ({vid}): {dl_err}", flush=True)
                if "confirm you" in err_msg.lower() or "not a bot" in err_msg.lower() or "403" in err_msg:
                    consecutive_bot_blocks += 1
                    if consecutive_bot_blocks >= 3:
                        raise RuntimeError(
                            "GitHub Actions আইপিকে YouTube বট হিসেবে ব্লক করছে। "
                            "YOUTUBE_COOKIES আপডেট করুন অথবা PROXY_URL সিক্রেট দিন।"
                        )
                continue

        try:
            _, dl_w, dl_h = _get_media_info(str(local_path))
            print(f"[CC-BG] ডাউনলোডকৃত রেজল্যুশন: {dl_w}x{dl_h}", flush=True)
            if dl_h and dl_h < BG_MIN_HEIGHT:
                print(
                    f"[CC-BG] রেজল্যুশন {dl_h}p (< {BG_MIN_HEIGHT}p) খুব কম হওয়ায় স্কিপ করা হলো: {vid}",
                    flush=True,
                )
                local_path.unlink(missing_ok=True)
                continue
        except Exception as probe_err:
            print(f"[CC-BG] রেজল্যুশন প্রোব সতর্কতা ({vid}): {probe_err}", flush=True)

        consecutive_bot_blocks = 0
        segments.append(
            {
                "remote_name": vid,
                "local_path": local_path,
                "start_sec": local_start,
                "used_duration": use_dur,
                "full_duration": full_dur,
            }
        )
        used_youtube_items[vid] = {
            "video_id": vid,
            "url": v_url,
            "title": final_title,
            "channel_key": cand.get("channel_key", ""),
            "rank": cand.get("rank"),
            "license": "creativeCommon",
            "used_sec": used_youtube_items.get(vid, {}).get("used_sec", 0.0) + use_dur,
        }
        remaining -= use_dur

    if not segments:
        raise RuntimeError(
            "YouTube চ্যানেল থেকে কোনো উপযুক্ত HD Creative Commons ব্যাকগ্রাউন্ড ভিডিও ডাউনলোড করা যায়নি!"
        )

    if remaining > 0.5:
        if not ALLOW_BG_LOOP:
            raise RuntimeError(f"পর্যাপ্ত Creative Commons ব্যাকগ্রাউন্ড ভিডিও পাওয়া যায়নি (বাকি {remaining:.1f}s)।")
        base_segments = list(segments)
        while remaining > 0.5:
            for seg in base_segments:
                if remaining <= 0.05:
                    break
                use_dur = min(seg["used_duration"], remaining)
                segments.append({**seg, "used_duration": use_dur})
                vid = seg["remote_name"]
                used_youtube_items[vid]["used_sec"] += use_dur
                remaining -= use_dur

    first_seg = segments[0]
    return {
        "bg_source": "youtube",
        "segments": segments,
        "to_delete": [],
        "to_keep": [],
        "used_bg_youtube": list(used_youtube_items.values()),
        "thumb_source_video": first_seg["local_path"],
        "thumb_seek_sec": first_seg["start_sec"] + min(first_seg["used_duration"] * 0.25, 15.0),
    }


def _escape_ffmpeg_path(p: Path) -> str:
    return p.as_posix().replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def create_gameplay_video(
    audio_wav: Path,
    output_mp4: Path,
    bg_tmp_dir: Path,
    script_text: str = "",
    history: dict | None = None,
) -> dict:
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    bg_tmp_dir.mkdir(parents=True, exist_ok=True)
    w, h, fps = VIDEO_WIDTH, VIDEO_HEIGHT, VIDEO_FPS

    mastered_wav = bg_tmp_dir / "mastered_voiceover.wav"
    audio_dur = _prepare_mastered_audio(audio_wav, mastered_wav)

    ass_file: Path | None = None
    sub_fonts_dir = bg_tmp_dir / "sub_fonts"
    if SUBTITLE_ENABLED and script_text.strip():
        ass_file = generate_animated_ass_subtitles(
            audio_wav=mastered_wav,
            script_text=script_text,
            out_ass=bg_tmp_dir / "captions.ass",
            fonts_dir_out=sub_fonts_dir,
        )

    final_audio_wav = bg_tmp_dir / "final_mixed_audio.wav"
    final_audio_wav = mix_background_music(mastered_wav, final_audio_wav, bg_tmp_dir)

    src_mode = BG_VIDEO_SOURCE.lower()
    if src_mode in ("youtube", "youtube_cc", "channels", "channel"):
        if history is None:
            history = {}
        plan = _select_and_download_youtube_cc_clips(audio_dur, bg_tmp_dir, history)
    else:
        plan = _select_and_download_gdrive_clips(audio_dur, bg_tmp_dir)

    segments = plan["segments"]

    print(
        f"[Video] FFmpeg দিয়ে ভিডিও তৈরি হচ্ছে ({plan['bg_source']}): {w}x{h} @ {fps}fps "
        f"(preset={FFMPEG_PRESET}, crf={FFMPEG_CRF}, mirror={'ON' if MIRROR_BG_VIDEO else 'OFF'}, "
        f"subtitles={'ON' if ass_file else 'OFF'})",
        flush=True,
    )

    cmd = ["ffmpeg", "-y", "-nostdin"]
    filter_parts = []
    concat_inputs = []
    mirror_filter = ",hflip" if MIRROR_BG_VIDEO else ""

    for idx, seg in enumerate(segments):
        if seg["start_sec"] > 0:
            cmd.extend(["-ss", f"{seg['start_sec']:.3f}"])
        cmd.extend(["-i", str(seg["local_path"])])

        extra = 0.15 if idx == len(segments) - 1 else 0.0
        dur = f"{seg['used_duration'] + extra:.3f}"
        filter_parts.append(
            f"[{idx}:v]setpts=PTS-STARTPTS,trim=duration={dur},setpts=PTS-STARTPTS,"
            f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},setsar=1{mirror_filter}[v{idx}]"
        )
        concat_inputs.append(f"[v{idx}]")

    audio_idx = len(segments)
    cmd.extend(["-i", str(final_audio_wav)])

    if ass_file is not None:
        esc_ass = _escape_ffmpeg_path(ass_file)
        esc_fonts = _escape_ffmpeg_path(sub_fonts_dir)
        filter_complex = (
            ";".join(filter_parts)
            + f";{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=0[vcat];"
            + f"[vcat]ass=filename='{esc_ass}':fontsdir='{esc_fonts}',format=yuv420p[outv]"
        )
    else:
        filter_complex = (
            ";".join(filter_parts)
            + f";{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=0,format=yuv420p[outv]"
        )

    cmd.extend([
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
        "-map",
        f"{audio_idx}:a",
        "-c:v",
        "libx264",
        "-preset",
        FFMPEG_PRESET,
        "-crf",
        str(FFMPEG_CRF),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg ভিডিও এনকোডিং ব্যর্থ:\n{proc.stderr[-2000:]}")

    if not output_mp4.exists() or output_mp4.stat().st_size == 0:
        raise RuntimeError("আউটপুট ভিডিও ফাইল তৈরি হয়নি।")

    size_mb = output_mp4.stat().st_size / (1024 * 1024)
    print(f"[Video] ভিডিও তৈরি সম্পন্ন: {output_mp4.name} ({size_mb:.2f} MB)", flush=True)
    return plan
