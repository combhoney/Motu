import json
import random
import subprocess
from pathlib import Path

import soundfile as sf

from src.config import MUSIC_ALLOW_REPEAT, MUSIC_DIR, MUSIC_VOLUME_PERCENT

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus", ".wma"}


def _get_audio_duration(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return 0.0
    try:
        data = json.loads(proc.stdout or "{}")
        return float((data.get("format") or {}).get("duration", 0.0))
    except Exception:
        return 0.0


def _list_unique_music_files() -> list[Path]:
    if not MUSIC_DIR.exists():
        return []
    seen_resolved: set[Path] = set()
    unique_files: list[Path] = []
    for p in sorted(MUSIC_DIR.iterdir()):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTENSIONS or p.stat().st_size <= 1024:
            continue
        resolved = p.resolve()
        if resolved not in seen_resolved:
            seen_resolved.add(resolved)
            unique_files.append(p)
    return unique_files


def mix_background_music(voice_wav: Path, output_wav: Path, work_dir: Path) -> Path:
    """
    Music/ ফোল্ডার থেকে রেনডমভাবে আলাদা আলাদা ব্যাকগ্রাউন্ড মিউজিক বেছে নেয়।
    বড় ভিডিওতে একাধিক মিউজিক লাগলেও একই ভিডিওতে একই মিউজিক কখনোই দ্বিতীয়বার সিলেক্ট হবে না।
    """
    vol_pct = max(0.0, min(100.0, float(MUSIC_VOLUME_PERCENT)))
    if vol_pct <= 0.0:
        print("[Music] MUSIC_VOLUME_PERCENT = 0% থাকায় ব্যাকগ্রাউন্ড মিউজিক স্কিপ করা হলো।", flush=True)
        return voice_wav

    music_files = _list_unique_music_files()
    if not music_files:
        print("[Music] Music/ ফোল্ডারে কোনো অডিও ফাইল পাওয়া যায়নি। শুধু ভয়েসওভার ব্যবহার হবে।", flush=True)
        return voice_wav

    voice_dur = float(sf.info(str(voice_wav)).duration)
    random.shuffle(music_files)

    selected_tracks: list[tuple[Path, float]] = []
    used_track_keys: set[Path] = set()
    remaining = voice_dur

    for track in music_files:
        if remaining <= 0.1:
            break
        key = track.resolve()
        if key in used_track_keys:
            continue
        dur = _get_audio_duration(track)
        if dur <= 1.0:
            continue
        use_dur = min(dur, remaining)
        selected_tracks.append((track, use_dur))
        used_track_keys.add(key)
        remaining -= use_dur

    if remaining > 1.0 and MUSIC_ALLOW_REPEAT and selected_tracks:
        base = list(selected_tracks)
        while remaining > 1.0:
            for tr_path, _ in base:
                if remaining <= 0.1:
                    break
                dur = _get_audio_duration(tr_path)
                use_dur = min(dur, remaining)
                selected_tracks.append((tr_path, use_dur))
                remaining -= use_dur

    if not selected_tracks:
        print("[Music] বৈধ কোনো মিউজিক ট্র্যাক পাওয়া যায়নি। শুধু ভয়েসওভার ব্যবহার হবে।", flush=True)
        return voice_wav

    total_music_dur = sum(d for _, d in selected_tracks)
    if total_music_dur < voice_dur - 1.0:
        print(
            f"[Music] সতর্কতা: Music/ ফোল্ডারের সব ইউনিক ট্র্যাক মিলিয়ে {total_music_dur:.1f}s হয়েছে "
            f"(ভিডিওর দৈর্ঘ্য {voice_dur:.1f}s)। একই মিউজিক রিপিট না করতে বাকি অংশ মিউজিক ছাড়াই থাকবে "
            "(Music/ ফোল্ডারে আরও কিছু ট্র্যাক যোগ করতে পারেন)।",
            flush=True,
        )

    print(
        f"[Music] ভলিউম {vol_pct:.0f}% রেখে {len(selected_tracks)}টি আলাদা মিউজিক সিলেক্ট হয়েছে: "
        + " -> ".join(f"{p.name} ({d:.1f}s)" for p, d in selected_tracks),
        flush=True,
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    music_bus_wav = work_dir / "bg_music_bus.wav"

    cmd_music = ["ffmpeg", "-y", "-nostdin"]
    filter_parts = []
    concat_inputs = []

    for idx, (m_path, use_d) in enumerate(selected_tracks):
        cmd_music.extend(["-i", str(m_path)])
        filter_parts.append(
            f"[{idx}:a]atrim=duration={use_d:.3f},asetpts=PTS-STARTPTS,"
            f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[m{idx}]"
        )
        concat_inputs.append(f"[m{idx}]")

    vol_factor = vol_pct / 100.0
    fade_out_dur = min(2.5, max(0.5, total_music_dur * 0.15))
    fade_out_start = max(0.0, total_music_dur - fade_out_dur)

    music_filter = (
        ";".join(filter_parts)
        + f";{''.join(concat_inputs)}concat=n={len(selected_tracks)}:v=0:a=1,"
        f"afade=t=in:st=0:d=1.2,"
        f"afade=t=out:st={fade_out_start:.3f}:d={fade_out_dur:.3f},"
        f"volume={vol_factor:.4f}[outm]"
    )

    cmd_music.extend([
        "-filter_complex",
        music_filter,
        "-map",
        "[outm]",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(music_bus_wav),
    ])

    proc_m = subprocess.run(cmd_music, capture_output=True, text=True)
    if proc_m.returncode != 0 or not music_bus_wav.exists():
        raise RuntimeError(f"ব্যাকগ্রাউন্ড মিউজিক প্রসেসিং ব্যর্থ:\n{proc_m.stderr[-1500:]}")

    cmd_mix = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-i",
        str(voice_wav),
        "-i",
        str(music_bus_wav),
        "-filter_complex",
        "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,alimiter=limit=0.95[outa]",
        "-map",
        "[outa]",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(output_wav),
    ]
    proc_mix = subprocess.run(cmd_mix, capture_output=True, text=True)
    if proc_mix.returncode != 0 or not output_wav.exists():
        raise RuntimeError(f"ভয়েস ও মিউজিক মিক্সিং ব্যর্থ:\n{proc_mix.stderr[-1500:]}")

    print(f"[Music] ভয়েস + {vol_pct:.0f}% ব্যাকগ্রাউন্ড মিউজিক সফলভাবে মিক্স হয়েছে!", flush=True)
    return output_wav
