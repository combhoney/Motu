import json
import random
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
from googleapiclient.discovery import build

from src.config import (
    BG_MIN_DURATION_SEC,
    BG_TRIM_EDGE_SEC,
    CHANNEL_MAX_SCAN_VIDEOS,
    CHANNEL_MIN_DURATION_SEC,
    HISTORY_FILE,
    PROXY_URL,
    YOUTUBE_API_KEY,
    YOUTUBE_COOKIES,
    load_bg_blocked_keywords,
)


def is_short_metadata(title: str, description: str = "", tags: list[str] | None = None) -> bool:
    """
    টাইটেল, ডেসক্রিপশন বা ট্যাগে #short / #shorts থাকলে True রিটার্ন করে।
    """
    combined = f"{title or ''}\n{description or ''}".lower()
    if re.search(r"#shorts?\b", combined):
        return True
    if tags:
        for t in tags:
            tl = str(t).strip().lower()
            if tl in ("short", "shorts", "#short", "#shorts"):
                return True
    return False


def _is_youtube_short_url(video_id: str) -> bool:
    """
    youtube.com/shorts/<id> চেক করে:
    YouTube যদি রিডাইরেক্ট না করে 200 OK দেয়, তবে সেটি নিশ্চিতভাবেই একটি Short।
    রিডাইরেক্ট (303 -> /watch?v=...) হলে সেটি লং-ফরমেট ভিডিও।
    """
    try:
        resp = requests.head(
            f"https://www.youtube.com/shorts/{video_id}",
            allow_redirects=False,
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        if resp.status_code == 200:
            return True
    except Exception:
        pass
    return False


def is_blocked_bg_title(title: str) -> bool:
    if not title:
        return False
    low = title.lower()
    if re.search(r"#shorts?\b", low):
        return True
    for kw in load_bg_blocked_keywords():
        pattern = r"(?<![a-z])" + re.escape(kw)
        if re.search(pattern, low):
            return True
    return False


def is_channel_url(url: str) -> bool:
    u = url.strip()
    if not u:
        return False
    if u.startswith("@"):
        return True
    parsed = urlparse(u)
    host = parsed.netloc.lower()
    if host and "youtube.com" not in host and "youtu.be" not in host:
        return False
    path = parsed.path.strip("/")
    if not path:
        return False
    first = path.split("/")[0]
    return first.startswith("@") or first in ("channel", "c", "user")


def normalize_channel_key(url: str) -> str:
    u = url.strip()
    if u.startswith("@"):
        return f"https://www.youtube.com/{u.split('/')[0]}"
    parsed = urlparse(u)
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if parts and parts[0].startswith("@"):
        return f"https://www.youtube.com/{parts[0]}"
    if len(parts) >= 2 and parts[0] in ("channel", "c", "user"):
        return f"https://www.youtube.com/{parts[0]}/{parts[1]}"
    return u.rstrip("/")


def load_history() -> dict:
    default = {
        "channels": {},
        "processed_video_ids": [],
        "processed_links": [],
        "skipped_short_ids": [],
        "bg_channels": {},
        "used_bg_video_ids": [],
        "used_bg_videos": [],
        "rejected_non_cc_ids": [],
    }
    if not HISTORY_FILE.exists():
        return default
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return default
        for k, v in default.items():
            data.setdefault(k, v)
        return data
    except Exception:
        return default


def save_history(history: dict) -> None:
    HISTORY_FILE.write_text(
        json.dumps(history, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _parse_iso8601_duration(dur: str) -> int:
    m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", dur or "")
    if not m:
        return 0
    return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)


def _fetch_popular_via_youtube_api(
    channel_url: str,
    require_cc: bool = False,
    min_duration_sec: int = CHANNEL_MIN_DURATION_SEC,
    filter_blocked_titles: bool = False,
    exclude_shorts: bool = True,
) -> tuple[str, list[dict]]:
    if not YOUTUBE_API_KEY:
        raise RuntimeError("YOUTUBE_API_KEY সেট করা নেই।")

    youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
    norm_url = normalize_channel_key(channel_url)
    parsed = urlparse(norm_url)
    parts = [p for p in parsed.path.strip("/").split("/") if p]

    ch_resp = None
    if len(parts) >= 2 and parts[0] == "channel":
        ch_resp = youtube.channels().list(part="id,contentDetails,snippet", id=parts[1]).execute()
    elif parts and parts[0].startswith("@"):
        ch_resp = youtube.channels().list(
            part="id,contentDetails,snippet", forHandle=f"@{parts[0].lstrip('@')}"
        ).execute()
    elif len(parts) >= 2 and parts[0] == "user":
        ch_resp = youtube.channels().list(part="id,contentDetails,snippet", forUsername=parts[1]).execute()
    elif len(parts) >= 2 and parts[0] == "c":
        s_resp = youtube.search().list(part="snippet", q=parts[1], type="channel", maxResults=1).execute()
        s_items = s_resp.get("items") or []
        if s_items:
            cid = s_items[0]["snippet"]["channelId"]
            ch_resp = youtube.channels().list(part="id,contentDetails,snippet", id=cid).execute()

    items = (ch_resp or {}).get("items") or []
    if not items:
        raise RuntimeError(f"YouTube API দিয়ে চ্যানেলটি খুঁজে পাওয়া যায়নি: {channel_url}")

    channel_id = items[0]["id"]
    uploads_id = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
    channel_title = items[0]["snippet"].get("title", norm_url)
    print(f"[Channel] চ্যানেল পাওয়া গেছে: '{channel_title}' ({channel_id})", flush=True)

    video_ids: list[str] = []
    next_page = None
    while len(video_ids) < CHANNEL_MAX_SCAN_VIDEOS:
        pl_resp = (
            youtube.playlistItems()
            .list(
                part="contentDetails",
                playlistId=uploads_id,
                maxResults=50,
                pageToken=next_page,
            )
            .execute()
        )
        for pl_item in pl_resp.get("items") or []:
            vid = (pl_item.get("contentDetails") or {}).get("videoId")
            if vid:
                video_ids.append(vid)
        next_page = pl_resp.get("nextPageToken")
        if not next_page:
            break

    popular_list: list[dict] = []
    skipped_shorts = 0
    skipped_blocked = 0

    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        v_resp = (
            youtube.videos()
            .list(part="snippet,contentDetails,statistics,status", id=",".join(batch))
            .execute()
        )
        for v in v_resp.get("items") or []:
            snippet = v.get("snippet") or {}
            status = v.get("status") or {}
            if snippet.get("liveBroadcastContent", "none") != "none":
                continue
            if status.get("privacyStatus") not in (None, "public"):
                continue

            v_title = str(snippet.get("title", ""))
            v_desc = str(snippet.get("description", ""))
            v_tags = snippet.get("tags") or []

            if exclude_shorts and is_short_metadata(v_title, v_desc, v_tags):
                skipped_shorts += 1
                continue

            if filter_blocked_titles and is_blocked_bg_title(v_title):
                skipped_blocked += 1
                continue

            license_val = str(status.get("license", "youtube"))
            if require_cc and license_val != "creativeCommon":
                continue

            dur_sec = _parse_iso8601_duration((v.get("contentDetails") or {}).get("duration", ""))
            if dur_sec < min_duration_sec:
                if exclude_shorts:
                    skipped_shorts += 1
                continue

            views = int((v.get("statistics") or {}).get("viewCount", 0) or 0)
            vid = v["id"]
            popular_list.append(
                {
                    "video_id": vid,
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "title": v_title,
                    "view_count": views,
                    "duration_sec": dur_sec,
                    "license": license_val,
                }
            )

    popular_list.sort(key=lambda x: x["view_count"], reverse=True)
    for rank_idx, entry in enumerate(popular_list, start=1):
        entry["rank"] = rank_idx

    label = "Creative Commons Long" if require_cc else "Popular Long-Format"
    print(
        f"[Channel] '{channel_title}' থেকে {len(popular_list)}টি {label} ভিডিও পাওয়া গেছে "
        f"(Shorts/<{min_duration_sec}s বাদ: {skipped_shorts}টি"
        + (f", ব্লকড টাইটেল বাদ: {skipped_blocked}টি" if skipped_blocked else "")
        + ")।",
        flush=True,
    )
    return channel_id, popular_list


def _fetch_popular_via_yt_dlp(
    channel_url: str,
    min_duration_sec: int = CHANNEL_MIN_DURATION_SEC,
    filter_blocked_titles: bool = False,
    exclude_shorts: bool = True,
) -> tuple[str, list[dict]]:
    norm_url = normalize_channel_key(channel_url)
    # /videos ট্যাব শুধু লং-ফরমেট ভিডিও দেখায় (/shorts ট্যাব বাদ দিয়ে)
    target_url = f"{norm_url}/videos" if not norm_url.endswith("/videos") else norm_url

    with tempfile.TemporaryDirectory() as tmpdir:
        clients = "web,mweb,android" if YOUTUBE_COOKIES else "web"
        cmd = [
            "yt-dlp",
            "--no-warnings",
            "--flat-playlist",
            "--dump-single-json",
            "--playlist-end",
            str(CHANNEL_MAX_SCAN_VIDEOS),
            "--extractor-args",
            f"youtube:player_client={clients}",
        ]
        if shutil.which("node"):
            cmd.extend(["--js-runtimes", "node"])
        if PROXY_URL:
            cmd.extend(["--proxy", PROXY_URL])
        if YOUTUBE_COOKIES:
            c_file = Path(tmpdir) / "cookies.txt"
            c_file.write_text(YOUTUBE_COOKIES, encoding="utf-8")
            cmd.extend(["--cookies", str(c_file)])

        cmd.append(target_url)
        print(f"[Channel] yt-dlp দিয়ে লং-ফরমেট ভিডিও তালিকা আনা হচ্ছে: {target_url}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(
                f"yt-dlp দিয়ে চ্যানেল লিস্ট আনা যায়নি। YOUTUBE_API_KEY সিক্রেট যোগ করুন।\n"
                f"বিস্তারিত: {proc.stderr[-800:]}"
            )

        data = json.loads(proc.stdout)
        channel_id = str(data.get("channel_id") or data.get("id") or "")
        popular_list: list[dict] = []

        for e in data.get("entries") or []:
            if not e:
                continue
            vid = str(e.get("id", "")).strip()
            if not vid or len(vid) != 11:
                continue
            v_title = str(e.get("title") or "")
            if exclude_shorts and is_short_metadata(v_title):
                continue
            if filter_blocked_titles and is_blocked_bg_title(v_title):
                continue
            dur_sec = int(e.get("duration") or 0)
            if dur_sec and dur_sec < min_duration_sec:
                continue
            views = int(e.get("view_count") or 0)
            popular_list.append(
                {
                    "video_id": vid,
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "title": v_title,
                    "view_count": views,
                    "duration_sec": dur_sec,
                    "license": "unknown_flat",
                }
            )

        if any(x["view_count"] > 0 for x in popular_list):
            popular_list.sort(key=lambda x: x["view_count"], reverse=True)

        for rank_idx, entry in enumerate(popular_list, start=1):
            entry["rank"] = rank_idx

        print(f"[Channel] yt-dlp থেকে {len(popular_list)}টি লং-ফরমেট ভিডিও পাওয়া গেছে।", flush=True)
        return channel_id, popular_list


def _fetch_channel_popular_videos(
    channel_url: str,
    require_cc: bool = False,
    min_duration_sec: int = CHANNEL_MIN_DURATION_SEC,
    filter_blocked_titles: bool = False,
    exclude_shorts: bool = True,
) -> tuple[str, list[dict]]:
    if YOUTUBE_API_KEY:
        try:
            return _fetch_popular_via_youtube_api(
                channel_url,
                require_cc=require_cc,
                min_duration_sec=min_duration_sec,
                filter_blocked_titles=filter_blocked_titles,
                exclude_shorts=exclude_shorts,
            )
        except Exception as api_err:
            print(f"[Channel] YouTube Data API ব্যর্থ হয়েছে ({api_err}), yt-dlp চেষ্টা করা হচ্ছে...", flush=True)

    return _fetch_popular_via_yt_dlp(
        channel_url,
        min_duration_sec=min_duration_sec,
        filter_blocked_titles=filter_blocked_titles,
        exclude_shorts=exclude_shorts,
    )


def _is_cache_fresh(cached_at_iso: str, max_days: int = 14) -> bool:
    if not cached_at_iso:
        return False
    try:
        dt = datetime.fromisoformat(cached_at_iso.replace("Z", "+00:00"))
        age_days = (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0
        return age_days <= max_days
    except Exception:
        return False


def _is_valid_long_candidate(item: dict, processed_ids: set[str], skipped_shorts: set[str]) -> bool:
    vid = str(item.get("video_id", ""))
    if not vid or vid in processed_ids or vid in skipped_shorts:
        return False
    dur = int(item.get("duration_sec") or 0)
    if dur > 0 and dur < CHANNEL_MIN_DURATION_SEC:
        return False
    if is_short_metadata(str(item.get("title", ""))):
        return False
    return True


def pick_next_popular_video_from_channel(channel_url: str, history: dict) -> dict | None:
    """
    সোর্স চ্যানেলের Most Popular তালিকা থেকে শুধুমাত্র লং-ফরমেট (Shorts বাদ দিয়ে)
    পরবর্তী অব্যবহৃত ভিডিও বাছাই করে।
    """
    ch_key = normalize_channel_key(channel_url)
    channels_map = history.setdefault("channels", {})
    ch_state = channels_map.get(ch_key) or {}

    last_rank = int(ch_state.get("last_popular_rank", 0) or 0)
    queue: list[dict] = ch_state.get("popular_queue") or []
    processed_ids = set(history.get("processed_video_ids") or [])
    skipped_shorts = set(history.get("skipped_short_ids") or [])

    # পুরোনো ক্যাশে ছোট (Shorts) ভিডিও থেকে গেলে বা মেয়াদোত্তীর্ণ হলে রিফ্রেশ করা
    has_old_short_cache = any(
        0 < int(it.get("duration_sec") or 0) < CHANNEL_MIN_DURATION_SEC for it in queue
    )
    if not queue or has_old_short_cache or not _is_cache_fresh(str(ch_state.get("cached_at", ""))):
        channel_id, queue = _fetch_channel_popular_videos(
            channel_url,
            require_cc=False,
            min_duration_sec=CHANNEL_MIN_DURATION_SEC,
            exclude_shorts=True,
        )
        ch_state = {
            "channel_id": channel_id,
            "last_popular_rank": last_rank,
            "total_popular_cached": len(queue),
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "popular_queue": queue,
        }
        channels_map[ch_key] = ch_state

    ordered_candidates = [
        item for item in queue if int(item.get("rank", 0)) > last_rank and _is_valid_long_candidate(item, processed_ids, skipped_shorts)
    ] + [
        item for item in queue if int(item.get("rank", 0)) <= last_rank and _is_valid_long_candidate(item, processed_ids, skipped_shorts)
    ]

    for item in ordered_candidates:
        vid = str(item.get("video_id", ""))
        # রিয়েল-টাইম /shorts/<id> রিডাইরেক্ট যাচাই
        if _is_youtube_short_url(vid):
            print(f"[Channel] {vid} একটি YouTube Short হওয়ায় স্কিপ করা হলো।", flush=True)
            history.setdefault("skipped_short_ids", []).append(vid)
            skipped_shorts.add(vid)
            continue

        return {
            "channel_key": ch_key,
            "rank": int(item.get("rank", 0)),
            "video_id": vid,
            "url": item["url"],
            "title": item.get("title", ""),
            "view_count": item.get("view_count", 0),
            "duration_sec": int(item.get("duration_sec") or 0),
            "history_ref": history,
        }

    return None


def record_video_in_history(
    history: dict,
    video_id: str,
    url: str,
    title: str = "",
    channel_key: str | None = None,
    rank: int | None = None,
) -> None:
    processed_ids = history.setdefault("processed_video_ids", [])
    if video_id not in processed_ids:
        processed_ids.append(video_id)

    processed_links = history.setdefault("processed_links", [])
    processed_links.append(
        {
            "rank": rank,
            "source_channel": channel_key,
            "video_id": video_id,
            "url": url,
            "title": title,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    if channel_key and rank is not None:
        ch_state = history.setdefault("channels", {}).setdefault(channel_key, {})
        prev_rank = int(ch_state.get("last_popular_rank", 0) or 0)
        ch_state["last_popular_rank"] = max(prev_rank, int(rank))

    save_history(history)
    print(
        f"[History] history.json আপডেট হয়েছে -> Script Source Video: {video_id}"
        + (f" (Popular Rank #{rank})" if rank else ""),
        flush=True,
    )


def verify_video_is_creative_commons(video_id: str) -> tuple[bool, str, int, str]:
    if YOUTUBE_API_KEY:
        try:
            youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
            resp = youtube.videos().list(part="snippet,status,contentDetails", id=video_id).execute()
            items = resp.get("items") or []
            if not items:
                return False, "not_found_or_private", 0, ""
            lic = str((items[0].get("status") or {}).get("license", "youtube"))
            dur_sec = _parse_iso8601_duration(
                (items[0].get("contentDetails") or {}).get("duration", "")
            )
            live_title = str((items[0].get("snippet") or {}).get("title", ""))
            return (lic == "creativeCommon"), lic, dur_sec, live_title
        except Exception as api_err:
            print(f"[CC-Check] YouTube API লাইসেন্স চেক ব্যর্থ ({api_err}), yt-dlp দিয়ে চেক হচ্ছে...", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        clients = "web,mweb" if YOUTUBE_COOKIES else "android_vr,web,mweb"
        cmd = [
            "yt-dlp",
            "--no-warnings",
            "--dump-single-json",
            "--skip-download",
            "--extractor-args",
            f"youtube:player_client={clients}",
        ]
        if shutil.which("node"):
            cmd.extend(["--js-runtimes", "node"])
        if PROXY_URL:
            cmd.extend(["--proxy", PROXY_URL])
        if YOUTUBE_COOKIES:
            c_file = Path(tmpdir) / "cookies.txt"
            c_file.write_text(YOUTUBE_COOKIES, encoding="utf-8")
            cmd.extend(["--cookies", str(c_file)])

        cmd.append(f"https://www.youtube.com/watch?v={video_id}")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, "yt_dlp_check_failed", 0, ""

        info = json.loads(proc.stdout)
        lic = str(info.get("license") or "")
        dur_sec = int(info.get("duration") or 0)
        live_title = str(info.get("title") or "")
        is_cc = "creative commons" in lic.lower() or lic == "creativeCommon"
        return is_cc, (lic or "standard_youtube"), dur_sec, live_title


def get_cc_popular_candidates(channel_urls: list[str], history: dict) -> list[dict]:
    bg_channels_map = history.setdefault("bg_channels", {})
    used_ids = set(history.get("used_bg_video_ids") or [])
    rejected_ids = set(history.get("rejected_non_cc_ids") or [])
    min_dur = max(BG_MIN_DURATION_SEC, int(2 * BG_TRIM_EDGE_SEC + 5))

    per_channel_lists: list[list[dict]] = []
    shuffled_channels = list(channel_urls)
    random.shuffle(shuffled_channels)

    for ch_url in shuffled_channels:
        ch_key = normalize_channel_key(ch_url)
        ch_state = bg_channels_map.get(ch_key) or {}
        last_rank = int(ch_state.get("last_popular_rank", 0) or 0)
        queue: list[dict] = ch_state.get("popular_queue") or []

        if not queue or not _is_cache_fresh(str(ch_state.get("cached_at", ""))):
            channel_id, queue = _fetch_channel_popular_videos(
                ch_url,
                require_cc=bool(YOUTUBE_API_KEY),
                min_duration_sec=min_dur,
                filter_blocked_titles=True,
                exclude_shorts=True,
            )
            ch_state = {
                "channel_id": channel_id,
                "last_popular_rank": last_rank,
                "total_popular_cached": len(queue),
                "cached_at": datetime.now(timezone.utc).isoformat(),
                "popular_queue": queue,
            }
            bg_channels_map[ch_key] = ch_state

        def _is_eligible(item: dict) -> bool:
            dur = int(item.get("duration_sec") or 0)
            if dur and dur < min_dur:
                return False
            return (
                item.get("video_id") not in used_ids
                and item.get("video_id") not in rejected_ids
                and not is_blocked_bg_title(str(item.get("title", "")))
            )

        after_last = [
            {**item, "channel_key": ch_key}
            for item in queue
            if int(item.get("rank", 0)) > last_rank and _is_eligible(item)
        ]
        before_last = [
            {**item, "channel_key": ch_key}
            for item in queue
            if int(item.get("rank", 0)) <= last_rank and _is_eligible(item)
        ]
        combined = after_last + before_last
        if combined:
            per_channel_lists.append(combined)

    interleaved: list[dict] = []
    max_len = max((len(lst) for lst in per_channel_lists), default=0)
    for i in range(max_len):
        for lst in per_channel_lists:
            if i < len(lst):
                interleaved.append(lst[i])

    return interleaved


def mark_non_cc_video(history: dict, video_id: str, license_str: str) -> None:
    rejected = history.setdefault("rejected_non_cc_ids", [])
    if video_id not in rejected:
        rejected.append(video_id)
    print(f"[CC-Check] সতর্কতা: {video_id} Creative Commons নয় (license='{license_str}'), বাদ দেওয়া হলো!", flush=True)


def record_used_bg_videos(history: dict, used_bg_items: list[dict]) -> None:
    if not used_bg_items:
        return
    used_ids = history.setdefault("used_bg_video_ids", [])
    used_list = history.setdefault("used_bg_videos", [])
    bg_channels_map = history.setdefault("bg_channels", {})

    for item in used_bg_items:
        vid = item["video_id"]
        if vid not in used_ids:
            used_ids.append(vid)
        used_list.append(
            {
                "video_id": vid,
                "url": item["url"],
                "title": item.get("title", ""),
                "source_channel": item.get("channel_key", ""),
                "rank": item.get("rank"),
                "license": item.get("license", "creativeCommon"),
                "used_sec": round(float(item.get("used_sec", 0.0)), 2),
                "used_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        ch_key = item.get("channel_key")
        rank = item.get("rank")
        if ch_key and rank is not None:
            ch_state = bg_channels_map.setdefault(ch_key, {})
            prev_r = int(ch_state.get("last_popular_rank", 0) or 0)
            ch_state["last_popular_rank"] = max(prev_r, int(rank))

    save_history(history)
    print(
        f"[History] ব্যবহৃত {len(used_bg_items)}টি Creative Commons ব্যাকগ্রাউন্ড লিংক history.json-এ সেভ হয়েছে।",
        flush=True,
    )
