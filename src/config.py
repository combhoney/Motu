import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
LINK_FILE = ROOT_DIR / "Link.txt"
HISTORY_FILE = ROOT_DIR / "history.json"
MUSIC_DIR = ROOT_DIR / "Music"
BG_CHANNELS_FILE = ROOT_DIR / "BgChannels.txt"
FONTS_DIR = ROOT_DIR / "fonts"
OUTPUT_DIR = ROOT_DIR / "output"
MODELS_DIR = ROOT_DIR / "models"
LOCAL_KEYS_FILE = ROOT_DIR / "openrouter_keys.txt"


def env_str(name: str, default: str = "") -> str:
    val = os.getenv(name)
    if val is None:
        return default
    val = val.strip()
    return val if val else default


def env_int(name: str, default: int) -> int:
    val = env_str(name)
    return int(val) if val else default


def env_float(name: str, default: float) -> float:
    val = env_str(name)
    return float(val) if val else default


def env_bool(name: str, default: bool = False) -> bool:
    val = env_str(name).lower()
    if not val:
        return default
    return val in {"1", "true", "yes", "on"}


def load_openrouter_keys() -> list[str]:
    raw = os.getenv("OPENROUTER_API_KEYS", "").strip()
    if not raw and LOCAL_KEYS_FILE.exists():
        raw = LOCAL_KEYS_FILE.read_text(encoding="utf-8")

    keys: list[str] = []
    for line in raw.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        for part in cleaned.split(","):
            k = part.strip()
            if k and k not in keys:
                keys.append(k)

    if not keys:
        raise ValueError(
            "কোনো OpenRouter API Key পাওয়া যায়নি! "
            "GitHub Secret 'OPENROUTER_API_KEYS'-এ একটার নিচে একটা Key দিন।"
        )
    return keys


def load_supadata_keys() -> list[str]:
    raw = os.getenv("SUPADATA_API_KEYS", "").strip()
    keys: list[str] = []
    for line in raw.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        for part in cleaned.split(","):
            k = part.strip()
            if k and k not in keys:
                keys.append(k)
    return keys


def load_bg_channel_links() -> list[str]:
    raw = os.getenv("BG_CHANNEL_LINKS", "").strip()
    if not raw and BG_CHANNELS_FILE.exists():
        raw = BG_CHANNELS_FILE.read_text(encoding="utf-8")

    links: list[str] = []
    for line in raw.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        for part in cleaned.split(","):
            u = part.strip()
            if u and u not in links:
                links.append(u)
    return links


def load_bg_blocked_keywords() -> list[str]:
    raw = env_str("BG_BLOCKED_TITLE_KEYWORDS", "gta")
    kws: list[str] = []
    for line in raw.splitlines():
        for part in line.split(","):
            k = part.strip().lower()
            if k and k not in kws:
                kws.append(k)
    return kws


DEFAULT_OPENROUTER_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "baidu/ernie-5.5-flash-preview:free",
    "particle-ai/particle-1:free",
    "inclusionai/ling-3.2-flash:free",
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "recursive/flint-v1.0:free",
    "openrouter/free",
    "deepseek/deepseek-v3.2",
    "google/gemini-2.5-pro",
    "anthropic/claude-sonnet-4.6",
    "openai/gpt-4o-mini",
]


def load_openrouter_models() -> list[str]:
    custom = os.getenv("OPENROUTER_MODELS", "").strip()
    if custom:
        models = [
            m.strip()
            for line in custom.splitlines()
            for m in line.split(",")
            if m.strip() and not m.strip().startswith("#")
        ]
        if models:
            return models

    if env_bool("OPENROUTER_FREE_ONLY", False):
        return [m for m in DEFAULT_OPENROUTER_MODELS if m.endswith(":free") or m == "openrouter/free"]

    return list(DEFAULT_OPENROUTER_MODELS)


# --- Channel Most Popular & History Config ---
SOURCE_CHANNEL_URL = env_str("SOURCE_CHANNEL_URL", "")
YOUTUBE_API_KEY = env_str("YOUTUBE_API_KEY", "")
CHANNEL_MAX_SCAN_VIDEOS = env_int("CHANNEL_MAX_SCAN_VIDEOS", 500)
CHANNEL_MIN_DURATION_SEC = env_int("CHANNEL_MIN_DURATION_SEC", 185)

# --- Background Music Config ---
MUSIC_VOLUME_PERCENT = env_float("MUSIC_VOLUME_PERCENT", 20.0)
MUSIC_ALLOW_REPEAT = env_bool("MUSIC_ALLOW_REPEAT", False)

# --- Video & Background Gameplay Config ---
BG_VIDEO_SOURCE = env_str("BG_VIDEO_SOURCE", "gdrive").lower()
BG_MIN_DURATION_SEC = env_int("BG_MIN_DURATION_SEC", 185)
BG_MIN_HEIGHT = env_int("BG_MIN_HEIGHT", 720)
VIDEO_WIDTH = env_int("VIDEO_WIDTH", 1920)
VIDEO_HEIGHT = env_int("VIDEO_HEIGHT", 1080)
VIDEO_FPS = env_int("VIDEO_FPS", 30)
FFMPEG_PRESET = env_str("FFMPEG_PRESET", "veryfast")
FFMPEG_CRF = env_int("FFMPEG_CRF", 19)
BG_TRIM_EDGE_SEC = env_float("BG_TRIM_EDGE_SEC", 10.0)
BG_DELETE_THRESHOLD_SEC = env_float("BG_DELETE_THRESHOLD_SEC", 60.0)
BG_LONG_VIDEO_MIN_SEC = env_float("BG_LONG_VIDEO_MIN_SEC", 3600.0)
ALLOW_BG_LOOP = env_bool("ALLOW_BG_LOOP", True)
MIRROR_BG_VIDEO = env_bool("MIRROR_BG_VIDEO", False)

# --- Subtitle Config (প্রফেশনাল ২-৩ শব্দের ফ্রেজ + রিয়েল-টাইম Active Word Highlight) ---
SUBTITLE_ENABLED = env_bool("SUBTITLE_ENABLED", True)
SUBTITLE_MODEL = env_str("SUBTITLE_MODEL", "base.en")
SUBTITLE_MAX_WORDS = env_int("SUBTITLE_MAX_WORDS", 3)   # ৩ শব্দের স্থির ও প্রফেশনাল ফ্রেজ
SUBTITLE_FONT_SIZE = env_int("SUBTITLE_FONT_SIZE", 72)  # পরিপাটি ও ব্যালেন্সড সাইজ
SUBTITLE_MARGIN_V = env_int("SUBTITLE_MARGIN_V", 115)

# --- Thumbnail Config ---
THUMBNAIL_BLUR_RADIUS = env_int("THUMBNAIL_BLUR_RADIUS", 38)
THUMBNAIL_BRIGHTNESS = env_float("THUMBNAIL_BRIGHTNESS", 0.38)

# --- TTS & Natural American Voice Config ---
AUDIO_SPEED = env_float("AUDIO_SPEED", 1.0)
TTS_ENGINE = env_str("TTS_ENGINE", "auto")
KAGGLE_USERNAME = env_str("KAGGLE_USERNAME", "")
KAGGLE_KEY = env_str("KAGGLE_KEY", "")
KAGGLE_API_TOKEN = env_str("KAGGLE_API_TOKEN", "")
KAGGLE_CACHE_KERNEL_SLUG = env_str("KAGGLE_CACHE_KERNEL_SLUG", "qwen3-tts-model-cache")
KAGGLE_KERNEL_SLUG = env_str("KAGGLE_KERNEL_SLUG", "yt-monologue-qwen3-tts-worker")
KAGGLE_TIMEOUT_SEC = env_int("KAGGLE_TIMEOUT_SEC", 2700)

QWEN_TTS_MODEL = env_str("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
QWEN_SPEAKER = env_str("QWEN_SPEAKER", "Aiden")
QWEN_INSTRUCT = env_str("QWEN_INSTRUCT", "")

EDGE_TTS_VOICE = env_str("EDGE_TTS_VOICE", "en-US-AndrewMultilingualNeural")
EDGE_TTS_RATE = env_str("EDGE_TTS_RATE", "+0%")
KOKORO_VOICE = env_str("KOKORO_VOICE", "am_michael")
KOKORO_SPEED = env_float("KOKORO_SPEED", 1.0)

# --- Transcript & Network Config ---
PROXY_URL = env_str("PROXY_URL", "")
YOUTUBE_COOKIES = os.getenv("YOUTUBE_COOKIES", "").strip()

# --- YouTube Upload Config ---
YOUTUBE_CLIENT_ID = env_str("YOUTUBE_CLIENT_ID", "")
YOUTUBE_CLIENT_SECRET = env_str("YOUTUBE_CLIENT_SECRET", "")
YOUTUBE_REFRESH_TOKEN = env_str("YOUTUBE_REFRESH_TOKEN", "")
YOUTUBE_PRIVACY_STATUS = env_str("YOUTUBE_PRIVACY_STATUS", "public")
YOUTUBE_CATEGORY_ID = env_str("YOUTUBE_CATEGORY_ID", "22")
SKIP_UPLOAD = env_bool("SKIP_UPLOAD", False)

# --- Upload Mode Switch & Google Drive (rclone) Config ---
UPLOAD_TO_YOUTUBE = env_bool("UPLOAD_TO_YOUTUBE", False)
CLEANUP_AFTER_GDRIVE = env_bool("CLEANUP_AFTER_GDRIVE", False)
RCLONE_CONFIG = os.getenv("RCLONE_CONFIG", "").strip()
RCLONE_REMOTE_NAME = env_str("RCLONE_REMOTE_NAME", "")
GDRIVE_FOLDER_ID = env_str("GDRIVE_FOLDER_ID", "")
GDRIVE_BG_FOLDER_ID = env_str("GDRIVE_BG_FOLDER_ID", "")
