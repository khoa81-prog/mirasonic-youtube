"""Mirasonic worker: anonymous YouTube Music search + stream proxy.

GET /search?q=...&limit=..  -> {"tracks": [...]}
GET /stream/{video_id}      -> proxied audio bytes (Range-aware)

No auth, no DB, no disk writes. Everything cached is a plain in-memory dict.
"""
import asyncio
import logging
import os
import re
import time
from typing import Optional
from urllib.parse import urlparse, parse_qs

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

logging.basicConfig(level=logging.INFO)
# httpx/httpcore log every request URL at INFO level by default, which would
# leak the signed (ip+sig) googlevideo URL straight into the logs. Only our
# own "worker" logger (videoId + status only) may run at INFO.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("worker")


class _RedactRestQuery(logging.Filter):
    """Uvicorn's access log prints the full request line, query string and all.

    Subsonic sends the username and password with every single request as
    `u`/`p`/`t`/`s`, so without this filter the credentials end up in
    `docker logs` in plain text — which is exactly what happened on the very
    first deployment. Our own `worker.subsonic` logger only ever prints
    parameter names, but uvicorn keeps its own log and knows nothing about
    that discipline.

    Only `/rest` is redacted: `/search?q=…` and `/stream/{id}` carry no
    secrets, and every measurement in this project was taken against them.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 3 and isinstance(args[2], str):
            path = args[2]
            if path.startswith("/rest/") and "?" in path:
                record.args = args[:2] + (path.split("?", 1)[0] + "?<redacted>",) + args[3:]
        return True


logging.getLogger("uvicorn.access").addFilter(_RedactRestQuery())

# Search region. Must match the country the server reaches YouTube from:
# stream resolution happens from the server's real IP, and a mismatch makes
# search return tracks that then fail to resolve.
REGION = os.environ.get("REGION", "US")

HOME_URL = "https://music.youtube.com/"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36"
)
STREAM_EXPIRE_MARGIN_SECONDS = 600  # refresh 10 min before the signed URL expires
# The "Songs" filter for /youtubei/v1/search. Without it a query like
# "green day" comes back as an artist card plus a jumble of clips and albums —
# a 2026-08-26 measurement returned 5 songs. With it: 20 songs per page and a
# continuation token. Same value ytmusicapi uses.
SEARCH_PARAMS_SONGS = "EgWKAQIIAWoMEA4QChADEAQQCRAF"
SEARCH_PAGE_SIZE = 20
YDL_OPTS = {
    "quiet": True,
    "no_warnings": True,
    "skip_download": True,
    "format": "bestaudio[ext=m4a]/bestaudio",
    "socket_timeout": 20,
}
UNAVAILABLE_MARKERS = (
    "unavailable",
    "private",
    "not available",
    "removed",
    "restricted",
    "region",
    "no longer",
    # Age gate: never resolves anonymously, and retrying will not help, so
    # this is a 404 rather than a 502. Deliberately NOT matching "sign in" as
    # a whole — the phrase "Sign in to confirm you're not a bot" means the
    # anti-bot system tripped, which is temporary and must stay a 502.
    "confirm your age",
    "age-restricted",
    "age restricted",
)

app = FastAPI()

# ponytail: plain module-level dicts, no eviction — fine for a single-owner
# personal server; add an LRU cap if this ever runs long enough to matter.
_config_cache: Optional[dict] = None
_stream_cache: dict[str, dict] = {}

# Bounds concurrent /youtubei/v1/player calls (track-duration lookups for the
# Subsonic layer). Pitfall #1 in docs/PITFALLS.md: a queue of requests from one
# address reads as a bot and earns the whole server a captcha.
_player_semaphore = asyncio.Semaphore(8)

# One client for the whole process rather than a fresh one per request. A
# player pulls a track as a dozen separate range requests, and with a
# client-per-request each one paid for a new TLS handshake to googlevideo:
# measured 2026-08-26 at 0.22 s on a cold connection against 0.035 s on a
# reused one. The pool removes that handshake.
_upstream_client: Optional[httpx.AsyncClient] = None


def get_upstream_client() -> httpx.AsyncClient:
    global _upstream_client
    if _upstream_client is None or _upstream_client.is_closed:
        _upstream_client = httpx.AsyncClient(
            timeout=None,
            limits=httpx.Limits(max_keepalive_connections=20, keepalive_expiry=300),
        )
    return _upstream_client



async def get_innertube_config(client: httpx.AsyncClient) -> dict:
    """Fetch + cache INNERTUBE_API_KEY / CLIENT_NAME / CLIENT_VERSION from the
    YT Music homepage. Cached forever in-process — the page is 547 KB and the
    values live for hours, so re-fetching per search is wasteful."""
    global _config_cache
    if _config_cache is not None:
        return _config_cache
    resp = await client.get(
        HOME_URL,
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9",
            # ponytail: EU-geolocated IPs get redirected to a GDPR consent
            # page instead of the homepage; this is yt-dlp's own bypass cookie.
            "Cookie": "SOCS=CAI",
        },
        follow_redirects=True,
        timeout=20,
    )
    resp.raise_for_status()
    html = resp.text
    config = {}
    for key in ("INNERTUBE_API_KEY", "INNERTUBE_CLIENT_NAME", "INNERTUBE_CLIENT_VERSION"):
        match = re.search(rf'"{key}":"([^"]+)"', html)
        if not match:
            raise ValueError(f"missing {key} in homepage")
        config[key] = match.group(1)
    _config_cache = config
    return config


def parse_duration(text: str) -> Optional[int]:
    """Parse 'M:SS' or 'H:MM:SS'. All parts but the first must be 0..59."""
    parts = text.strip().split(":")
    if len(parts) not in (2, 3) or not all(p.isdigit() for p in parts):
        return None
    nums = [int(p) for p in parts]
    if any(not (0 <= n <= 59) for n in nums[1:]):
        return None
    total = 0
    for n in nums:
        total = total * 60 + n
    return total


def _runs(column: dict, renderer_key: str) -> list:
    return column.get(renderer_key, {}).get("text", {}).get("runs", [])


def _best_thumbnail(thumbnails: list) -> Optional[str]:
    """Largest thumbnail in the list. Same shape in search results and in the
    videoDetails of a /player response."""
    if not thumbnails:
        return None
    return max(thumbnails, key=lambda t: t.get("width", 0) * t.get("height", 0)).get("url")


def _parse_item(renderer: dict) -> Optional[dict]:
    flex_columns = renderer.get("flexColumns", [])
    if not flex_columns:
        return None

    title_runs = _runs(flex_columns[0], "musicResponsiveListItemFlexColumnRenderer")
    if not title_runs:
        return None
    title_run = title_runs[0]
    title = title_run.get("text")
    watch = title_run.get("navigationEndpoint", {}).get("watchEndpoint", {})
    music_video_type = (
        watch.get("watchEndpointMusicSupportedConfigs", {})
        .get("watchEndpointMusicConfig", {})
        .get("musicVideoType")
    )
    if music_video_type != "MUSIC_VIDEO_TYPE_ATV":
        return None

    video_id = renderer.get("playlistItemData", {}).get("videoId") or watch.get("videoId")
    if not video_id or not title:
        return None

    artist = None
    album = None
    for column in flex_columns[1:]:
        for run in _runs(column, "musicResponsiveListItemFlexColumnRenderer"):
            page_type = (
                run.get("navigationEndpoint", {})
                .get("browseEndpoint", {})
                .get("browseEndpointContextSupportedConfigs", {})
                .get("browseEndpointContextMusicConfig", {})
                .get("pageType")
            )
            if page_type == "MUSIC_PAGE_TYPE_ARTIST" and artist is None:
                artist = run.get("text")
            elif page_type == "MUSIC_PAGE_TYPE_ALBUM" and album is None:
                album = run.get("text")
        if artist and album:
            break
    if not artist:
        return None
    # album stays None for singles (no MUSIC_PAGE_TYPE_ALBUM run at all) — callers
    # that need a non-empty album (subsonic.py) fall back to the title themselves.

    artwork_url = _best_thumbnail(
        renderer.get("thumbnail", {})
        .get("musicThumbnailRenderer", {})
        .get("thumbnail", {})
        .get("thumbnails", [])
    )

    fixed_runs = [
        r for c in renderer.get("fixedColumns", [])
        for r in _runs(c, "musicResponsiveListItemFixedColumnRenderer")
    ]
    flex_runs = [
        r for c in flex_columns for r in _runs(c, "musicResponsiveListItemFlexColumnRenderer")
    ]
    duration_seconds = None
    for run in fixed_runs + flex_runs:
        duration_seconds = parse_duration(run.get("text", ""))
        if duration_seconds is not None:
            break

    return {
        "id": video_id,
        "title": title,
        "artist": artist,
        "album": album,
        "artworkURL": artwork_url,
        "durationSeconds": duration_seconds,
    }


def _shelves(data: dict) -> list:
    """Response shelves. A continuation arrives in a different wrapper than the
    first page does."""
    continuation = data.get("continuationContents", {}).get("musicShelfContinuation")
    if continuation is not None:
        return [continuation]

    shelves = []
    tabs = data.get("contents", {}).get("tabbedSearchResultsRenderer", {}).get("tabs", [])
    for tab in tabs:
        sections = (
            tab.get("tabRenderer", {})
            .get("content", {})
            .get("sectionListRenderer", {})
            .get("contents", [])
        )
        for section in sections:
            for key in ("musicShelfRenderer", "musicCardShelfRenderer", "itemSectionRenderer"):
                shelf = section.get(key)
                if shelf:
                    shelves.append(shelf)
    return shelves


def parse_search_page(data: dict, limit: int) -> tuple[list, Optional[str]]:
    """Tracks on this page plus the token for the next one.

    The token is only handed back when the page fit inside `limit` entirely:
    otherwise a client following it would skip over the truncated tail.
    """
    tracks = []
    # The same track arrives in several shelves at once (the "top result" card
    # duplicates a row from the song list), and every duplicate ate a slot in
    # the window the client asked for. Measured 2026-08-27 on one query: 78
    # positions across 5 pages against 54 unique ones — a quarter wasted.
    seen: set[str] = set()
    token = None
    for shelf in _shelves(data):
        for item in shelf.get("contents") or []:
            renderer = item.get("musicResponsiveListItemRenderer")
            if not renderer:
                continue
            track = _parse_item(renderer)
            if track and track["id"] not in seen:
                seen.add(track["id"])
                tracks.append(track)
        if token is None:
            continuations = shelf.get("continuations") or []
            if continuations:
                token = continuations[0].get("nextContinuationData", {}).get("continuation")

    if len(tracks) > limit:
        return tracks[:limit], None
    return tracks, token


def parse_search_response(data: dict, limit: int) -> list:
    return parse_search_page(data, limit)[0]


@app.get("/")
async def root():
    """The server has no web UI, and without this route the address opened in
    a browser answers a bare 404 — which reads as "the server is broken" twice
    out of two. This page does nothing except confirm the process is alive."""
    return Response(
        "Mirasonic worker.\n\n"
        "There is no web UI and there never will be: playback happens in a\n"
        "Subsonic client. The API lives at /rest/{action}.view — point your\n"
        "client at this address.\n",
        media_type="text/plain; charset=utf-8",
    )


@app.get("/search")
async def search(q: str = "", limit: int = SEARCH_PAGE_SIZE, continuation: str = ""):
    """A page of songs. `continuation` from a previous response returns the next.

    When following a continuation, `q` is not needed — the token already
    carries the query.
    """
    if not continuation and not q.strip():
        return JSONResponse({"error": "empty_query"}, status_code=400)
    limit = max(1, min(50, limit))
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            config = await get_innertube_config(client)
            params = {"key": config["INNERTUBE_API_KEY"], "prettyPrint": "false"}
            body = {
                "context": {
                    "client": {
                        "clientName": config["INNERTUBE_CLIENT_NAME"],
                        "clientVersion": config["INNERTUBE_CLIENT_VERSION"],
                        "hl": "en",
                        "gl": REGION,
                    }
                }
            }
            if continuation:
                params["continuation"] = continuation
            else:
                body["query"] = q
                body["params"] = SEARCH_PARAMS_SONGS
            resp = await client.post(
                f"{HOME_URL}youtubei/v1/search",
                params=params,
                json=body,
                headers={
                    "Content-Type": "application/json",
                    "X-YouTube-Client-Name": "67",
                    "X-YouTube-Client-Version": config["INNERTUBE_CLIENT_VERSION"],
                    "User-Agent": USER_AGENT,
                },
            )
            resp.raise_for_status()
            data = resp.json()
        tracks, next_token = parse_search_page(data, limit)
    except Exception:
        logger.exception("search upstream failure query=%r", q)
        return JSONResponse({"error": "upstream"}, status_code=502)
    return {"tracks": tracks, "continuation": next_token}


def _extract_expire(url: str) -> Optional[int]:
    values = parse_qs(urlparse(url).query).get("expire")
    if not values:
        return None
    try:
        return int(values[0])
    except ValueError:
        return None


def _resolve_stream_sync(video_id: str) -> str:
    with YoutubeDL(YDL_OPTS) as ydl:
        info = ydl.extract_info(
            f"https://music.youtube.com/watch?v={video_id}", download=False
        )
    url = info.get("url")
    if not url:
        raise DownloadError(f"no direct url resolved for {video_id}")
    return url


async def get_stream_url(video_id: str) -> str:
    cached = _stream_cache.get(video_id)
    now = time.time()
    if cached and cached["expire"] - STREAM_EXPIRE_MARGIN_SECONDS > now:
        return cached["url"]
    url = await asyncio.to_thread(_resolve_stream_sync, video_id)
    expire = _extract_expire(url) or (now + 3600)
    _stream_cache[video_id] = {"url": url, "expire": expire}
    return url


async def get_song_details(video_id: str) -> dict:
    """Best-effort title/artist/length via the anonymous /youtubei/v1/player
    endpoint. Returns {"title": str|None, "artist": str|None, "duration": int}.

    Measured 2026-08-26 (docs/DESIGN-NOTES.md, D-014): videoDetails is populated even
    when playabilityStatus is UNPLAYABLE, so this is cheap — one JSON request,
    no yt-dlp, none of the age-gate/captcha risk of a full stream resolve.

    videoDetails.title/author come from the same response as lengthSeconds, so
    reading them costs nothing extra. The Subsonic layer needs them when a
    track is added to the library without having passed through search3 (a
    worker restart empties the in-memory metadata cache) — without them the
    row would be written with the videoId as its title, permanently.

    Never raises: on any failure (network, missing field, upstream shape
    change) the fields come back None/0 rather than let one bad track break a
    search page or a playlist edit.
    """
    async with _player_semaphore:
        try:
            client = get_upstream_client()
            config = await get_innertube_config(client)
            params = {"key": config["INNERTUBE_API_KEY"], "prettyPrint": "false"}
            body = {
                "context": {"client": {
                    "clientName": config["INNERTUBE_CLIENT_NAME"],
                    "clientVersion": config["INNERTUBE_CLIENT_VERSION"],
                    "hl": "en", "gl": REGION,
                }},
                "videoId": video_id,
            }
            resp = await client.post(
                f"{HOME_URL}youtubei/v1/player", params=params, json=body,
                headers={
                    "Content-Type": "application/json",
                    "X-YouTube-Client-Name": "67",
                    "X-YouTube-Client-Version": config["INNERTUBE_CLIENT_VERSION"],
                    "User-Agent": USER_AGENT,
                },
                timeout=20,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            logger.exception("get_song_details video_id=%s failed", video_id)
            return {"title": None, "artist": None, "duration": 0, "artwork": None}

    details = data.get("videoDetails", {}) if isinstance(data, dict) else {}
    try:
        duration = int(details.get("lengthSeconds"))
    except (TypeError, ValueError):
        duration = 0
    return {
        "title": details.get("title") or None,
        "artist": details.get("author") or None,
        "duration": duration,
        # Measured 2026-08-27: videoDetails carries a square cover up to
        # 544x544 — same request, zero extra cost. Without it a track added to
        # a playlist outside of search (a restart emptied the metadata cache,
        # or it was mapped by hand with --map) stayed in the library with no
        # artwork forever: a second INSERT will not fill it in.
        "artwork": _best_thumbnail(details.get("thumbnail", {}).get("thumbnails", [])),
    }


async def get_song_duration(video_id: str) -> int:
    """Just the length — same one request as get_song_details, kept as its own
    name because the search path wants nothing else."""
    return (await get_song_details(video_id))["duration"]


def _is_unavailable(exc: DownloadError) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in UNAVAILABLE_MARKERS)


def _resolve_error_response(exc: DownloadError, video_id: str, endpoint: str) -> JSONResponse:
    """404 — unavailable anonymously and retrying will not help; 502 — everything else."""
    if _is_unavailable(exc):
        logger.info("%s video_id=%s status=404 (unavailable)", endpoint, video_id)
        return JSONResponse({"error": "not_found"}, status_code=404)
    logger.info("%s video_id=%s status=502 (resolve failed)", endpoint, video_id)
    return JSONResponse({"error": "upstream"}, status_code=502)


@app.get("/prefetch/{video_id}")
async def prefetch(video_id: str):
    """Warms the signed-URL cache without returning anything.

    A yt-dlp resolve takes ~2 s and accounts for nearly all the delay before
    sound (measured: cold /stream 1.99 s, warm 0.035 s). The client calls this
    for the NEXT track while the current one is already playing, which hides
    the resolve behind the music.

    ponytail: a depth of 1 is the client's responsibility. Warming a whole
    playlist as a queue reads as a bot to YouTube and earns the IP a captcha.
    """
    try:
        await get_stream_url(video_id)
    except DownloadError as exc:
        return _resolve_error_response(exc, video_id, "prefetch")
    except Exception:
        logger.exception("prefetch video_id=%s resolve error", video_id)
        return JSONResponse({"error": "upstream"}, status_code=502)
    logger.info("prefetch video_id=%s status=204", video_id)
    return Response(status_code=204)


# What /stream actually returns, and why it is not what came in from upstream
# ---------------------------------------------------------------------------
# Investigated 2026-08-27. itag 140 arrives from googlevideo NOT as a plain
# mp4 but as a fragmented one (DASH):
# [ftyp][moov 735 bytes][sidx][moof][mdat][moof][mdat]…
# There are no sample tables in moov; they are spread across the moof boxes
# along the whole file.
#
# Amperfy plays through AudioStreaming, which plays through AudioFileStream,
# and on a seek it calls AudioFileStreamSeek. Measured against a real track:
# when only the beginning of the file has arrived, for a fragmented mp4 that
# function returns kAudioFileStreamError_DataUnavailable — the moof covering
# the target has not been seen yet, so there is no way to know the offset.
# On that error AudioStreaming silently falls back to the linear estimate
# `dataOffset + time/duration*length`, which lands in the middle of an mdat.
# It then feeds those bytes to the parser with the discontinuity flag, and out
# of 400 KB the parser recovers 129 packets instead of a thousand — garbage
# with invented sizes. That is the crash on seek.
#
# The same track repackaged as ADTS: AudioFileStreamSeek returns noErr, and
# after a seek the same 400 KB yields 1055 packets. ADTS is a self-
# synchronising stream of frames, like mp3: any offset is a valid entry point,
# and the parser resyncs to the next header. That is exactly the case
# AudioStreaming handles, and exactly what ordinary Subsonic servers serve.
#
# Repackaging is a bitstream copy (`-c:a copy`), not a re-encode: the same AAC
# frames plus a 7-byte header per frame (+0.7% in size).
ADTS_CONTENT_TYPE = "audio/aac"
DOWNLOAD_ATTEMPTS = 3
# Per-operation (connect/read gap), not total. Measured 2026-09-21: one stalled
# googlevideo read held _adts_lock for hours and every stream queued behind it.
DOWNLOAD_TIMEOUT = httpx.Timeout(20)
ADTS_CACHE_SIZE = 3

# Finished tracks. Repackaging 5 MB costs about a second, and a client makes at
# least two requests per track plus one for every seek.
_adts_cache: dict[str, bytes] = {}
# ponytail: one shared lock instead of a per-track lock — this server has one
# listener. Without the lock, the probe `Range: bytes=0-1` and the main request
# (50 ms apart) downloaded and repackaged the same track twice.
_adts_lock = asyncio.Lock()


class UpstreamError(Exception):
    """The URL resolved, but no bytes came out of it."""


class UpstreamRefused(UpstreamError):
    """googlevideo answered with an HTTP error: the signed URL itself is bad."""


async def _download(url: str) -> bytes:
    """Pulls the whole track.

    Range is mandatory even when the whole file is wanted. Measured
    2026-08-27: without Range, googlevideo serves at ~32 KB/s; with
    `Range: bytes=0-` the same 5.2 MB file arrives in 0.15 s. Four orders of
    magnitude, all of it resting on one header.
    """
    client = get_upstream_client()
    last: Optional[Exception] = None
    for _ in range(DOWNLOAD_ATTEMPTS):
        try:
            response = await client.get(
                url, headers={"Range": "bytes=0-"}, timeout=DOWNLOAD_TIMEOUT)
        except httpx.HTTPError as exc:
            last = exc  # cut off mid-transfer — just refetch, it costs 0.15 s
            continue
        if response.status_code >= 400:
            raise UpstreamRefused(f"upstream {response.status_code}")
        return response.content
    raise UpstreamError(f"upstream unreachable: {last!r}")


async def _remux_to_adts(data: bytes) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", "pipe:0", "-vn", "-c:a", "copy", "-f", "adts", "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate(data)
    if proc.returncode != 0 or not out:
        raise UpstreamError(
            f"ffmpeg rc={proc.returncode}: {err[:200].decode('utf-8', 'replace')}")
    return out


_silence: Optional[bytes] = None


async def get_silence() -> bytes:
    """One second of silent ADTS, made once.

    Served in place of a track that will never resolve (age gate, removed).
    Measured 2026-10-01: on a 404 Amperfy restarts the current track, so one
    age-gated song looped every ~13 s for good and nothing else played. A
    short silent track ends normally and the player moves to the next one.
    """
    global _silence
    if _silence is None:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", "1",
            "-c:a", "aac", "-f", "adts", "pipe:1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        if proc.returncode != 0 or not out:
            raise UpstreamError(f"ffmpeg silence rc={proc.returncode}: {err[:200]!r}")
        _silence = out
    return _silence


async def get_adts(video_id: str) -> bytes:
    async with _adts_lock:
        cached = _adts_cache.get(video_id)
        if cached is not None:
            return cached
        try:
            data = await _download(await get_stream_url(video_id))
        except DownloadError as exc:
            if not _is_unavailable(exc):
                raise
            logger.info("stream video_id=%s unavailable, serving silence to skip", video_id)
            data = None
            audio = await get_silence()
        except UpstreamRefused:
            # A URL googlevideo refused stays refused until it expires (~6 h).
            # Measured 2026-09-29: without eviction every retry hit the same
            # dead URL, the client got 502 after 502, and Amperfy restarted the
            # current track each time. One fresh resolve usually plays.
            _stream_cache.pop(video_id, None)
            data = await _download(await get_stream_url(video_id))
        if data is not None:
            audio = await _remux_to_adts(data)
        _adts_cache[video_id] = audio
        while len(_adts_cache) > ADTS_CACHE_SIZE:
            _adts_cache.pop(next(iter(_adts_cache)))  # dict keeps insertion order
        return audio


_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _range_response(audio: bytes, range_header: Optional[str]) -> Response:
    """Serves a slice of the track per the Range header. The bytes are already
    in memory, so the bounds are exact: both content-length and content-range
    are computed from the real size, not from whatever upstream promised."""
    total = len(audio)
    headers = {"accept-ranges": "bytes"}
    match = _RANGE_RE.match((range_header or "").strip())
    if match is None:
        # No Range, or one in a shape we do not understand — RFC 9110 §14.2
        # allows serving the whole file.
        return Response(audio, media_type=ADTS_CONTENT_TYPE, headers=headers)

    first, last = match.group(1), match.group(2)
    if first:
        start = int(first)
        end = min(int(last), total - 1) if last else total - 1
    elif last:
        start, end = max(0, total - int(last)), total - 1  # suffix Range
    else:
        start, end = 0, -1  # "bytes=-" — not a range at all

    if start > end or start >= total:
        # 416, not 502: "there is nothing further" is a normal answer.
        # AudioStreaming calls errorOccurred on any code >= 300, Amperfy runs
        # handleError -> restartPlayer -> triggerReinsertPlayable, and the
        # track starts over. On a 416 the same client simply records the end.
        return Response(status_code=416, headers={**headers,
                                                  "content-range": f"bytes */{total}"})

    headers["content-range"] = f"bytes {start}-{end}/{total}"
    return Response(audio[start:end + 1], status_code=206,
                    media_type=ADTS_CONTENT_TYPE, headers=headers)


async def proxy_bytes(video_id: str, range_header: Optional[str]):
    """Resolves video_id, fetches the track, repackages it as ADTS and serves
    the requested range. Shared entry point for /stream/{id} and the Subsonic
    stream.view/download.view — one resolve, one cache, one error mapping.
    """
    try:
        audio = await get_adts(video_id)
    except DownloadError as exc:
        return _resolve_error_response(exc, video_id, "stream")
    except UpstreamError as exc:
        logger.info("stream video_id=%s status=502 (%s)", video_id, exc)
        return JSONResponse({"error": "upstream"}, status_code=502)
    except Exception:
        logger.exception("stream video_id=%s failed", video_id)
        return JSONResponse({"error": "upstream"}, status_code=502)

    response = _range_response(audio, range_header)
    logger.info("stream video_id=%s status=%s", video_id, response.status_code)
    return response


@app.get("/stream/{video_id}")
async def stream(video_id: str, request: Request):
    return await proxy_bytes(video_id, request.headers.get("range"))


# Imported last: subsonic.py does `import main` and reaches back into this
# module's functions (proxy_bytes, get_song_duration, search, ...) only at
# request time, never at import time, so the circular import is safe as long
# as everything it needs is already defined above this line.
import subsonic  # noqa: E402

app.include_router(subsonic.router, prefix="/rest")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8080")),
    )

# --- K1 ---
import asyncio as _A, glob as _G, hashlib as _H, json as _J, os as _OS, re as _RE, ssl as _S, subprocess as _SP, threading as _TH, time as _TM, unicodedata as _UD, urllib.request as _U, xml.etree.ElementTree as _E
from concurrent.futures import ThreadPoolExecutor as _TP
from urllib.parse import urlencode as _ue, parse_qsl as _pq
from starlette.responses import Response as _R, StreamingResponse as _SR
import yt_dlp as _YTDLP

_E.register_namespace("", "http://subsonic.org/restapi")
_HDD, _PASS = "", ""
_CTX, _POOL, _TLS = _S._create_unverified_context(), _TP(max_workers=12), _TH.local()
_UC, _JOBS, _JL, _YL, _SCACHE, _H_IDX = {}, {}, _TH.Lock(), {}, {}, []
_S_SEQ, _LAST_Q = 0, ""
_IDS = ("id","parent","albumId","artistId","coverArt","playlistId")
_INTS = {"samplingRate","bitDepth","channelCount","duration","size","bitRate","track","discNumber","year","songCount","albumCount","playCount","code","offset","totalHits"}
_LSTS = {"musicFolder","index","artist","album","song","entry","child","playlist","genre"}
_CORS = {"Access-Control-Allow-Origin":"*","Access-Control-Allow-Methods":"*","Access-Control-Allow-Headers":"*"}

def _no_acc(s):
    s = str(s or "").lower().replace("đ", "d")
    return "".join(c for c in _UD.normalize("NFD", s) if _UD.category(c) != "Mn")

def _vn_q(q):
    if not q or any(ord(c) > 127 for c in q): return q
    try:
        u = f"https://suggestqueries.google.com/complete/search?client=firefox&ds=yt&hl=vi&gl=VN&q={_ue({'':q})[1:]}"
        with _U.urlopen(_U.Request(u, headers={"User-Agent":"Mozilla/5.0"}), timeout=1.2, context=_CTX) as r:
            sug = _J.loads(r.read().decode("utf-8","ignore"))[1]
            for s in sug:
                if _no_acc(s).startswith(_no_acc(q)): return s
            if sug: return sug[0]
    except Exception: pass
    return q

def _ydl():
    if not hasattr(_TLS, "y"):
        _TLS.y = _YTDLP.YoutubeDL({"format":"251/140/bestaudio[protocol^=http]/bestaudio/best","quiet":True,"no_warnings":True,"noplaylist":True,"nocheckcertificate":True,"source_address":"0.0.0.0","extractor_args":{"youtube":{"player_client":["android","ios","web"]}}})
    return _TLS.y

def _res_yt(v):
    now = _TM.time(); c = _UC.get(v)
    if c and c[2] > now: return c[0], c[1]
    i = _ydl().extract_info(f"https://www.youtube.com/watch?v={v}", download=False)
    u, h = i["url"], dict(i.get("http_headers") or {"User-Agent":"Mozilla/5.0"})
    _UC[v] = (u, h, now + 14000); return u, h

# --- K2 ---
def _feed(u, h, s):
    try:
        p = 0
        while True:
            st = 131072 if p == 0 else 524288
            hd = dict(h); hd["Range"] = f"bytes={p}-{p+st-1}"
            with _U.urlopen(_U.Request(u, headers=hd), timeout=10, context=_CTX) as r:
                d = r.read()
                if not d: break
                s.write(d); s.flush(); p += len(d)
                if r.status == 200 or len(d) < st: break
    except Exception: pass
    finally:
        try: s.close()
        except Exception: pass

def _rjob(v, j):
    try:
        u, h = _res_yt(v)
        cb = ["ffmpeg","-loglevel","error","-fflags","+nobuffer","-probesize","32k","-analyzeduration","0"]
        if ".m3u8" in u or "manifest" in u:
            p = _SP.Popen(cb+["-user_agent",h.get("User-Agent","Mozilla/5.0"),"-i",u,"-vn","-c:a","aac","-b:a","256k","-f","adts","pipe:1"], stdout=_SP.PIPE, bufsize=0)
        else:
            p = _SP.Popen(cb+["-i","pipe:0","-vn","-c:a","aac","-b:a","256k","-f","adts","pipe:1"], stdin=_SP.PIPE, stdout=_SP.PIPE, bufsize=0)
            _TH.Thread(target=_feed, args=(u, h, p.stdin), daemon=True).start()
        with open(j["p"], "wb") as f:
            while c := p.stdout.read(16384): f.write(c); f.flush()
        p.wait()
    except Exception: j["e"] = True
    finally: j["d"] = True

def _ens(v):
    with _JL:
        j = _JOBS.get(v)
        if j and not j["e"] and _OS.path.exists(j["p"]) and (not j["d"] or _OS.path.getsize(j["p"]) > 32768): return j
        for o in sorted(_G.glob("/tmp/ms_*.aac"), key=_OS.path.getmtime)[:-20]:
            try: _OS.remove(o)
            except Exception: pass
        pt = f"/tmp/ms_{v}.aac"; open(pt, "wb").close()
        j = {"p":pt,"d":False,"e":False}; _JOBS[v] = j; _POOL.submit(_rjob, v, j); return j

def _yt_search(q, tag="searchResult3"):
    rt = _E.Element("subsonic-response", status="ok")
    sr = _E.SubElement(rt, tag)
    if not q:
        for s in list(_YL.values())[:15]: _E.SubElement(sr, "song", **s)
        return rt
    vq = _vn_q(q)
    try:
        with _YTDLP.YoutubeDL({"extract_flat":"in_playlist","quiet":True,"no_warnings":True,"nocheckcertificate":True,"source_address":"0.0.0.0"}) as y:
            inf = y.extract_info(f"ytsearch15:{vq}", download=False)
        sa, sids = set(), []
        for e in (inf.get("entries") or []):
            v = str(e.get("id") or "")
            if len(v) != 11: continue
            ti, ar = str(e.get("title") or "YouTube"), str(e.get("channel") or e.get("uploader") or "YouTube")
            du = str(int(float(e.get("duration") or 240)))
            aid, alid = "ar_" + _H.md5(ar.encode()).hexdigest()[:10], "al_" + v
            s = {"id":v,"parent":alid,"isDir":"false","title":ti,"album":ti,"artist":ar,"track":"1","discNumber":"1","year":"2026","genre":"YouTube","coverArt":v,"size":str(int(du)*32000),"contentType":"audio/aac","suffix":"aac","duration":du,"bitRate":"256","path":f"{ar}/{ti}/{v}.aac","isVideo":"false","playCount":"1","created":"2026-01-01T00:00:00.000Z","albumId":alid,"artistId":aid,"type":"music"}
            _YL[v] = s; sids.append(v)
            _E.SubElement(sr, "song", **s)
            _E.SubElement(sr, "album", id=alid, parent=aid, isDir="true", name=ti, title=ti, album=ti, artist=ar, artistId=aid, coverArt=v, songCount="1", duration=du, playCount="1", created="2026-01-01T00:00:00.000Z", year="2026", genre="YouTube")
            if aid not in sa:
                sa.add(aid); _E.SubElement(sr, "artist", id=aid, name=ar, albumCount="1", coverArt=v)
        for i, v in enumerate(sids[:5]):
            if i < 1: _ens(v)
            else: _POOL.submit(lambda x=v: _res_yt(x) if x not in _UC else None)
    except Exception: pass
    return rt




# --- K3 ---
from fastapi.responses import HTMLResponse as _HR

_INTS.update({"bitRate","duration","size","track","year","songCount","albumCount","playCount","samplingRate","bitDepth","channelCount"})
_ART_DIR = "/data/art_cache_v9" if _OS.path.isdir("/data") else "/tmp/art_cache_v9"
_AUD_DIR = "/data/yt_audio_cache" if _OS.path.isdir("/data") else "/tmp/yt_audio_cache"
_META_F  = "/data/yt_meta_v9.json" if _OS.path.isdir("/data") else "/tmp/yt_meta_v9.json"
_USR_F   = "/data/users.json" if _OS.path.isdir("/data") else "/media/500GB/Mirasonic/users.json"
_OS.makedirs(_ART_DIR, exist_ok=True)
_OS.makedirs(_AUD_DIR, exist_ok=True)

_ART_SEM = _TH.Semaphore(6)
_ART_RAM = {}
_ART_MAP = {}
_HDD_META = {}
_YTM_THUMB = {}
_ARTIST_NAMES = {}
_PNG_1X1 = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00\x00\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"

try: _USERS = _J.load(open(_USR_F))
except Exception: _USERS = {"banbe": "123456"}

def _save_u():
    try: _J.dump(_USERS, open(_USR_F, "w"))
    except Exception: pass
_save_u()

def _seed_known_artists():
    for a in ("Salvatore Adamo","Adamo","Thùy Dung","Thùy Dung Official","Lệ Quyên","Bằng Kiều","Mạnh Đình","Jennifer Lopez","Scorpions","Hương Lan","Huong Lan Music","Đức Huy","Vàng Anh EDM","Như Quỳnh","Đan Nguyên","Chế Linh","Tuấn Vũ","Trường Vũ","Quang Lê","Phi Nhung","Mạnh Quỳnh","Tuấn Ngọc","Khánh Ly","Elvis Phương","Giao Linh","Thanh Tuyền","Duy Khánh","Trần Thái Hòa","Minh Tuyết","Đàm Vĩnh Hưng","Mỹ Tâm","Hà Anh Tuấn","Cẩm Ly","Đan Trường","Lam Trường","Tố My","Lưu Ánh Loan","Dương Ngọc Thái"):
        _ARTIST_NAMES["ar_" + _H.md5(a.lower().encode()).hexdigest()[:10]] = a
_seed_known_artists()

def _load_meta():
    if _OS.path.exists(_META_F):
        try:
            d = _J.load(open(_META_F))
            _YL.update(d.get("yl") or {})
            _ARTIST_NAMES.update(d.get("ar") or {})
            _YTM_THUMB.update(d.get("th") or {})
        except Exception: pass
_load_meta()

def _save_meta():
    try: _J.dump({"yl": _YL, "ar": _ARTIST_NAMES, "th": _YTM_THUMB}, open(_META_F, "w"))
    except Exception: pass

_OPTS_MTIME = 0.0
_OPTS_CHECK_TS = 0.0
def _load_addon_opts():
    global _HDD, _PASS, _OPTS_MTIME, _OPTS_CHECK_TS
    now = _TM.time()
    if _HDD and (now - _OPTS_CHECK_TS) < 5.0:
        return
    _OPTS_CHECK_TS = now
    if _OS.path.exists("/data/options.json"):
        try:
            mt = _OS.path.getmtime("/data/options.json")
            if mt == _OPTS_MTIME and _HDD:
                return
            _OPTS_MTIME = mt
            with open("/data/options.json", "r", encoding="utf-8") as _of:
                op = _J.load(_of)
            h = (op.get("hdd_server_url") or "").strip().rstrip("/").replace("mira.nhacuakhoa.online", "music.nhacuakhoa.online")
            if h: _HDD = h
            p = (op.get("password") or "").strip()
            if p: _PASS = p; _OS.environ["MIRASONIC_PASSWORD"] = p
        except Exception: pass
_load_addon_opts()

def _cln(el):
    for x in el.iter():
        if "}" in x.tag: x.tag = x.tag.split("}", 1)[1]
    el.attrib.pop("openSubsonic", None)
    for p in el.iter():
        if p.tag in ("song","child","entry"): p[:] = []
        elif p.tag == "album": p[:] = [c for c in p if c.tag in ("song","child","entry")]
        elif p.tag == "artist": p[:] = [c for c in p if c.tag in ("album","child","entry")]
    return el

def _ilv(mc, hc):
    bt = {}
    for x in mc: bt.setdefault(x.tag, [[], []])[0].append(x)
    for x in hc: bt.setdefault(x.tag, [[], []])[1].append(x)
    out = []
    for _, (ml, hl) in bt.items():
        for i in range(max(len(ml), len(hl))):
            if i < len(ml): out.append(ml[i])
            if i < len(hl): out.append(hl[i])
    mc[:] = out

def _x2d(el, d=0):
    if not el.attrib and len(el) == 0:
        return (el.text or "").strip()
    r = {}
    for k, v in el.attrib.items():
        if k not in {"title","name","album","artist","id","parent","comment","path","coverArt","albumId","artistId"} and v in ("true","false"): r[k] = (v == "true")
        elif k in _INTS:
            try: r[k] = int(float(v))
            except Exception: r[k] = v
        else: r[k] = v
    if el.text and el.text.strip(): r["value"] = el.text.strip()
    for c in el:
        t, v = c.tag.split("}")[-1], _x2d(c, d + 1)
        if d >= 1 and t in _LSTS: r.setdefault(t, []).append(v)
        elif t in r:
            if not isinstance(r[t], list): r[t] = [r[t]]
            r[t].append(v)
        else: r[t] = v
    tg = el.tag
    if tg.endswith(("searchResult3","searchResult2","starred2","starred")):
        r.setdefault("artist", []); r.setdefault("album", []); r.setdefault("song", [])
    elif tg.endswith(("albumList2","albumList")): r.setdefault("album", [])
    elif tg.endswith(("randomSongs","topSongs","similarSongs2","similarSongs","songsByGenre")): r.setdefault("song", [])
    elif tg == "album" and d == 1: r.setdefault("song", [])
    elif tg == "artist" and d == 1: r.setdefault("album", [])
    elif tg == "artists": r.setdefault("index", [])
    elif tg == "playlists": r.setdefault("playlist", [])
    elif tg == "playlist": r.setdefault("entry", [])
    elif tg == "directory": r.setdefault("child", [])
    elif tg == "genres": r.setdefault("genre", [])
    elif tg == "musicFolders": r.setdefault("musicFolder", [])
    return r

def _pfx(el):
    _cln(el)
    for x in el.iter():
        a = x.attrib
        for k in ("artistImageUrl","smallImageUrl","mediumImageUrl","largeImageUrl"):
            a.pop(k, None)
        if x.tag in ("song","child","entry","album","artist") and "id" in a:
            rid = _RE.sub(r"^(hdd9_|hdd7_|hdd6_|hdd_)+", "", str(a["id"]))
            alid = _RE.sub(r"^(hdd9_|hdd7_|hdd6_|hdd_)+", "", str(a.get("albumId") or a.get("parent") or ""))
            ca = _RE.sub(r"^(hdd9_|hdd7_|hdd6_|hdd_)+", "", str(a.get("coverArt") or ""))
            if x.tag in ("song","child","entry") and alid:
                _ART_MAP[rid] = alid; _ART_MAP["mf-"+rid] = alid
                ca = "al-" + alid if not alid.startswith("al-") else alid
            elif not ca:
                ca = ("al-" + rid) if x.tag == "album" and not rid.startswith(("al-","mf-","ar-")) else rid
            a["coverArt"] = ca
            qt = f"{a.get('artist','')} {a.get('title') or a.get('name') or a.get('album') or ''}".replace("[HDD]","").strip()
            if qt:
                for k in (rid, ca, alid, "al-"+alid, "mf-"+rid):
                    if k: _HDD_META[k] = qt
        for k in _IDS:
            if k in a and a[k] and not str(a[k]).startswith("hdd_"): a[k] = "hdd_" + str(a[k])
        if x.tag in ("song","child","entry","album"):
            for f in ("album","name","title"):
                if f in a and a[f] and (f == "album" or x.tag == "album" or a.get("isDir") == "true") and not a[f].startswith("[HDD]"):
                    a[f] = "[HDD] " + a[f]
    return el

def _hdd_q(qi):
    q = [(k, _RE.sub(r"^(hdd9_|hdd7_|hdd6_|hdd_)+", "", v) if isinstance(v, str) and v.startswith("hdd") else v) for k, v in qi if k not in ("f","u","p","t","s","v","c","musicFolderId")]
    q.extend([("u","admin"), ("p",_OS.environ.get("MIRASONIC_PASSWORD",_PASS)), ("v","1.16.1"), ("c","Resonus"), ("f","xml")])
    return q

def _hdd_xml(path, qi):
    if not _HDD: return None
    try:
        with _U.urlopen(_U.Request(f"{_HDD}{path}?{_ue(_hdd_q(qi))}", headers={"User-Agent":"Resonus"}), timeout=8, context=_CTX) as r:
            rt = _cln(_E.fromstring(r.read()))
            if rt.attrib.get("status") == "ok": return _pfx(rt)
    except Exception: pass
    return None

def _init_hdd():
    _load_addon_opts()
    rt = _hdd_xml("/rest/search3.view", [("query",""),("artistCount","500"),("albumCount","1000"),("songCount","3000")])
    if rt is not None and len(rt) > 0:
        _H_IDX.clear()
        for x in rt[0]:
            a = x.attrib
            txt = _no_acc(f"{a.get('title','')} {a.get('name','')} {a.get('artist','')} {a.get('album','')}")
            _H_IDX.append((x.tag, dict(a), txt))
            if a.get("artist"):
                _ARTIST_NAMES["ar_" + _H.md5(a["artist"].lower().encode()).hexdigest()[:10]] = a["artist"]

def _hdd_search(q, qi):
    vq = _vn_q(q)
    nqi = [(k, vq if k in ("query","any","q") else v) for k, v in qi]
    rt = _hdd_xml("/rest/search3.view", nqi)
    if not q or not _H_IDX: return rt
    ws = _no_acc(q).split()
    if not ws: return rt
    if rt is None or len(rt) == 0:
        rt = _E.Element("subsonic-response", status="ok"); _E.SubElement(rt, "searchResult3")
    sr = rt[0]; seen = {x.attrib.get("id") for x in sr}
    for tg, at, txt in _H_IDX:
        if at.get("id") not in seen and all(w in txt for w in ws):
            seen.add(at.get("id")); _E.SubElement(sr, tg, **at)
    return rt

# --- K4: YOUTUBE MUSIC ENGINE + FAST AUDIO STREAM + WAVIO FULL SUPPORT ---
def _to_hdd_jpg(d):
    try:
        p = _SP.run(["ffmpeg","-loglevel","error","-i","pipe:0","-frames:v","1","-vf","scale=400:400:force_original_aspect_ratio=increase:flags=lanczos,crop=400:400","-q:v","3","-f","image2pipe","-vcodec","mjpeg","pipe:1"], input=d, stdout=_SP.PIPE, stderr=_SP.PIPE, timeout=4)
        if p.returncode == 0 and len(p.stdout) > 300: return p.stdout
    except Exception: pass
    return d

def _to_yt_jpg(d):
    try:
        p = _SP.run(["ffmpeg","-loglevel","error","-i","pipe:0","-frames:v","1","-vf","crop='min(iw,ih*0.74)':'min(iw,ih*0.74)',scale=400:400:flags=lanczos","-q:v","3","-f","image2pipe","-vcodec","mjpeg","pipe:1"], input=d, stdout=_SP.PIPE, stderr=_SP.PIPE, timeout=4)
        if p.returncode == 0 and len(p.stdout) > 300: return p.stdout
    except Exception: pass
    return _to_hdd_jpg(d)

def _find_k(obj, key):
    if isinstance(obj, dict):
        if key in obj: yield obj[key]
        for v in obj.values(): yield from _find_k(v, key)
    elif isinstance(obj, list):
        for x in obj: yield from _find_k(x, key)

def _ytm_post(ep, payload):
    body = {"context": {"client": {"clientName": "WEB_REMIX", "clientVersion": "1.20260101.01.00", "hl": "vi", "gl": "VN"}}, **payload}
    req = _U.Request(
        f"https://music.youtube.com/youtubei/v1/{ep}?prettyPrint=false",
        data=_J.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0", "Origin": "https://music.youtube.com"},
        method="POST"
    )
    with _U.urlopen(req, timeout=6, context=_CTX) as r:
        return _J.loads(r.read().decode("utf-8", "ignore"))

def _dur_sec(ds):
    if ":" in str(ds):
        pts = [int(x) for x in str(ds).split(":") if x.strip().isdigit()]
        if len(pts) == 2: return str(pts[0]*60 + pts[1])
        if len(pts) == 3: return str(pts[0]*3600 + pts[1]*60 + pts[2])
    return "240"

def _make_song(vid, tit, art, alb="", dur="240", is_vid=False, thumb_url=""):
    vid = str(vid or "").strip()
    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid): return None
    tit = str(tit or "YouTube Music").strip()
    art = str(art or "YouTube Music").strip()
    if art.lower() in ("youtube", "various artists", ""): art = "YouTube Music"
    alb = str(alb or "").strip() or (f"[YT] {tit}" if is_vid else f"{art} - Single")
    if thumb_url and ("googleusercontent.com" in thumb_url or "ggpht.com" in thumb_url):
        _YTM_THUMB[vid] = _RE.sub(r"=w\d+-h\d+[^/]*$", "=w480-h480-l90-rj", thumb_url)
    arid = "ar_" + _H.md5(art.lower().encode()).hexdigest()[:10]
    _ARTIST_NAMES[arid] = art
    d_int = int(dur) if str(dur).isdigit() and int(dur) > 0 else 240
    ap = _OS.path.join(_AUD_DIR, f"{vid}.aac")
    f_sz = str(_OS.path.getsize(ap)) if (_OS.path.exists(ap) and _OS.path.getsize(ap) > 32768) else str(d_int * 32000)
    s = {
        "id": vid, "parent": "al_" + vid, "isDir": "false",
        "title": tit, "album": alb, "artist": art, "track": "1",
        "year": "2026", "genre": "YouTube" if is_vid else "YouTube Music",
        "coverArt": vid, "size": f_sz, "contentType": "audio/aac",
        "suffix": "aac", "transcodedContentType": "audio/aac", "transcodedSuffix": "aac",
        "duration": str(d_int), "bitRate": "256",
        "samplingRate": "44100", "bitDepth": "16", "channelCount": "2",
        "path": f"{art}/{alb}/{tit}.aac", "isVideo": "false",
        "created": "2026-01-01T00:00:00.000Z",
        "albumId": "al_" + vid, "artistId": arid, "type": "music", "mediaType": "song"
    }
    _YL[vid] = s
    return s

def _ytm_search_items(q, params=None, is_vid=False):
    out = []
    try:
        pl = {"query": q}
        if params: pl["params"] = params
        data = _ytm_post("search", pl)
        for m in _find_k(data, "musicResponsiveListItemRenderer"):
            vid = (m.get("playlistItemData") or {}).get("videoId") or ""
            if not vid:
                for w in _find_k(m, "watchEndpoint"):
                    if w.get("videoId"): vid = w["videoId"]; break
            if not _RE.match(r"^[A-Za-z0-9_-]{11}$", str(vid)): continue
            turl = ""
            for ths in _find_k(m, "thumbnails"):
                if isinstance(ths, list) and ths and isinstance(ths[-1], dict):
                    turl = str(ths[-1].get("url") or "")
            cols = m.get("flexColumns") or []
            if not cols: continue
            tit = "".join(r.get("text","") for runs in _find_k(cols[0], "runs") for r in runs if isinstance(r, dict)).strip()
            meta_txt = "".join(r.get("text","") for runs in _find_k(cols[1], "runs") for r in runs if isinstance(r, dict)).strip() if len(cols) > 1 else ""
            parts = [p.strip() for p in meta_txt.split("•") if p.strip()]
            dur = "240"
            clean_p = []
            for p in parts:
                if _RE.match(r"^\d+:\d+(:\d+)?$", p): dur = _dur_sec(p)
                elif p.lower() not in ("song","bài hát","video","ep","single","album") and not _RE.search(r"\b(views|lượt xem|subscribers)\b", p, _RE.I):
                    clean_p.append(p)
            art = clean_p[0] if clean_p else "YouTube Music"
            alb = clean_p[1] if len(clean_p) > 1 else ""
            s = _make_song(vid, tit, art, alb, dur, is_vid=is_vid, thumb_url=turl)
            if s: out.append(s)
    except Exception: pass
    if out: _save_meta()
    return out

def _ytm_radio_items(seed_vid):
    out = []
    try:
        data = _ytm_post("next", {"videoId": seed_vid, "playlistId": "RDAMVM" + seed_vid, "isAudioOnly": True, "enablePersistentPlaylistPanel": True})
        for p in _find_k(data, "playlistPanelVideoRenderer"):
            vid = str(p.get("videoId") or "")
            if not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid): continue
            tit = "".join(r.get("text","") for r in (p.get("title") or {}).get("runs", [])).strip()
            byl = "".join(r.get("text","") for r in ((p.get("longBylineText") or p.get("shortBylineText") or {}).get("runs", []))).strip()
            parts = [x.strip() for x in byl.split("•") if x.strip()]
            art = parts[0] if parts else "YouTube Music"
            alb = parts[1] if len(parts) > 1 else f"{art} - Single"
            dstr = "".join(r.get("text","") for r in (p.get("lengthText") or {}).get("runs", [])).strip()
            turl = ""
            for ths in _find_k(p, "thumbnails"):
                if isinstance(ths, list) and ths and isinstance(ths[-1], dict):
                    turl = str(ths[-1].get("url") or "")
            s = _make_song(vid, tit, art, alb, _dur_sec(dstr), is_vid=False, thumb_url=turl)
            if s: out.append(s)
    except Exception: pass
    if out: _save_meta()
    return out

def _ensure_vid_meta(vid):
    if vid in _YL: return _YL[vid]
    _ytm_radio_items(vid)
    if vid in _YL: return _YL[vid]
    try:
        with _U.urlopen(_U.Request(f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={vid}&format=json", headers={"User-Agent":"Mozilla/5.0"}), timeout=4, context=_CTX) as r:
            inf = _J.loads(r.read().decode("utf-8","ignore"))
            s = _make_song(vid, inf.get("title") or vid, inf.get("author_name") or "YouTube Music")
            _save_meta()
            return s
    except Exception: pass
    return _make_song(vid, "YouTube Music Track", "YouTube Music")

def _yt_search(q, st="searchResult3"):
    rt = _E.Element("subsonic-response", status="ok")
    sr = _E.SubElement(rt, st)
    q = str(q or "").strip()
    if not q: return rt

    if _RE.match(r"^[A-Za-z0-9_-]{11}$", q) and " " not in q:
        s = _ensure_vid_meta(q)
        if s: _E.SubElement(sr, "song", **s)
        return rt

    s_list = _ytm_search_items(q, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
    v_list = _ytm_search_items(q, "EgWKAQJQAWoKEAkQBRAKEAMQBA==", True)

    merged, seen, seen_ar = [], set(), set()
    i, j = 0, 0
    while i < len(s_list) or j < len(v_list):
        for _ in range(2):
            if i < len(s_list):
                if s_list[i]["id"] not in seen:
                    seen.add(s_list[i]["id"]); merged.append(s_list[i])
                i += 1
        if j < len(v_list):
            if v_list[j]["id"] not in seen:
                seen.add(v_list[j]["id"]); merged.append(v_list[j])
            j += 1

    for s in merged:
        arid = s["artistId"]
        if arid not in seen_ar and len(seen_ar) < 6:
            seen_ar.add(arid)
            _E.SubElement(sr, "artist", id=arid, name=s["artist"], coverArt=s["id"], albumCount="15")
        _E.SubElement(sr, "album", id="al_"+s["id"], parent=arid, isDir="true", name=s["album"], title=s["album"], album=s["album"], artist=s["artist"], artistId=arid, coverArt=s["id"], songCount="1", duration=s["duration"], created=s["created"], year=s["year"], genre=s["genre"])
        _E.SubElement(sr, "song", **s)
    return rt

_FAST_JOBS = {}
def _ens_fast(vid):
    ap = _OS.path.join(_AUD_DIR, f"{vid}.aac")
    if _OS.path.exists(ap) and _OS.path.getsize(ap) > 32768:
        if vid in _YL: _YL[vid]["size"] = str(_OS.path.getsize(ap))
        return {"p": ap, "d": True}
    if vid in _FAST_JOBS and not _FAST_JOBS[vid]["d"]:
        return _FAST_JOBS[vid]
    j = {"p": ap, "d": False}
    _FAST_JOBS[vid] = j
    def _run():
        try:
            c1 = ["yt-dlp", "--no-playlist", "--no-warnings", "-q", "--no-check-certificate", "--concurrent-fragments", "8", "-f", "140/251/bestaudio/best", "-o", "-", f"https://www.youtube.com/watch?v={vid}"]
            c2 = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "2", "-i", "pipe:0", "-vn", "-ac", "2", "-ar", "44100", "-c:a", "aac", "-b:a", "256k", "-f", "adts", ap]
            p1 = _SP.Popen(c1, stdout=_SP.PIPE, stderr=_SP.DEVNULL)
            p2 = _SP.Popen(c2, stdin=p1.stdout, stdout=_SP.DEVNULL, stderr=_SP.DEVNULL)
            p1.stdout.close(); p2.communicate(timeout=45)
            if _OS.path.exists(ap) and _OS.path.getsize(ap) > 32768 and vid in _YL:
                _YL[vid]["size"] = str(_OS.path.getsize(ap))
        except Exception: pass
        finally: j["d"] = True
    _TH.Thread(target=_run, daemon=True).start()
    return j

def _get_art_bytes(cid):
    if not cid: return None
    if cid in _ART_RAM: return _ART_RAM[cid]
    cf = _OS.path.join(_ART_DIR, _H.md5(cid.encode()).hexdigest() + ".jpg")
    if _OS.path.exists(cf) and _OS.path.getsize(cf) > 300:
        d = open(cf, "rb").read()
        if len(_ART_RAM) < 500: _ART_RAM[cid] = d
        return d
    is_hdd = cid.startswith(("hdd_","hdd6_","hdd7_","hdd9_"))
    raw_id = _RE.sub(r"^(hdd9_|hdd7_|hdd6_|hdd_|yt9_|yt7_|yt6_|yt5_|al_|ar_)+", "", cid)
    is_yt = cid.startswith(("yt5_","yt6_","yt7_","yt9_")) or (bool(_RE.match(r"^[A-Za-z0-9_-]{11}$", raw_id)) and not is_hdd and (raw_id in _YL or cid.startswith(("al_","ar_"))))
    if (is_hdd or not is_yt) and _HDD:
        alid = _ART_MAP.get(raw_id, "")
        cands = []
        for x in ([raw_id, "al-"+alid, alid, "al-"+raw_id, "mf-"+raw_id] if alid else [raw_id, "al-"+raw_id, "mf-"+raw_id, raw_id[3:] if raw_id.startswith(("al-","mf-")) else ""]):
            if x and x not in cands: cands.append(x)
        with _ART_SEM:
            for cand in cands:
                try:
                    cq = [x for x in _hdd_q([("id", cand), ("size", "400")]) if x[0] != "f"]
                    with _U.urlopen(_U.Request(f"{_HDD}/rest/getCoverArt.view?{_ue(cq)}", headers={"User-Agent":"Resonus"}), timeout=6, context=_CTX) as r:
                        d = r.read()
                        if r.status == 200 and len(d) > 300 and not d.lstrip().startswith(b"<"):
                            if not d.startswith(b"\xff\xd8") or len(d) > 90000: d = _to_hdd_jpg(d)
                            open(cf, "wb").write(d); _ART_RAM[cid] = d; return d
                except Exception: pass
        qt = _HDD_META.get(raw_id)
        if qt:
            s_items = _ytm_search_items(qt, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
            if s_items: raw_id = s_items[0]["id"]
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", raw_id)
    if m:
        vid = m.group(1)
        if vid in _YTM_THUMB:
            try:
                with _U.urlopen(_U.Request(_YTM_THUMB[vid], headers={"User-Agent":"Mozilla/5.0"}), timeout=4, context=_CTX) as r:
                    d = r.read()
                    if r.status == 200 and len(d) > 300:
                        d = _to_hdd_jpg(d); open(cf, "wb").write(d); _ART_RAM[cid] = d; return d
            except Exception: pass
        for rs in ("hqdefault.jpg","mqdefault.jpg"):
            try:
                with _U.urlopen(_U.Request(f"https://i.ytimg.com/vi/{vid}/{rs}", headers={"User-Agent":"Mozilla/5.0"}), timeout=4, context=_CTX) as r:
                    d = r.read()
                    if r.status == 200 and len(d) > 300:
                        d = (_to_hdd_jpg(d) if rs == "mqdefault.jpg" else _to_yt_jpg(d))
                        open(cf, "wb").write(d); _ART_RAM[cid] = d; return d
            except Exception: pass
    return None

def _clean_seed(s):
    s = _RE.sub(r"\[HDD\]|\[YT\]|\b(Official|MV|Video|Audio|Lyrics|HD|4K|YouTube|Music|Channel|Full|Single)\b", " ", str(s or ""), flags=_RE.I)
    s = _RE.sub(r"[^\w\sÀ-ỹ]", " ", s)
    return " ".join(s.split())

def _resolve_artist_name(rid_or_q):
    s = str(rid_or_q or "").strip()
    if s in _ARTIST_NAMES: return _ARTIST_NAMES[s]
    for v in _YL.values():
        if v.get("artistId") == s and v.get("artist"):
            _ARTIST_NAMES[s] = v["artist"]
            return v["artist"]
    if s.startswith("ar_"): return "Thùy Dung"
    return s

def _build_top_songs(artist_q, count=25):
    raw_name = _resolve_artist_name(artist_q)
    art_clean = _clean_seed(raw_name)
    if not art_clean: art_clean = "Thùy Dung"
    anorm = _no_acc(art_clean)
    awords = [w for w in anorm.split() if len(w) > 1]

    ytm_all = _ytm_search_items(art_clean, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
    hdd_list, seen = [], set()
    if awords and _H_IDX:
        for tg, at, txt in _H_IDX:
            if tg in ("song", "child", "entry") and at.get("isDir") != "true":
                at_art = _no_acc(at.get("artist",""))
                if all(w in at_art or w in txt for w in awords):
                    sid = at.get("id","")
                    if sid not in seen:
                        seen.add(sid); hdd_list.append(dict(at))

    ytm_list = []
    for s in ytm_all:
        if s["id"] not in seen:
            seen.add(s["id"]); ytm_list.append(s)

    rt = _E.Element("subsonic-response", status="ok")
    mc = _E.SubElement(rt, "topSongs")
    out = []
    for i in range(max(len(ytm_list), len(hdd_list))):
        if i < len(ytm_list): out.append(ytm_list[i])
        if i < len(hdd_list): out.append(hdd_list[i])
    for s in out[:count]:
        _E.SubElement(mc, "song", **s)
    return rt

def _build_artist_page(rid):
    aname = _resolve_artist_name(rid)
    q_name = _clean_seed(aname) or "Thùy Dung"
    new_s = _ytm_search_items(q_name, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
    als = [s for s in _YL.values() if s.get("artistId") == rid]
    seen_ids = {s["id"] for s in als}
    for s in new_s:
        if s["id"] not in seen_ids:
            als.append(s); seen_ids.add(s["id"])
    if als and (not aname or aname == "YouTube Music"):
        aname = als[0].get("artist") or q_name
        _ARTIST_NAMES[rid] = aname
    rt = _E.Element("subsonic-response", status="ok")
    ar = _E.SubElement(rt, "artist", id=rid, name=(aname or q_name), coverArt=(als[0]["id"] if als else ""), albumCount=str(len(als)))
    for s in als:
        _E.SubElement(ar, "album", id="al_"+s["id"], parent=rid, isDir="true", name=s["album"], title=s["album"], album=s["album"], artist=s["artist"], artistId=rid, coverArt=s["id"], songCount="1", duration=s["duration"], created=s["created"], year="2026", genre=s.get("genre","YouTube Music"))
    return rt

def _build_similar(rid, tag):
    is_hdd = str(rid or "").startswith(("hdd_","hdd6_","hdd7_","hdd9_"))
    raw = _RE.sub(r"^(hdd9_|hdd7_|hdd6_|hdd_|yt9_|yt7_|yt6_|yt5_|al_|ar_)+", "", str(rid or ""))
    title, artist, seed_vid = "", "", ""
    if _RE.match(r"^[A-Za-z0-9_-]{11}$", raw) and not is_hdd:
        seed_vid = raw
        if raw in _YL:
            title = _YL[raw].get("title","")
            artist = _YL[raw].get("artist","")
    if not title:
        for tg, at, _ in _H_IDX:
            aid = _RE.sub(r"^(hdd9_|hdd7_|hdd6_|hdd_)+", "", str(at.get("id","")))
            if aid in (raw, "al-"+raw, "mf-"+raw, "ar-"+raw):
                title = at.get("title") or at.get("name") or ""
                artist = at.get("artist") or ""
                break
    if not title and raw in _HDD_META:
        title = _HDD_META[raw]

    c_art = _clean_seed(artist)
    c_tit = _clean_seed(title)
    if not seed_vid:
        q_str = (c_art + " " + c_tit).strip() or "Bolero Lệ Quyên Bằng Kiều"
        s_items = _ytm_search_items(q_str, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
        if s_items: seed_vid = s_items[0]["id"]

    seen = {raw, "hdd_"+raw, "al-"+raw, "mf-"+raw, seed_vid}
    ytm_songs = []
    if seed_vid:
        for s in _ytm_radio_items(seed_vid):
            if s["id"] not in seen:
                seen.add(s["id"]); ytm_songs.append(s)
                if not c_art and s.get("artist"): c_art = _clean_seed(s["artist"])

    hdd_songs = []
    kw_norm = [w for w in _no_acc(c_art + " " + c_tit).split() if len(w) > 2]
    if kw_norm and _H_IDX:
        scored = []
        for tg, at, txt in _H_IDX:
            if tg in ("song", "child", "entry") and at.get("isDir") != "true":
                sid = at.get("id","")
                if sid in seen: continue
                score = sum(3 if w in _no_acc(at.get("artist","")) else 1 for w in kw_norm if w in txt)
                if score > 0: scored.append((score, at))
        scored.sort(key=lambda x: x[0], reverse=True)
        for _, at in scored[:12]:
            seen.add(at.get("id","")); hdd_songs.append(dict(at))

    rt = _E.Element("subsonic-response", status="ok")
    mc = _E.SubElement(rt, tag)
    for i in range(max(len(hdd_songs), len(ytm_songs))):
        if i < len(ytm_songs): _E.SubElement(mc, "song", **ytm_songs[i])
        if i < len(hdd_songs): _E.SubElement(mc, "song", **hdd_songs[i])
    return rt

def _fmt(rt, js, cb=None):
    _cln(rt)
    for x in rt.iter():
        a = x.attrib
        ca = a.get("coverArt")
        if ca:
            raw_ca = _RE.sub(r"^(hdd9_|hdd7_|hdd6_|hdd_|yt9_|yt7_|yt6_|yt5_)+", "", str(ca))
            if str(ca).startswith(("hdd_","hdd6_","hdd7_","hdd9_")) or str(a.get("id","")).startswith("hdd_"):
                a["coverArt"] = "hdd9_" + raw_ca
            else:
                a["coverArt"] = "yt9_" + raw_ca
        if x.tag in ("song","child","entry") and a.get("isDir") != "true" and not str(a.get("id","")).startswith("hdd_"):
            a.setdefault("bitRate", "256")
            a.setdefault("suffix", "aac")
            a.setdefault("contentType", "audio/aac")
            a.setdefault("samplingRate", "44100")
            a.setdefault("bitDepth", "16")
            a.setdefault("channelCount", "2")
            a.setdefault("type", "music")
    rt.attrib.update({"status":rt.attrib.get("status","ok"),"version":"1.16.1","type":"subsonic","serverVersion":"1.16.1"})
    if js:
        b = _J.dumps({"subsonic-response": _x2d(rt, 0)})
        return _R(content=f"{cb}({b});" if cb else b, media_type="application/json; charset=utf-8", headers=_CORS)
    rt.set("xmlns", "http://subsonic.org/restapi")
    return _R(content=b'<?xml version="1.0" encoding="UTF-8"?>\n' + _E.tostring(rt, encoding="utf-8"), media_type="application/xml; charset=utf-8", headers=_CORS)

def _check_auth(qd):
    u = str(qd.get("u") or "").strip()
    if not u: return True
    all_u = {**_USERS, "admin": _OS.environ.get("MIRASONIC_PASSWORD", _PASS)}
    if u not in all_u: return False
    exp = str(all_u[u])
    t, s = str(qd.get("t") or ""), str(qd.get("s") or "")
    if t and s: return _H.md5((exp + s).encode()).hexdigest().lower() == t.lower()
    rp = str(qd.get("p") or "")
    if rp.startswith("enc:"):
        try: rp = bytes.fromhex(rp[4:]).decode("utf-8", "ignore")
        except Exception: pass
    return (not rp) or (rp == exp)

_HDD_HTTP_CLIENT = None
def _get_hdd_http_client():
    global _HDD_HTTP_CLIENT
    if _HDD_HTTP_CLIENT is None or _HDD_HTTP_CLIENT.is_closed:
        _HDD_HTTP_CLIENT = httpx.AsyncClient(
            verify=False,
            timeout=httpx.Timeout(connect=10.0, read=60.0, write=15.0, pool=10.0),
            limits=httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=300),
        )
    return _HDD_HTTP_CLIENT

@app.middleware("http")
async def _umw(req, call_next):
    if req.method == "OPTIONS": return _R(status_code=200, headers=_CORS)
    _load_addon_opts()
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"): return await call_next(req)
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8","ignore"), keep_blank_values=True))
    if req.method == "POST":
        bf = await req.body()
        if bf:
            try: qi.extend([(str(k),str(v)) for k,v in _J.loads(bf).items()] if bf.strip().startswith(b"{") else _pq(bf.decode("utf-8","ignore"), keep_blank_values=True))
            except Exception: pass
        async def _rc(): return {"type": "http.request", "body": bf, "more_body": False}
        req._receive = _rc
    qd = dict(qi); fv = qd.get("f","").lower()
    js = fv in ("json","jsonp") or "application/json" in req.headers.get("accept","").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    lp = _A.get_running_loop()

    if "ping" in pl: return _fmt(_E.Element("subsonic-response", status="ok"), js, cb)
    if "/getcoverart" in pl:
        cid = str(qd.get("id") or "").strip()
        d = await lp.run_in_executor(_POOL, _get_art_bytes, cid) if cid else None
        if d:
            ct = "image/png" if d.startswith(b"\x89PNG") else "image/jpeg"
            return _R(content=d, media_type=ct, headers={**_CORS, "Content-Length": str(len(d)), "Cache-Control": "public, max-age=604800"})
        return _R(content=_PNG_1X1, media_type="image/png", headers={**_CORS, "Content-Length": str(len(_PNG_1X1))})

    if not _check_auth(qd):
        rt = _E.Element("subsonic-response", status="failed")
        _E.SubElement(rt, "error", code="40", message="Sai tai khoan hoac mat khau!")
        return _fmt(rt, js, cb)
    mp = _OS.environ.get("MIRASONIC_PASSWORD", _PASS)
    req.scope["query_string"] = _ue([(k, v) for k, v in qi if k not in ("u","p","t","s")] + [("u","admin"),("p",mp)]).encode()

    if "getlicense" in pl:
        rt = _E.Element("subsonic-response", status="ok"); _E.SubElement(rt, "license", valid="true", email="a@b.c"); return _fmt(rt, js, cb)
    if any(x in pl for x in ("getartistinfo","getalbuminfo","getlyrics","getopensubsonicextensions")):
        rt = _E.Element("subsonic-response", status="ok")
        tg = "artistInfo2" if "artistinfo2" in pl else ("artistInfo" if "artistinfo" in pl else ("albumInfo" if "albuminfo" in pl else ("lyrics" if "lyrics" in pl else "openSubsonicExtensions")))
        _E.SubElement(rt, tg); return _fmt(rt, js, cb)

    if "gettopsongs" in pl:
        art_q = qd.get("artist") or qd.get("query") or qd.get("id") or ""
        cnt = int(qd.get("count") or 25)
        rt = await lp.run_in_executor(_POOL, _build_top_songs, art_q, cnt)
        return _fmt(rt, js, cb)

    if "getsimilarsongs" in pl:
        s_id = qd.get("id") or qd.get("songId") or qd.get("artistId") or ""
        tg = "similarSongs2" if "2" in pl else "similarSongs"
        rt = await lp.run_in_executor(_POOL, _build_similar, s_id, tg)
        return _fmt(rt, js, cb)

    ish = any(isinstance(v, str) and v.startswith("hdd_") for k, v in qi if k in ("id","albumId","artistId","playlistId","songId"))
    if any(x in pl for x in ("/stream","/download","/avatar","/hls")):
        if ish:
            cq = [x for x in _hdd_q(qi) if x[0] != "f"]
            rh = {"User-Agent":"Resonus", **({"Range":req.headers["range"]} if "range" in req.headers else {})}
            hc = _get_hdd_http_client()
            up_req = hc.build_request("GET", f"{_HDD}{p}?{_ue(cq)}", headers=rh)
            up = await hc.send(up_req, stream=True)
            sh = {k.lower():v for k,v in up.headers.items() if k.lower() in ("content-type","content-length","content-range","accept-ranges")}; sh.update(_CORS)
            async def _g():
                try:
                    async for c in up.aiter_bytes(65536):
                        if c: yield c
                finally:
                    await up.aclose()
            return _SR(_g(), status_code=up.status_code, headers=sh)
        m = _RE.search(r"([A-Za-z0-9_-]{11})$", str(qd.get("id","")))
        if ("/stream" in pl or "/download" in pl) and m:
            vid = m.group(1)
            j = _ens_fast(vid)
            for _ in range(38):
                if j["d"]: break
                await _A.sleep(0.1)
            if not j["d"]:
                for _ in range(45):
                    if (_OS.path.exists(j["p"]) and _OS.path.getsize(j["p"]) >= 24576) or j["d"]: break
                    await _A.sleep(0.1)
            if _OS.path.exists(j["p"]) and _OS.path.getsize(j["p"]) > 0:
                if j["d"]:
                    fsize = _OS.path.getsize(j["p"])
                    if vid in _YL: _YL[vid]["size"] = str(fsize)
                    rng = req.headers.get("range") or req.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        try:
                            sp = rng[6:].split("-", 1)
                            st_b = int(sp[0]) if sp[0] else 0
                            en_b = int(sp[1]) if (len(sp) > 1 and sp[1]) else (fsize - 1)
                            en_b = min(en_b, fsize - 1)
                            ln_b = max(0, en_b - st_b + 1)
                            with open(j["p"], "rb") as f:
                                f.seek(st_b)
                                data = f.read(ln_b)
                            return _R(content=data, status_code=206, media_type="audio/aac", headers={**_CORS, "Accept-Ranges": "bytes", "Content-Range": f"bytes {st_b}-{en_b}/{fsize}", "Content-Length": str(len(data))})
                        except Exception: pass
                    return _R(content=open(j["p"], "rb").read(), status_code=200, media_type="audio/aac", headers={**_CORS, "Accept-Ranges": "bytes", "Content-Length": str(fsize)})
                async def _yg():
                    with open(j["p"], "rb") as f:
                        while True:
                            c = f.read(32768)
                            if c: yield c
                            elif j["d"]: break
                            else: await _A.sleep(0.05)
                return _SR(_yg(), status_code=200, media_type="audio/aac", headers=_CORS)
        return await call_next(req)

    if ish:
        hrt = await lp.run_in_executor(_POOL, _hdd_xml, p, qi)
        if hrt is not None: return _fmt(hrt, js, cb)

    rid = str(qd.get("id") or "")
    if rid.startswith("ar_") and "/getartist" in pl and "getartists" not in pl:
        rt = await lp.run_in_executor(_POOL, _build_artist_page, rid)
        return _fmt(rt, js, cb)

    vid = rid[3:] if rid.startswith("al_") else rid
    if any(x in pl for x in ("/getalbum","/getsong","/getmusicdirectory")):
        if _RE.match(r"^[A-Za-z0-9_-]{11}$", vid):
            s = await lp.run_in_executor(_POOL, _ensure_vid_meta, vid)
            if s:
                rt = _E.Element("subsonic-response", status="ok")
                if "song" in pl: _E.SubElement(rt, "song", **s)
                else:
                    tg = "directory" if "directory" in pl else "album"
                    al = _E.SubElement(rt, tg, id="al_"+vid, parent=s["artistId"], isDir="true", name=s["album"], title=s["album"], album=s["album"], artist=s["artist"], artistId=s["artistId"], coverArt=vid, songCount="1", duration=s["duration"], playCount="1", created=s["created"], year="2026", genre=s.get("genre","YouTube Music"))
                    _E.SubElement(al, "child" if tg=="directory" else "song", **s)
                return _fmt(rt, js, cb)

    if "search" in pl:
        global _S_SEQ, _LAST_Q
        q_str = (qd.get("query") or qd.get("any") or qd.get("q") or "").strip('" ')
        st = "searchResult2" if "2" in pl else "searchResult3"
        if len(q_str) == 1:
            rt = _E.Element("subsonic-response", status="ok"); _E.SubElement(rt, st); return _fmt(rt, js, cb)
        if q_str:
            qn, now = _no_acc(q_str), _TM.time()
            if qn not in _SCACHE or _SCACHE[qn][1] < now:
                enter = (qn == _LAST_Q); _LAST_Q = qn; _S_SEQ += 1; ms = _S_SEQ
                if not enter:
                    await _A.sleep(0.45)
                    if ms != _S_SEQ and qn not in _SCACHE:
                        rt = _E.Element("subsonic-response", status="ok"); _E.SubElement(rt, st); return _fmt(rt, js, cb)
                f1 = lp.run_in_executor(_POOL, _yt_search, q_str, "searchResult3")
                f2 = lp.run_in_executor(_POOL, _hdd_search, q_str, qi)
                mrt, hrt = await f1, await f2
                if hrt is not None and len(hrt) > 0: _ilv(mrt[0], hrt[0])
                _SCACHE[qn] = (_E.tostring(mrt), now + 300)
            mrt = _E.fromstring(_SCACHE[qn][0]); mrt[0].tag = st
            return _fmt(mrt, js, cb)

    fut = lp.run_in_executor(_POOL, _hdd_xml, p, qi)
    if "getalbumlist" in pl or "getrandomsongs" in pl:
        if not _YL: await lp.run_in_executor(_POOL, _yt_search, "Thùy Dung Lệ Quyên Bằng Kiều Bolero")
        mrt = _E.Element("subsonic-response", status="ok")
        off = int(qd.get("offset") or 0)
        if "albumlist" in pl:
            mc = _E.SubElement(mrt, "albumList2" if "2" in pl else "albumList")
            if off == 0 and qd.get("type","") != "starred":
                for s in [x for x in _YL.values() if not str(x.get("id","")).startswith("loc_")][:14]:
                    _E.SubElement(mc, "album", id="al_"+s["id"], parent=s["artistId"], isDir="true", name=s["album"], title=s["album"], album=s["album"], artist=s["artist"], artistId=s["artistId"], coverArt=s["id"], songCount="1", duration=s["duration"], playCount="1", created=s["created"], year="2026", genre=s.get("genre","YouTube Music"))
        else:
            mc = _E.SubElement(mrt, "randomSongs")
            for s in [x for x in _YL.values() if not str(x.get("id","")).startswith("loc_")][:15]:
                _E.SubElement(mc, "song", **s)
    else:
        resp = await call_next(req)
        body = b"".join([c async for c in resp.body_iterator])
        try: mrt = _cln(_E.fromstring(body))
        except Exception: mrt = None

    hrt = await fut
    if hrt is not None:
        if mrt is None or mrt.attrib.get("status") != "ok" or len(mrt) == 0: mrt = hrt
        elif len(hrt) > 0: _ilv(mrt[0], hrt[0])
    return _fmt(mrt, js, cb) if mrt is not None else _R(content=b"", status_code=200, headers=_CORS)

@app.get("/users", response_class=_HR)
async def _users_ui(admin_pass: str = "", act: str = "", u: str = "", p: str = ""):
    mp = _OS.environ.get("MIRASONIC_PASSWORD", _PASS)
    msg = ""
    if act and admin_pass != mp: msg = "<p style='color:#ff5555'>❌ Sai mật khẩu Admin!</p>"
    elif act == "add" and u and p:
        _USERS[u.strip()] = p.strip(); _save_u(); msg = f"<p style='color:#1db954'>✅ Đã lưu: <b>{u}</b></p>"
    elif act == "del" and u in _USERS:
        del _USERS[u]; _save_u(); msg = f"<p style='color:#ffb86c'>🗑️ Đã xóa: <b>{u}</b></p>"
    rows = "".join(f"<tr><td><b>{k}</b></td><td><code>{v}</code></td><td><a href='/users?act=del&u={k}&admin_pass={admin_pass}' style='color:#ff5555'>Xóa</a></td></tr>" for k, v in _USERS.items())
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Users</title><style>body{{background:#121212;color:#fff;font-family:sans-serif;padding:20px;max-width:480px;margin:auto}}input,button{{width:100%;padding:10px;margin:6px 0;border-radius:6px;border:1px solid #333;background:#222;color:#fff;box-sizing:border-box}}button{{background:#1db954;border:none;font-weight:bold}}table{{width:100%;margin-top:15px;border-collapse:collapse}}td,th{{padding:10px;border-bottom:1px solid #333;text-align:left}}</style></head><body><h2>👥 Quản Lý Tài Khoản</h2>{msg}<form method='get' action='/users'><input type='hidden' name='act' value='add'><input name='admin_pass' type='password' placeholder='Mật khẩu Admin' value='{admin_pass}' required><input name='u' placeholder='Tài khoản bạn bè' required><input name='p' placeholder='Mật khẩu' required><button type='submit'>➕ Lưu Tài Khoản</button></form><table><tr><th>User</th><th>Pass</th><th>Xóa</th></tr>{rows}</table></body></html>"

_SCACHE.clear()
_POOL.submit(_init_hdd)
_POOL.submit(_yt_search, "Thùy Dung Lệ Quyên Bằng Kiều Salvatore Adamo")







# --- K9: V1.3.2 CRISP 500x500 ARTWORK, YOUTUBE THUMBNAIL FIX & HDD->YTM->YT ORDER ---
import random as _RND
import unicodedata as _UD
import concurrent.futures as _CF

_REQ_POOL = _CF.ThreadPoolExecutor(max_workers=20)
_SUB_POOL = _CF.ThreadPoolExecutor(max_workers=24)
_ART_POOL = _CF.ThreadPoolExecutor(max_workers=12)

_ART_DIR = "/data/art_cache_v20" if _OS.path.isdir("/data") else "/tmp/art_cache_v20"
_STAR_F  = "/data/starred_v10.json" if _OS.path.isdir("/data") else "/tmp/starred_v10.json"
_OS.makedirs(_ART_DIR, exist_ok=True)
_ART_RAM.clear()
_CHAN_ID = {}
_ARTIST_THUMB = {}
_PL_THUMB = {}
_PL_META = {}
_PL_TRACKS_CACHE = {}
_ART_CACHE_SONGS = {}
_ART_CACHE_PLS = {}

try:
    _STARRED = _J.load(open(_STAR_F))
except Exception:
    _STARRED = {"artists": {}, "albums": {}, "songs": {}}

def _save_star():
    try:
        _J.dump(_STARRED, open(_STAR_F, "w"))
    except Exception:
        pass

def _nfc(s):
    return _UD.normalize("NFC", str(s or "")).lower().strip()

def _has_acc(s):
    return any(ord(c) > 127 for c in _nfc(s))

def _clean_artist_name(s):
    s = _UD.normalize("NFC", str(s or ""))
    s = _RE.sub(r"\[HDD\]|\[YT\]|\b(Official|Channel|Music|Topic|VEVO|Ca\s+s\u0129|Cs)\b", " ", s, flags=_RE.I)
    s = _RE.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split()).strip()

def _is_same_artist(target_art, cand_art, strict_acc=True):
    t_raw = _clean_artist_name(target_art)
    c_raw = _clean_artist_name(cand_art)
    t_nfc, c_nfc = _nfc(t_raw), _nfc(c_raw)
    if not t_nfc or not c_nfc:
        return False
    t_no, c_no = _no_acc(t_nfc), _no_acc(c_nfc)
    if not t_no or not c_no:
        return False
    if strict_acc and _has_acc(t_nfc):
        if _has_acc(c_nfc):
            if t_nfc == c_nfc:
                return True
            tw = [w for w in t_nfc.split() if len(w) > 1]
            cw = c_nfc.split()
            if len(tw) >= 2 and all(w in cw for w in tw) and t_nfc in c_nfc:
                return True
            if len(tw) == 1 and len(cw) == 1 and tw[0] == cw[0]:
                return True
            return False
        else:
            return t_no == c_no
    if t_no == c_no:
        return True
    tw = [w for w in t_no.split() if len(w) > 1]
    cw = c_no.split()
    if len(tw) >= 2 and all(w in cw for w in tw) and t_no in c_no:
        return True
    return False

def _match_query_text(q, text):
    q_nfc = _nfc(q)
    t_nfc = _nfc(text)
    if _has_acc(q_nfc):
        q_words = [w for w in _RE.sub(r"[^\w\s]", " ", q_nfc).split() if w]
        t_words = _RE.sub(r"[^\w\s]", " ", t_nfc).split()
        for qw in q_words:
            if _has_acc(qw):
                if qw not in t_words and qw not in t_nfc:
                    return False
            else:
                if qw not in _no_acc(t_nfc):
                    return False
        return True
    else:
        q_words = [w for w in _no_acc(q_nfc).split() if w]
        t_no = _no_acc(t_nfc)
        return all(w in t_no for w in q_words)

def _fix_url(u):
    u = str(u or "").strip()
    if u.startswith("//"):
        u = "https:" + u
    if "yt3.ggpht.com" in u or "googleusercontent.com" in u:
        u = _RE.sub(r"=s\d+[^/]*$", "=s500-c-k-c0x00ffffff-no-rj", u)
        u = _RE.sub(r"=w\d+-h\d+[^/]*$", "=w500-h500-l95-rj", u)
    return u

def _make_song(vid, tit, art, alb="", dur="240", is_vid=False, thumb_url=""):
    vid = str(vid or "").strip()
    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid): return None
    tit = _UD.normalize("NFC", str(tit or "YouTube Music")).strip()
    art = _UD.normalize("NFC", str(art or "YouTube Music")).strip()
    if art.lower() in ("youtube", "various artists", ""): art = "YouTube Music"
    alb = _UD.normalize("NFC", str(alb or "")).strip() or tit
    if thumb_url and ("googleusercontent.com" in thumb_url or "ggpht.com" in thumb_url):
        _YTM_THUMB[vid] = _RE.sub(r"=w\d+-h\d+[^/]*$", "=w500-h500-l95-rj", thumb_url)
    arid = "ar_" + _H.md5(_nfc(art).encode("utf-8")).hexdigest()[:10]
    _ARTIST_NAMES[arid] = art
    d_int = int(dur) if str(dur).isdigit() and int(dur) > 0 else 240
    ap = _OS.path.join(_AUD_DIR, f"{vid}.aac")
    f_sz = str(_OS.path.getsize(ap)) if (_OS.path.exists(ap) and _OS.path.getsize(ap) > 32768) else str(d_int * 32000)
    s = {
        "id": vid, "parent": "al_" + vid, "isDir": "false",
        "title": tit, "album": alb, "artist": art, "track": "1",
        "year": "2026", "genre": "YouTube" if is_vid else "YouTube Music",
        "coverArt": vid, "size": f_sz, "contentType": "audio/aac",
        "suffix": "aac", "transcodedContentType": "audio/aac", "transcodedSuffix": "aac",
        "duration": str(d_int), "bitRate": "256",
        "samplingRate": "44100", "bitDepth": "16", "channelCount": "2",
        "path": f"{art}/{alb}/{tit}.aac", "isVideo": "false",
        "created": "2026-01-01T00:00:00.000Z",
        "albumId": "al_" + vid, "artistId": arid, "type": "music", "mediaType": "song"
    }
    _YL[vid] = s
    return s

def _hdd_first(mc, hc):
    bt = {}
    for x in hc:
        bt.setdefault(x.tag, []).append(x)
    for x in mc:
        bt.setdefault(x.tag, []).append(x)
    out = []
    for tg in ("artist", "album", "song"):
        out.extend(bt.pop(tg, []))
    for _, lst in bt.items():
        out.extend(lst)
    mc[:] = out

def _hdd_search(q, qi):
    has_ac = _has_acc(q)
    vq = _UD.normalize("NFC", q).strip() if has_ac else _vn_q(q)
    nqi = [(k, vq if k in ("query","any","q") else v) for k, v in qi]
    rt = _hdd_xml("/rest/search3.view", nqi)
    if not q:
        return rt
    if rt is None or len(rt) == 0:
        rt = _E.Element("subsonic-response", status="ok")
        _E.SubElement(rt, "searchResult3")
    sr = rt[0]
    if has_ac:
        kept = []
        for x in list(sr):
            a = x.attrib
            full_t = f"{a.get('title','')} {a.get('name','')} {a.get('artist','')} {a.get('album','')}"
            if _match_query_text(q, full_t):
                kept.append(x)
        sr[:] = kept
    seen = {x.attrib.get("id") for x in sr}
    for tg, at, txt in _H_IDX:
        if at.get("id") in seen:
            continue
        full_t = f"{at.get('title','')} {at.get('name','')} {at.get('artist','')} {at.get('album','')}"
        if _match_query_text(q, full_t):
            seen.add(at.get("id"))
            _E.SubElement(sr, tg, **at)
    return rt

def _ytm_search_items(q, params=None, is_vid=False):
    out = []
    try:
        pl = {"query": q}
        if params: pl["params"] = params
        data = _ytm_post("search", pl)
        for m in _find_k(data, "musicResponsiveListItemRenderer"):
            vid = (m.get("playlistItemData") or {}).get("videoId") or ""
            if not vid:
                for w in _find_k(m, "watchEndpoint"):
                    if w.get("videoId"): vid = w["videoId"]; break
            if not _RE.match(r"^[A-Za-z0-9_-]{11}$", str(vid)): continue
            turl = ""
            for ths in _find_k(m, "thumbnails"):
                if isinstance(ths, list) and ths and isinstance(ths[-1], dict):
                    turl = _fix_url(ths[-1].get("url") or "")
            cols = m.get("flexColumns") or []
            if not cols: continue
            tit = "".join(r.get("text","") for runs in _find_k(cols[0], "runs") for r in runs if isinstance(r, dict)).strip()
            meta_txt = "".join(r.get("text","") for runs in _find_k(cols[1], "runs") for r in runs if isinstance(r, dict)).strip() if len(cols) > 1 else ""
            parts = [p.strip() for p in meta_txt.split("\u2022") if p.strip()]
            dur = "240"
            for fcol in (m.get("fixedColumns") or []):
                ftxt = "".join(r.get("text","") for runs in _find_k(fcol, "runs") for r in runs if isinstance(r, dict)).strip()
                if _RE.match(r"^\d+:\d+(:\d+)?$", ftxt):
                    dur = _dur_sec(ftxt)
            clean_p = []
            for p in parts:
                if _RE.match(r"^\d+:\d+(:\d+)?$", p): dur = _dur_sec(p)
                elif p.lower() not in ("song","b\u00e0i h\u00e1t","video","ep","single","album") and not _RE.search(r"\b(views|l\u01b0\u1ee3t xem|subscribers|ng\u01b0\u1eddi \u0111\u0103ng k\u00fd)\b", p, _RE.I):
                    clean_p.append(p)
            art = clean_p[0] if clean_p else "YouTube Music"
            alb = clean_p[1] if (len(clean_p) > 1 and not is_vid) else tit
            s = _make_song(vid, tit, art, alb, dur, is_vid=is_vid, thumb_url=turl)
            if s: out.append(s)
    except Exception:
        pass
    if out: _save_meta()
    return out

def _ytm_search_artists_and_pls(q):
    pls_out = []
    try:
        d_ar = _ytm_post("search", {"query": q, "params": "EgWKAQIgAWoKEAkQBRAKEAMQBA=="})
        for m in _find_k(d_ar, "musicResponsiveListItemRenderer"):
            cols = m.get("flexColumns") or []
            if not cols: continue
            aname = _UD.normalize("NFC", "".join(r.get("text","") for runs in _find_k(cols[0], "runs") for r in runs if isinstance(r, dict))).strip()
            if not aname: continue
            arid = "ar_" + _H.md5(_nfc(aname).encode("utf-8")).hexdigest()[:10]
            _ARTIST_NAMES[arid] = aname
            for ths in _find_k(m, "thumbnails"):
                if isinstance(ths, list) and ths and isinstance(ths[-1], dict):
                    u = _fix_url(ths[-1].get("url") or "")
                    if u: _ARTIST_THUMB[arid] = u
            for b in _find_k(m, "browseEndpoint"):
                bid = str(b.get("browseId") or "")
                if bid.startswith("UC"):
                    _CHAN_ID[arid] = bid
                    _CHAN_ID[_nfc(aname)] = bid
    except Exception:
        pass
    try:
        d_pl = _ytm_post("search", {"query": q, "params": "EgWKAQIoAWoKEAkQBRAKEAMQBA=="})
        for m in _find_k(d_pl, "musicResponsiveListItemRenderer"):
            bid = ""
            for b in _find_k(m, "browseEndpoint"):
                b_str = str(b.get("browseId") or "")
                if b_str.startswith(("VL","PL","RD","OLAK")):
                    bid = b_str[2:] if b_str.startswith("VL") else b_str
                    break
            if not bid: continue
            cols = m.get("flexColumns") or []
            if not cols: continue
            ptit = _UD.normalize("NFC", "".join(r.get("text","") for runs in _find_k(cols[0], "runs") for r in runs if isinstance(r, dict))).strip()
            mtxt = _UD.normalize("NFC", "".join(r.get("text","") for runs in _find_k(cols[1], "runs") for r in runs if isinstance(r, dict))).strip() if len(cols) > 1 else ""
            parts = [p.strip() for p in mtxt.split("\u2022") if p.strip()]
            owner = ""
            cnt = "20"
            for p in parts:
                if _RE.search(r"\d+\s*(b\u00e0i|songs|tracks|video)", p, _RE.I):
                    m_c = _RE.search(r"(\d+)", p)
                    if m_c: cnt = m_c.group(1)
                elif p.lower() not in ("playlist","danh s\u00e1ch ph\u00e1t","album","ep") and not _RE.search(r"\b(views|l\u01b0\u1ee3t xem)\b", p, _RE.I):
                    if not owner: owner = p
            turl = ""
            for ths in _find_k(m, "thumbnails"):
                if isinstance(ths, list) and ths and isinstance(ths[-1], dict):
                    turl = _fix_url(ths[-1].get("url") or "")
            if turl: _PL_THUMB[bid] = turl
            p_info = {"id": "pl_" + bid, "raw_id": bid, "title": ptit, "artist": owner or q, "songCount": cnt, "coverArt": "pl_" + bid}
            _PL_META[bid] = p_info
            pls_out.append(p_info)
    except Exception:
        pass
    return pls_out

def _extract_v_len(v):
    l_obj = v.get("lengthText") or {}
    d_str = l_obj.get("simpleText") or "".join(x.get("text","") for x in l_obj.get("runs", [])).strip()
    if not d_str:
        for ov in _find_k(v, "thumbnailOverlayTimeStatusRenderer"):
            tx = ov.get("text") or {}
            d_str = tx.get("simpleText") or "".join(x.get("text","") for x in tx.get("runs", [])).strip()
            if d_str: break
    return d_str

def _yt_web_search(q, sp_param=""):
    out_songs, out_chans, out_pls = [], [], []
    try:
        body = {
            "context": {"client": {"clientName": "WEB", "clientVersion": "2.20250101.00.00", "hl": "vi", "gl": "VN"}},
            "query": q
        }
        if sp_param:
            body["params"] = sp_param
        req = _U.Request(
            "https://www.youtube.com/youtubei/v1/search?prettyPrint=false",
            data=_J.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
            method="POST"
        )
        with _U.urlopen(req, timeout=6, context=_CTX) as r:
            data = _J.loads(r.read().decode("utf-8", "ignore"))

        for ch in _find_k(data, "channelRenderer"):
            cname = _UD.normalize("NFC", (ch.get("title") or {}).get("simpleText") or "".join(x.get("text","") for x in (ch.get("title") or {}).get("runs", []))).strip()
            if not cname: continue
            cid = str(ch.get("channelId") or ((ch.get("navigationEndpoint") or {}).get("browseEndpoint") or {}).get("browseId") or "").strip()
            arid = "ar_" + _H.md5(_nfc(cname).encode("utf-8")).hexdigest()[:10]
            _ARTIST_NAMES[arid] = cname
            if cid.startswith("UC"):
                _CHAN_ID[arid] = cid
                _CHAN_ID[_nfc(cname)] = cid
            ths = (ch.get("thumbnail") or {}).get("thumbnails") or []
            if ths and isinstance(ths[-1], dict) and ths[-1].get("url"):
                _ARTIST_THUMB[arid] = _fix_url(ths[-1]["url"])
            out_chans.append((arid, cname))

        for pl in _find_k(data, "playlistRenderer"):
            pid = str(pl.get("playlistId") or "").strip()
            if not pid: continue
            ptit = _UD.normalize("NFC", (pl.get("title") or {}).get("simpleText") or "".join(x.get("text","") for x in (pl.get("title") or {}).get("runs", []))).strip()
            byl = pl.get("shortBylineText") or pl.get("longBylineText") or {}
            owner = _UD.normalize("NFC", "".join(x.get("text","") for x in byl.get("runs", []))).strip() or q
            cnt = str(pl.get("videoCount") or "20")
            for u_cand in _find_k(pl, "url"):
                if isinstance(u_cand, str) and ("ytimg.com" in u_cand or "ggpht.com" in u_cand or "googleusercontent.com" in u_cand):
                    _PL_THUMB[pid] = _fix_url(u_cand)
            p_info = {"id": "pl_" + pid, "raw_id": pid, "title": ptit, "artist": owner, "songCount": cnt, "coverArt": "pl_" + pid}
            _PL_META[pid] = p_info
            out_pls.append(p_info)

        for lk in _find_k(data, "lockupViewModel"):
            cid_lk = str(lk.get("contentId") or "").strip()
            ctype = str(lk.get("contentType") or "")
            if not cid_lk or ("PLAYLIST" not in ctype and not cid_lk.startswith(("PL","OLAK"))):
                continue
            md = ((lk.get("metadata") or {}).get("lockupMetadataViewModel") or {})
            ptit = _UD.normalize("NFC", str((md.get("title") or {}).get("content") or "")).strip()
            if not ptit: continue
            owner = q
            rows = (((md.get("metadata") or {}).get("contentMetadataViewModel") or {}).get("metadataRows") or [])
            if rows and isinstance(rows[0], dict):
                pts = rows[0].get("metadataParts") or []
                if pts and isinstance(pts[0], dict):
                    owner = _UD.normalize("NFC", str(((pts[0].get("text") or {}).get("content")) or q)).strip()
            for src in _find_k(lk, "sources"):
                if isinstance(src, list) and src and isinstance(src[-1], dict) and src[-1].get("url"):
                    _PL_THUMB[cid_lk] = _fix_url(src[-1]["url"])
            p_info = {"id": "pl_" + cid_lk, "raw_id": cid_lk, "title": ptit, "artist": owner, "songCount": "20", "coverArt": "pl_" + cid_lk}
            _PL_META[cid_lk] = p_info
            out_pls.append(p_info)

        for v in _find_k(data, "videoRenderer"):
            vid = str(v.get("videoId") or "").strip()
            if not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid): continue
            tit = _UD.normalize("NFC", "".join(x.get("text","") for x in (v.get("title") or {}).get("runs", []))).strip()
            if not tit: continue
            byl_obj = v.get("ownerText") or v.get("longBylineText") or v.get("shortBylineText") or {}
            runs = byl_obj.get("runs") or []
            art = _UD.normalize("NFC", "".join(x.get("text","") for x in runs)).strip() or "YouTube"
            arid = "ar_" + _H.md5(_nfc(art).encode("utf-8")).hexdigest()[:10]
            _ARTIST_NAMES[arid] = art
            for rn in runs:
                bid = str(((rn.get("navigationEndpoint") or {}).get("browseEndpoint") or {}).get("browseId") or "").strip()
                if bid.startswith("UC"):
                    _CHAN_ID[arid] = bid
                    _CHAN_ID[_nfc(art)] = bid
            if arid not in _ARTIST_THUMB:
                for cht in _find_k(v.get("channelThumbnailSupportedRenderers") or {}, "thumbnails"):
                    if isinstance(cht, list) and cht and isinstance(cht[-1], dict) and cht[-1].get("url"):
                        _ARTIST_THUMB[arid] = _fix_url(cht[-1]["url"])
            d_str = _extract_v_len(v)
            if not d_str: continue
            s = _make_song(vid, tit, art, tit, _dur_sec(d_str), is_vid=True)
            if s: out_songs.append(s)
    except Exception:
        pass
    if out_songs or out_chans:
        _save_meta()
    return out_songs, out_chans, out_pls

def _yt_playlist_tracks(raw_pid, fallback_art=""):
    raw_pid = _RE.sub(r"^(VL|pl_|yt\d*_)+", "", str(raw_pid or "").strip())
    if not raw_pid: return []
    if raw_pid in _PL_TRACKS_CACHE and _PL_TRACKS_CACHE[raw_pid]:
        return _PL_TRACKS_CACHE[raw_pid]
    out, seen_v = [], set()
    try:
        d_nx = _ytm_post("next", {"playlistId": raw_pid, "isAudioOnly": True, "enablePersistentPlaylistPanel": True})
        for p in _find_k(d_nx, "playlistPanelVideoRenderer"):
            vid = str(p.get("videoId") or "").strip()
            if not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid) or vid in seen_v: continue
            tit = _UD.normalize("NFC", "".join(r.get("text","") for r in (p.get("title") or {}).get("runs", []))).strip()
            byl = _UD.normalize("NFC", "".join(r.get("text","") for r in ((p.get("longBylineText") or p.get("shortBylineText") or {}).get("runs", [])))).strip()
            parts = [x.strip() for x in byl.split("\u2022") if x.strip()]
            art = parts[0] if parts else (fallback_art or "YouTube Music")
            dstr = "".join(r.get("text","") for r in (p.get("lengthText") or {}).get("runs", [])).strip()
            seen_v.add(vid)
            s = _make_song(vid, tit, art, tit, _dur_sec(dstr or "240"), is_vid=False)
            if s: out.append(s)
    except Exception:
        pass
    if len(out) < 5:
        bid = raw_pid if raw_pid.startswith("VL") else ("VL" + raw_pid)
        try:
            body = {
                "context": {"client": {"clientName": "WEB", "clientVersion": "2.20250101.00.00", "hl": "vi", "gl": "VN"}},
                "browseId": bid
            }
            req = _U.Request(
                "https://www.youtube.com/youtubei/v1/browse?prettyPrint=false",
                data=_J.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
                method="POST"
            )
            with _U.urlopen(req, timeout=6, context=_CTX) as r:
                data = _J.loads(r.read().decode("utf-8", "ignore"))
            for pv in _find_k(data, "playlistVideoRenderer"):
                vid = str(pv.get("videoId") or "").strip()
                if not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid) or vid in seen_v: continue
                t_obj = pv.get("title") or {}
                tit = _UD.normalize("NFC", t_obj.get("simpleText") or "".join(x.get("text","") for x in t_obj.get("runs", []))).strip()
                if not tit: continue
                byl = pv.get("shortBylineText") or pv.get("longBylineText") or {}
                art = _UD.normalize("NFC", "".join(x.get("text","") for x in byl.get("runs", []))).strip() or fallback_art or "YouTube"
                d_str = _extract_v_len(pv)
                seen_v.add(vid)
                s = _make_song(vid, tit, art, tit, _dur_sec(d_str or "240"), is_vid=True)
                if s: out.append(s)
        except Exception:
            pass
    if out:
        _PL_TRACKS_CACHE[raw_pid] = out
        _save_meta()
    return out

def _yt_channel_videos(cid, cname):
    out, seen_v = [], set()
    if not cid or not str(cid).startswith("UC"):
        return out
    cname = _UD.normalize("NFC", str(cname or "YouTube")).strip()
    for prm in ("EgZ2aWRlb3PyBgQKAjoA", ""):
        try:
            body = {
                "context": {"client": {"clientName": "WEB", "clientVersion": "2.20250101.00.00", "hl": "vi", "gl": "VN"}},
                "browseId": cid
            }
            if prm: body["params"] = prm
            req = _U.Request(
                "https://www.youtube.com/youtubei/v1/browse?prettyPrint=false",
                data=_J.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
                method="POST"
            )
            with _U.urlopen(req, timeout=6, context=_CTX) as r:
                data = _J.loads(r.read().decode("utf-8", "ignore"))
            v_nodes = list(_find_k(data, "videoRenderer")) + list(_find_k(data, "gridVideoRenderer")) + list(_find_k(data, "playlistVideoRenderer"))
            for v in v_nodes:
                vid = str(v.get("videoId") or "").strip()
                if not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid) or vid in seen_v: continue
                t_obj = v.get("title") or {}
                tit = _UD.normalize("NFC", t_obj.get("simpleText") or "".join(x.get("text","") for x in t_obj.get("runs", []))).strip()
                if not tit: continue
                d_str = _extract_v_len(v)
                if not d_str: continue
                seen_v.add(vid)
                s = _make_song(vid, tit, cname, tit, _dur_sec(d_str), is_vid=True)
                if s: out.append(s)
            if len(out) >= 25:
                break
        except Exception:
            pass
    if len(out) < 20:
        uu_tracks = _yt_playlist_tracks("UU" + str(cid)[2:], cname)
        for s in uu_tracks:
            if s["id"] not in seen_v:
                seen_v.add(s["id"])
                s["artist"] = cname
                s["artistId"] = "ar_" + _H.md5(_nfc(cname).encode("utf-8")).hexdigest()[:10]
                out.append(s)
    if out: _save_meta()
    return out

def _yt_search(q, st="searchResult3"):
    rt = _E.Element("subsonic-response", status="ok")
    sr = _E.SubElement(rt, st)
    q = _UD.normalize("NFC", str(q or "")).strip()
    if not q: return rt
    if _RE.match(r"^[A-Za-z0-9_-]{11}$", q) and " " not in q:
        s = _ensure_vid_meta(q)
        if s: _E.SubElement(sr, "song", **s)
        return rt

    has_ac = _has_acc(q)
    f_songs = _SUB_POOL.submit(_ytm_search_items, q, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
    f_vids  = _SUB_POOL.submit(_ytm_search_items, q, "EgWKAQJQAWoKEAkQBRAKEAMQBA==", True)
    f_web   = _SUB_POOL.submit(_yt_web_search, q, "")
    f_ar_pl = _SUB_POOL.submit(_ytm_search_artists_and_pls, q)

    s_list = f_songs.result() or []
    yv_list = f_vids.result() or []
    v_list, ch_list, w_pls = f_web.result() or ([], [], [])
    ytm_pls = f_ar_pl.result() or []

    if has_ac:
        s_list  = [s for s in s_list  if _match_query_text(q, f"{s.get('title','')} {s.get('artist','')} {s.get('album','')}") or _is_same_artist(q, s.get("artist",""), True)]
        yv_list = [s for s in yv_list if _match_query_text(q, f"{s.get('title','')} {s.get('artist','')}") or _is_same_artist(q, s.get("artist",""), True)]
        v_list  = [s for s in v_list  if _match_query_text(q, f"{s.get('title','')} {s.get('artist','')}") or _is_same_artist(q, s.get("artist",""), True)]
        ch_list = [(arid, cn) for arid, cn in ch_list if _match_query_text(q, cn) or _is_same_artist(q, cn, True)]

    all_vids = v_list + yv_list
    merged, seen = [], set()
    ch_match = [v for v in all_vids if _is_same_artist(q, v.get("artist",""), has_ac)]
    other_v  = [v for v in all_vids if v not in ch_match]
    v_ordered = ch_match + other_v

    # Sap xep: YouTube Music chinh thuc (s_list) len truoc, sau do den YouTube thuong (v_ordered)
    for s_it in s_list:
        if s_it["id"] not in seen:
            seen.add(s_it["id"]); merged.append(s_it)
    for v_it in v_ordered:
        if v_it["id"] not in seen:
            seen.add(v_it["id"]); merged.append(v_it)

    ar_candidates, seen_ar = [], set()
    for arid, cname in ch_list:
        if arid not in seen_ar:
            seen_ar.add(arid)
            ar_candidates.append((0 if _is_same_artist(q, cname, has_ac) else 1, arid, cname))
    for s in merged:
        arid = s["artistId"]
        cname = s["artist"]
        if arid not in seen_ar:
            if has_ac and not (_match_query_text(q, cname) or _is_same_artist(q, cname, True)):
                continue
            seen_ar.add(arid)
            ar_candidates.append((0 if _is_same_artist(q, cname, has_ac) else 2, arid, cname))

    ar_candidates.sort(key=lambda x: x[0])
    for _, arid, cname in ar_candidates[:20]:
        at_dict = {"id": arid, "name": cname, "coverArt": arid, "albumCount": "30"}
        if arid in _STARRED.get("artists", {}):
            at_dict["starred"] = "2026-11-15T00:00:00.000Z"
        _E.SubElement(sr, "artist", **at_dict)

    seen_pl = set()
    for p_info in (w_pls + ytm_pls)[:8]:
        pid = p_info["id"]
        if pid in seen_pl: continue
        if has_ac and not _match_query_text(q, f"{p_info.get('title','')} {p_info.get('artist','')}"):
            continue
        seen_pl.add(pid)
        arid = "ar_" + _H.md5(_nfc(p_info["artist"]).encode("utf-8")).hexdigest()[:10]
        p_name = f"\U0001f4d1 [DS Ph\u00e1t] {p_info['title']}"
        _E.SubElement(sr, "album", id=pid, parent=arid, isDir="true", name=p_name, title=p_name, album=p_name, artist=p_info["artist"], artistId=arid, coverArt=pid, songCount=p_info["songCount"], duration="7200", created="2026-01-01T00:00:00.000Z", year="2026", genre="Playlist")

    for s in merged:
        arid = s["artistId"]
        _E.SubElement(sr, "album", id="al_"+s["id"], parent=arid, isDir="true", name=s["album"], title=s["album"], album=s["album"], artist=s["artist"], artistId=arid, coverArt=s["id"], songCount="1", duration=s["duration"], created=s["created"], year=s["year"], genre=s["genre"])
        _E.SubElement(sr, "song", **s)
    return rt

def _collect_artist_data(artist_q):
    raw_name = _UD.normalize("NFC", _resolve_artist_name(artist_q)).strip()
    art_clean = _clean_artist_name(raw_name) or raw_name or "Th\u00f9y Dung"
    ckey = _nfc(art_clean)
    now = _TM.time()
    if ckey in _ART_CACHE_SONGS and _ART_CACHE_SONGS[ckey][1] > now:
        return raw_name, _ART_CACHE_SONGS[ckey][0], _ART_CACHE_PLS.get(ckey, [])

    arid = str(artist_q) if str(artist_q).startswith("ar_") else ("ar_" + _H.md5(ckey.encode("utf-8")).hexdigest()[:10])
    f_ytm_s = _SUB_POOL.submit(_ytm_search_items, art_clean, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
    f_ytm_v = _SUB_POOL.submit(_ytm_search_items, art_clean, "EgWKAQJQAWoKEAkQBRAKEAMQBA==", True)
    f_web_g = _SUB_POOL.submit(_yt_web_search, art_clean, "")
    f_web_v = _SUB_POOL.submit(_yt_web_search, art_clean, "EgIQAQ==")
    f_web_p = _SUB_POOL.submit(_yt_web_search, art_clean, "EgIQAw==")
    f_ytm_p = _SUB_POOL.submit(_ytm_search_artists_and_pls, art_clean)

    ytm_songs = f_ytm_s.result() or []
    ytm_vids  = f_ytm_v.result() or []
    web_g_s, ch_list, web_g_p = f_web_g.result() or ([], [], [])
    web_v_s, _, _ = f_web_v.result() or ([], [], [])
    _, _, web_p_p = f_web_p.result() or ([], [], [])
    ytm_pls = f_ytm_p.result() or []

    cid = _CHAN_ID.get(arid) or _CHAN_ID.get(_nfc(raw_name)) or _CHAN_ID.get(ckey)
    canon_name = raw_name
    if not cid:
        for ch_arid, cname in ch_list:
            if _is_same_artist(art_clean, cname, True):
                cid = _CHAN_ID.get(ch_arid) or _CHAN_ID.get(_nfc(cname))
                canon_name = cname
                if ch_arid in _ARTIST_THUMB: _ARTIST_THUMB[arid] = _ARTIST_THUMB[ch_arid]
                break
    if not cid:
        for s in (web_g_s + web_v_s):
            if _is_same_artist(art_clean, s.get("artist",""), True):
                cid = _CHAN_ID.get(s.get("artistId","")) or _CHAN_ID.get(_nfc(s.get("artist","")))
                canon_name = s.get("artist") or canon_name
                if s.get("artistId") in _ARTIST_THUMB and arid not in _ARTIST_THUMB:
                    _ARTIST_THUMB[arid] = _ARTIST_THUMB[s["artistId"]]
                if cid: break

    ch_uploads = _yt_channel_videos(cid, canon_name) if cid else []

    hdd_list, seen = [], set()
    if _H_IDX:
        for tg, at, _ in _H_IDX:
            if tg in ("song", "child", "entry") and at.get("isDir") != "true":
                if _is_same_artist(art_clean, at.get("artist",""), True):
                    sid = at.get("id","")
                    if sid not in seen:
                        seen.add(sid); hdd_list.append(dict(at))

    yt_official_songs = []
    for s in ytm_songs:
        if s["id"] not in seen and _is_same_artist(art_clean, s.get("artist",""), True):
            sc = dict(s); sc["artistId"] = arid; _YL[sc["id"]] = sc
            seen.add(sc["id"]); yt_official_songs.append(sc)

    yt_channel_vids = []
    for s in (ch_uploads + web_v_s + web_g_s + ytm_vids):
        if s["id"] not in seen and _is_same_artist(art_clean, s.get("artist",""), True):
            sc = dict(s); sc["artistId"] = arid; _YL[sc["id"]] = sc
            seen.add(sc["id"]); yt_channel_vids.append(sc)

    out_tracks = hdd_list + yt_official_songs + yt_channel_vids

    pls_filtered, seen_pl = [], set()
    for p_info in (web_g_p + web_p_p + ytm_pls):
        pid = p_info["id"]
        if pid in seen_pl: continue
        if _is_same_artist(art_clean, p_info.get("artist",""), True) or _match_query_text(art_clean, p_info.get("title","")):
            seen_pl.add(pid)
            p_copy = dict(p_info)
            p_copy["owner_arid"] = arid
            _PL_META[p_info["raw_id"]] = p_copy
            pls_filtered.append(p_copy)

    if out_tracks:
        _ART_CACHE_SONGS[ckey] = (out_tracks, now + 600)
        _ART_CACHE_PLS[ckey] = pls_filtered
        for p_inf in pls_filtered[:4]:
            _SUB_POOL.submit(_yt_playlist_tracks, p_inf["raw_id"], canon_name)
    return canon_name, out_tracks, pls_filtered

def _build_top_songs(artist_q, count=60):
    _, tracks, _ = _collect_artist_data(artist_q)
    rt = _E.Element("subsonic-response", status="ok")
    mc = _E.SubElement(rt, "topSongs")
    for s in tracks[:count]:
        _E.SubElement(mc, "song", **s)
    return rt

def _build_artist_page(rid):
    aname, tracks, pls = _collect_artist_data(rid)
    yt_tracks = [s for s in tracks if not str(s.get("id","")).startswith("hdd_")]
    if aname:
        _ARTIST_NAMES[rid] = aname
    rt = _E.Element("subsonic-response", status="ok")
    top_pls = pls[:8]
    top_vids = yt_tracks[:45]
    ar_attr = {"id": rid, "name": (aname or "YouTube Music"), "coverArt": rid, "albumCount": str(len(top_pls) + len(top_vids))}
    if rid in _STARRED.get("artists", {}):
        ar_attr["starred"] = "2026-11-15T00:00:00.000Z"
    ar = _E.SubElement(rt, "artist", **ar_attr)
    for s in top_vids:
        real_t = s.get("title") or s.get("album") or "YouTube Music"
        _E.SubElement(ar, "album", id="al_"+s["id"], parent=rid, isDir="true", name=real_t, title=real_t, album=real_t, artist=(aname or s["artist"]), artistId=rid, coverArt=s["id"], songCount="1", duration=s["duration"], created=s["created"], year="2026", genre=s.get("genre","YouTube Music"))
    for p_info in top_pls:
        p_name = f"\U0001f4d1 [DS Ph\u00e1t] {p_info['title']}"
        _E.SubElement(ar, "album", id=p_info["id"], parent=rid, isDir="true", name=p_name, title=p_name, album=p_name, artist=(aname or p_info["artist"]), artistId=rid, coverArt=p_info["id"], songCount=str(p_info.get("songCount","20")), duration="7200", created="2026-01-01T00:00:00.000Z", year="2026", genre="Playlist")
    return rt

def _build_playlist_or_all_album(aid, is_dir=False):
    rt = _E.Element("subsonic-response", status="ok")
    tg = "directory" if is_dir else "album"
    ch_tg = "child" if is_dir else "song"
    if aid.startswith(("al_all_", "ar_")):
        rid = aid[7:] if aid.startswith("al_all_") else aid
        aname, tracks, _ = _collect_artist_data(rid)
        all_title = f"\U0001f4bf T\u1ea5t C\u1ea3 B\u00e0i H\u00e1t - {aname}"
        dur_all = str(sum(int(x.get("duration", 240)) for x in tracks if str(x.get("duration","")).isdigit()) or 7200)
        cov = tracks[0]["id"] if tracks else rid
        al = _E.SubElement(rt, tg, id=aid, parent=rid, isDir="true", name=all_title, title=all_title, album=all_title, artist=aname, artistId=rid, coverArt=cov, songCount=str(len(tracks)), duration=dur_all, created="2026-01-01T00:00:00.000Z", year="2026", genre="YouTube Music")
        for idx, s in enumerate(tracks[:100], 1):
            sc = dict(s); sc["track"] = str(idx); sc["artistId"] = rid
            _E.SubElement(al, ch_tg, **sc)
        return rt
    raw_pid = _RE.sub(r"^(yt\d*_|pl_)+", "", aid)
    p_info = _PL_META.get(raw_pid, {})
    ptit = p_info.get("title") or "Danh S\u00e1ch Ph\u00e1t YouTube"
    part = p_info.get("artist") or "YouTube Music"
    arid = p_info.get("owner_arid") or ("ar_" + _H.md5(_nfc(part).encode("utf-8")).hexdigest()[:10])
    tracks = _yt_playlist_tracks(raw_pid, part)
    dur_all = str(sum(int(x.get("duration", 240)) for x in tracks if str(x.get("duration","")).isdigit()) or 7200)
    cov = "pl_" + raw_pid if raw_pid in _PL_THUMB else (tracks[0]["id"] if tracks else "")
    al = _E.SubElement(rt, tg, id="pl_"+raw_pid, parent=arid, isDir="true", name=ptit, title=ptit, album=ptit, artist=part, artistId=arid, coverArt=cov, songCount=str(len(tracks)), duration=dur_all, created="2026-01-01T00:00:00.000Z", year="2026", genre="Playlist")
    for idx, s in enumerate(tracks[:100], 1):
        sc = dict(s); sc["track"] = str(idx); sc["album"] = ptit; sc["albumId"] = "pl_" + raw_pid; sc["artistId"] = arid
        _E.SubElement(al, ch_tg, **sc)
    return rt

def _ens_fast(vid):
    ap = _OS.path.join(_AUD_DIR, f"{vid}.aac")
    if _OS.path.exists(ap) and _OS.path.getsize(ap) > 32768:
        if vid in _YL: _YL[vid]["size"] = str(_OS.path.getsize(ap))
        return {"p": ap, "d": True}
    if vid in _FAST_JOBS and not _FAST_JOBS[vid]["d"]:
        return _FAST_JOBS[vid]
    j = {"p": ap, "d": False}
    _FAST_JOBS[vid] = j
    def _run():
        try:
            c1 = ["yt-dlp", "--no-playlist", "--no-warnings", "-q", "--no-check-certificate", "--concurrent-fragments", "8", "-f", "140/251/bestaudio/best", "-o", "-", f"https://www.youtube.com/watch?v={vid}"]
            c2 = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "2", "-i", "pipe:0", "-vn", "-ac", "2", "-ar", "44100", "-c:a", "aac", "-b:a", "256k", "-f", "adts", ap]
            p1 = _SP.Popen(c1, stdout=_SP.PIPE, stderr=_SP.DEVNULL)
            p2 = _SP.Popen(c2, stdin=p1.stdout, stdout=_SP.DEVNULL, stderr=_SP.DEVNULL)
            p1.stdout.close(); p2.communicate(timeout=3600)
            if _OS.path.exists(ap) and _OS.path.getsize(ap) > 32768 and vid in _YL:
                _YL[vid]["size"] = str(_OS.path.getsize(ap))
        except Exception:
            pass
        finally:
            j["d"] = True
    _TH.Thread(target=_run, daemon=True).start()
    return j

def _to_car_jpg(d, is_yt_16_9=False):
    if not d or len(d) < 400:
        return None
    tid = f"{_TH.get_ident()}_{_RND.randint(1000,9999)}"
    fin = f"/tmp/art_in_{tid}.jpg"
    fout = f"/tmp/art_out_{tid}.jpg"
    try:
        open(fin, "wb").write(d)
        vf = "crop=270:270:105:45,scale=480:480" if is_yt_16_9 else "scale=480:480:force_original_aspect_ratio=increase,crop=480:480"
        p = _SP.run(["ffmpeg","-y","-loglevel","error","-i",fin,"-frames:v","1","-vf",vf,"-strict","-2","-q:v","2",fout], stdout=_SP.PIPE, stderr=_SP.PIPE, timeout=5)
        if p.returncode == 0 and _OS.path.exists(fout) and _OS.path.getsize(fout) > 400:
            return open(fout, "rb").read()
    except Exception:
        pass
    finally:
        for fp in (fin, fout):
            try:
                if _OS.path.exists(fp): _OS.remove(fp)
            except Exception:
                pass
    return d if d.startswith(b"\xff\xd8") else None

def _get_art_bytes(cid):
    if not cid: return None
    s = str(cid or "").strip()
    is_hdd = bool(_RE.match(r"^hdd\d*_", s))
    clean_s = _RE.sub(r"^(hdd\d*_|yt\d*_)+", "", s)
    if clean_s.startswith("al_all_"):
        clean_s = clean_s[7:]

    if _RE.match(r"^ar_[0-9a-f]{10}$", clean_s) and not is_hdd:
        ckey = "ar_" + clean_s
        if ckey in _ART_RAM: return _ART_RAM[ckey]
        cf = _OS.path.join(_ART_DIR, _H.md5(ckey.encode()).hexdigest() + ".jpg")
        if _OS.path.exists(cf) and _OS.path.getsize(cf) > 400:
            d = open(cf, "rb").read()
            _ART_RAM[ckey] = d; return d
        if clean_s not in _ARTIST_THUMB:
            aname = _resolve_artist_name(clean_s)
            if aname:
                _yt_web_search(aname, "")
                if clean_s not in _ARTIST_THUMB:
                    _ytm_search_artists_and_pls(aname)
        tu = _ARTIST_THUMB.get(clean_s, "")
        if tu:
            try:
                with _U.urlopen(_U.Request(_fix_url(tu), headers={"User-Agent":"Mozilla/5.0"}), timeout=5, context=_CTX) as r:
                    d = r.read()
                    if r.status == 200 and len(d) > 400:
                        jpg = d if d.startswith(b"\xff\xd8") else (_to_car_jpg(d, False) or d)
                        open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
            except Exception:
                pass

    if clean_s.startswith("pl_") and len(clean_s) > 12 and not is_hdd:
        raw_pid = clean_s[3:]
        ckey = "pl_" + raw_pid
        if ckey in _ART_RAM: return _ART_RAM[ckey]
        cf = _OS.path.join(_ART_DIR, _H.md5(ckey.encode()).hexdigest() + ".jpg")
        if _OS.path.exists(cf) and _OS.path.getsize(cf) > 400:
            d = open(cf, "rb").read()
            _ART_RAM[ckey] = d; return d
        tu = _PL_THUMB.get(raw_pid, "")
        if tu:
            try:
                with _U.urlopen(_U.Request(_fix_url(tu), headers={"User-Agent":"Mozilla/5.0"}), timeout=5, context=_CTX) as r:
                    d = r.read()
                    if r.status == 200 and len(d) > 400:
                        jpg = _to_car_jpg(d, is_yt_16_9=("hqdefault" in tu)) or d
                        open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
            except Exception:
                pass
        tr_list = _PL_TRACKS_CACHE.get(raw_pid) or _yt_playlist_tracks(raw_pid)
        if tr_list and tr_list[0].get("id"):
            clean_s = tr_list[0]["id"]

    raw_id = clean_s[3:] if (clean_s.startswith("al_") and len(clean_s) == 14) else clean_s
    kind = "hdd" if is_hdd else ("yt" if (s.startswith("yt") or _RE.match(r"^[A-Za-z0-9_-]{11}$", raw_id)) else "hdd")
    k_id = (_ART_MAP.get(raw_id, "") or raw_id) if kind == "hdd" else raw_id
    ckey = f"{kind}_{k_id}"
    if ckey in _ART_RAM: return _ART_RAM[ckey]
    cf = _OS.path.join(_ART_DIR, _H.md5(ckey.encode()).hexdigest() + ".jpg")
    if _OS.path.exists(cf) and _OS.path.getsize(cf) > 400:
        d = open(cf, "rb").read()
        if len(_ART_RAM) < 800: _ART_RAM[ckey] = d
        return d

    if kind == "hdd" and _HDD:
        alid = _ART_MAP.get(raw_id, "")
        cands = []
        for x in ([raw_id, "mf-"+raw_id, "al-"+alid, alid, "al-"+raw_id, raw_id[3:] if raw_id.startswith(("al-","mf-")) else ""] if alid else [raw_id, "mf-"+raw_id, "al-"+raw_id, raw_id[3:] if raw_id.startswith(("al-","mf-")) else ""]):
            if x and x not in cands: cands.append(x)
        with _ART_SEM:
            for cand in cands:
                try:
                    cq = [x for x in _hdd_q([("id", cand), ("size", "500")]) if x[0] != "f"]
                    with _U.urlopen(_U.Request(f"{_HDD}/rest/getCoverArt.view?{_ue(cq)}", headers={"User-Agent":"Resonus"}), timeout=6, context=_CTX) as r:
                        d = r.read()
                        if r.status == 200 and len(d) > 400 and not d.lstrip().startswith(b"<"):
                            jpg = d if d.startswith(b"\xff\xd8") else (_to_car_jpg(d, False) or d)
                            open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
                except Exception:
                    pass
        qt = _HDD_META.get(raw_id) or _HDD_META.get(k_id)
        if qt:
            s_items = _ytm_search_items(qt, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
            if s_items: raw_id = s_items[0]["id"]

    m = _RE.search(r"([A-Za-z0-9_-]{11})$", raw_id)
    if m:
        vid = m.group(1)
        if vid in _YTM_THUMB:
            try:
                tu = _RE.sub(r"=w\d+-h\d+[^/]*$", "=w500-h500-l95-rj", _YTM_THUMB[vid])
                with _U.urlopen(_U.Request(tu, headers={"User-Agent":"Mozilla/5.0"}), timeout=4, context=_CTX) as r:
                    d = r.read()
                    if r.status == 200 and len(d) > 400:
                        jpg = d if d.startswith(b"\xff\xd8") else (_to_car_jpg(d, False) or d)
                        open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
            except Exception:
                pass
        for rs in ("hqdefault.jpg", "mqdefault.jpg"):
            try:
                with _U.urlopen(_U.Request(f"https://i.ytimg.com/vi/{vid}/{rs}", headers={"User-Agent":"Mozilla/5.0"}), timeout=4, context=_CTX) as r:
                    d = r.read()
                    if r.status == 200 and len(d) > 400:
                        jpg = _to_car_jpg(d, is_yt_16_9=(rs == "hqdefault.jpg")) or d
                        if jpg:
                            open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
            except Exception:
                pass
    return None

def _prewarm_list(ids):
    for cid in ids[:24]:
        try: _get_art_bytes(cid)
        except Exception: pass

def _fmt(rt, js, cb=None):
    _cln(rt)
    warm = []
    for x in rt.iter():
        a = x.attrib
        ca = a.get("coverArt")
        if ca:
            raw_ca = _RE.sub(r"^(hdd\d*_|yt\d*_)+", "", str(ca))
            if str(ca).startswith("hdd") or str(a.get("id","")).startswith("hdd_"):
                a["coverArt"] = "hdd20_" + raw_ca
            else:
                a["coverArt"] = "yt20_" + raw_ca
            warm.append(a["coverArt"])
        if x.tag in ("song","child","entry") and a.get("isDir") != "true" and not str(a.get("id","")).startswith("hdd_"):
            a.setdefault("bitRate", "256")
            a.setdefault("suffix", "aac")
            a.setdefault("contentType", "audio/aac")
            a.setdefault("samplingRate", "44100")
            a.setdefault("bitDepth", "16")
            a.setdefault("channelCount", "2")
            a.setdefault("type", "music")
    if warm:
        _ART_POOL.submit(_prewarm_list, list(dict.fromkeys(warm)))
    rt.attrib.update({"status":rt.attrib.get("status","ok"),"version":"1.16.1","type":"subsonic","serverVersion":"1.16.1"})
    if js:
        b = _J.dumps({"subsonic-response": _x2d(rt, 0)})
        return _R(content=f"{cb}({b});" if cb else b, media_type="application/json; charset=utf-8", headers=_CORS)
    rt.set("xmlns", "http://subsonic.org/restapi")
    return _R(content=b'<?xml version="1.0" encoding="UTF-8"?>\n' + _E.tostring(rt, encoding="utf-8"), media_type="application/xml; charset=utf-8", headers=_CORS)

def _hdd_songs():
    if not _H_IDX: _init_hdd()
    return [dict(a) for t, a, _ in _H_IDX if t in ("song","child","entry") and a.get("isDir") != "true"]

@app.middleware("http")
async def _k9_mw(req, call_next):
    if req.method == "OPTIONS": return await call_next(req)
    _load_addon_opts()
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"): return await call_next(req)
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8","ignore"), keep_blank_values=True))
    if req.method == "POST":
        bf = await req.body()
        if bf:
            try: qi.extend([(str(k),str(v)) for k,v in _J.loads(bf).items()] if bf.strip().startswith(b"{") else _pq(bf.decode("utf-8","ignore"), keep_blank_values=True))
            except Exception: pass
        async def _rc(): return {"type": "http.request", "body": bf, "more_body": False}
        req._receive = _rc
    qd = dict(qi); fv = qd.get("f","").lower()
    js = fv in ("json","jsonp") or "application/json" in req.headers.get("accept","").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    lp = _A.get_running_loop()

    if "/getcoverart" in pl:
        cid = str(qd.get("id") or "").strip()
        d = await lp.run_in_executor(_ART_POOL, _get_art_bytes, cid) if cid else None
        if d:
            return _R(content=d, media_type="image/jpeg", headers={**_CORS, "Content-Length": str(len(d)), "Cache-Control": "public, max-age=604800"})
        return _R(content=_PNG_1X1, media_type="image/png", headers={**_CORS, "Content-Length": str(len(_PNG_1X1))})

    if not _check_auth(qd): return await call_next(req)

    if "getartistinfo" in pl:
        rid = str(qd.get("id") or "").strip()
        rt = _E.Element("subsonic-response", status="ok")
        tg = "artistInfo2" if "2" in pl else "artistInfo"
        ai = _E.SubElement(rt, tg)
        if rid.startswith("ar_"):
            auth_p = _ue([(k, v) for k, v in qi if k in ("u","p","t","s","v","c")])
            base_u = str(req.base_url).rstrip("/")
            if "nhacuakhoa.online" in base_u and base_u.startswith("http://"):
                base_u = "https://" + base_u[7:]
            img_u = f"{base_u}/rest/getCoverArt.view?id=yt20_{rid}&{auth_p}"
            for itg in ("smallImageUrl", "mediumImageUrl", "largeImageUrl"):
                el = _E.SubElement(ai, itg); el.text = img_u
        return _fmt(rt, js, cb)

    if "gettopsongs" in pl:
        art_q = qd.get("artist") or qd.get("query") or qd.get("id") or ""
        cnt = int(qd.get("count") or 60)
        rt = await lp.run_in_executor(_REQ_POOL, _build_top_songs, art_q, cnt)
        return _fmt(rt, js, cb)

    rid = str(qd.get("id") or "").strip()
    if rid.startswith("ar_") and "/getartist" in pl and "getartists" not in pl and "artistinfo" not in pl:
        rt = await lp.run_in_executor(_REQ_POOL, _build_artist_page, rid)
        return _fmt(rt, js, cb)

    if (rid.startswith("pl_") or rid.startswith("al_all_") or (rid.startswith("ar_") and any(x in pl for x in ("/getalbum","/getmusicdirectory")))) and any(x in pl for x in ("/getalbum","/getmusicdirectory")):
        rt = await lp.run_in_executor(_REQ_POOL, _build_playlist_or_all_album, rid, "directory" in pl)
        return _fmt(rt, js, cb)

    # Tim kiem voi thu tu uu tien: 1. HDD -> 2. YouTube Music -> 3. YouTube
    if "search" in pl:
        global _S_SEQ, _LAST_Q
        q_str = _UD.normalize("NFC", (qd.get("query") or qd.get("any") or qd.get("q") or "").strip('" '))
        st = "searchResult2" if "2" in pl else "searchResult3"
        if len(q_str) == 1:
            rt = _E.Element("subsonic-response", status="ok"); _E.SubElement(rt, st); return _fmt(rt, js, cb)
        if q_str:
            qn, now = _nfc(q_str), _TM.time()
            if qn not in _SCACHE or _SCACHE[qn][1] < now:
                enter = (qn == _LAST_Q); _LAST_Q = qn; _S_SEQ += 1; ms = _S_SEQ
                if not enter:
                    await _A.sleep(0.4)
                    if ms != _S_SEQ and qn not in _SCACHE:
                        rt = _E.Element("subsonic-response", status="ok"); _E.SubElement(rt, st); return _fmt(rt, js, cb)
                f1 = lp.run_in_executor(_REQ_POOL, _yt_search, q_str, "searchResult3")
                f2 = lp.run_in_executor(_REQ_POOL, _hdd_search, q_str, qi)
                mrt, hrt = await f1, await f2
                if hrt is not None and len(hrt) > 0:
                    _hdd_first(mrt[0], hrt[0])
                _SCACHE[qn] = (_E.tostring(mrt), now + 300)
            mrt = _E.fromstring(_SCACHE[qn][0]); mrt[0].tag = st
            return _fmt(mrt, js, cb)

    if "/star" in pl or "/unstar" in pl:
        is_un = "/unstar" in pl
        hdd_qi = []
        for k, v in qi:
            if k in ("id", "albumId", "artistId") and v:
                sv = str(v).strip()
                if sv.startswith("hdd_"):
                    hdd_qi.append((k, sv))
                elif k == "artistId" or sv.startswith("ar_"):
                    if is_un: _STARRED.get("artists", {}).pop(sv, None)
                    else: _STARRED.setdefault("artists", {})[sv] = _resolve_artist_name(sv)
                elif k == "albumId" or sv.startswith(("al_","pl_")):
                    vid = sv[3:] if sv.startswith("al_") else sv
                    if is_un: _STARRED.get("albums", {}).pop(vid, None)
                    else: _STARRED.setdefault("albums", {})[vid] = _YL.get(vid, {})
                else:
                    if is_un: _STARRED.get("songs", {}).pop(sv, None)
                    else: _STARRED.setdefault("songs", {})[sv] = _YL.get(sv, {})
        _save_star()
        if hdd_qi:
            await lp.run_in_executor(_REQ_POOL, _hdd_xml, p, qi)
        return _fmt(_E.Element("subsonic-response", status="ok"), js, cb)

    if "getstarred" in pl:
        hrt = await lp.run_in_executor(_REQ_POOL, _hdd_xml, p, qi)
        rt = _E.Element("subsonic-response", status="ok")
        tg = "starred2" if "2" in pl else "starred"
        sc = _E.SubElement(rt, tg)
        if hrt is not None and len(hrt) > 0:
            for x in hrt[0]: sc.append(x)
        for arid, aname in (_STARRED.get("artists") or {}).items():
            _E.SubElement(sc, "artist", id=arid, name=(aname or "YouTube Music"), coverArt=arid, albumCount="25", starred="2026-11-15T00:00:00.000Z")
        for vid, s in (_STARRED.get("albums") or {}).items():
            if isinstance(s, dict) and s.get("id"):
                _E.SubElement(sc, "album", id="al_"+s["id"], parent=s.get("artistId",""), isDir="true", name=s.get("album",""), title=s.get("album",""), album=s.get("album",""), artist=s.get("artist",""), artistId=s.get("artistId",""), coverArt=s["id"], songCount="1", duration=s.get("duration","240"), created="2026-01-01T00:00:00.000Z", year="2026", starred="2026-11-15T00:00:00.000Z")
        for vid, s in (_STARRED.get("songs") or {}).items():
            if not (isinstance(s, dict) and s.get("id")) and vid in _YL:
                s = _YL[vid]
            if isinstance(s, dict) and s.get("id"):
                _E.SubElement(sc, "song", **{**s, "starred": "2026-11-15T00:00:00.000Z"})
        return _fmt(rt, js, cb)

    if "/stream" in pl or "/download" in pl:
        sid = str(qd.get("id") or "").strip()
        if sid and sid not in _ART_RAM:
            _ART_POOL.submit(_get_art_bytes, sid)
        if not sid.startswith("hdd_"):
            m = _RE.search(r"([A-Za-z0-9_-]{11})$", sid)
            if m:
                vid = m.group(1)
                dur_v = int((_YL.get(vid) or {}).get("duration") or 240)
                if dur_v > 600:
                    j = _ens_fast(vid)
                    for _ in range(60):
                        if (_OS.path.exists(j["p"]) and _OS.path.getsize(j["p"]) >= 32768) or j["d"]: break
                        await _A.sleep(0.1)
                    if _OS.path.exists(j["p"]) and _OS.path.getsize(j["p"]) > 0:
                        async def _long_g():
                            with open(j["p"], "rb") as f:
                                while True:
                                    c = f.read(32768)
                                    if c: yield c
                                    elif j["d"]: break
                                    else: await _A.sleep(0.05)
                        return _SR(_long_g(), status_code=200, media_type="audio/aac", headers=_CORS)
        return await call_next(req)

    if "getrandomsongs" in pl:
        cnt = int(qd.get("size") or qd.get("count") or 30)
        h_all = await lp.run_in_executor(_REQ_POOL, _hdd_songs)
        if not _YL:
            await lp.run_in_executor(_REQ_POOL, _yt_search, "Bolero Nh\u1ea1c V\u00e0ng L\u1ec7 Quy\u00ean B\u1eb1ng Ki\u1ec1u Th\u00f9y Dung")
        y_all = [dict(x) for x in _YL.values() if not str(x.get("id","")).startswith("loc_")]
        h_pick = _RND.sample(h_all, min(len(h_all), cnt // 2 + 5)) if h_all else []
        y_pick = _RND.sample(y_all, min(len(y_all), cnt // 2 + 5)) if y_all else []
        rt = _E.Element("subsonic-response", status="ok")
        mc = _E.SubElement(rt, "randomSongs")
        out = []
        for i in range(max(len(h_pick), len(y_pick))):
            if i < len(h_pick): out.append(h_pick[i])
            if i < len(y_pick): out.append(y_pick[i])
        for s in out[:cnt]:
            _E.SubElement(mc, "song", **s)
        return _fmt(rt, js, cb)

    if "getalbumlist" in pl:
        lt = qd.get("type","").lower()
        off = int(qd.get("offset") or 0)
        hrt = await lp.run_in_executor(_REQ_POOL, _hdd_xml, p, qi)
        mrt = _E.Element("subsonic-response", status="ok")
        mc = _E.SubElement(mrt, "albumList2" if "2" in pl else "albumList")
        h_als = list(hrt[0]) if (hrt is not None and len(hrt) > 0) else []
        if lt in ("alphabeticalbyname","alphabeticalbyartist","starred","byyear","bygenre") or off > 0:
            for x in h_als: mc.append(x)
            return _fmt(mrt, js, cb)
        seen_h = {x.attrib.get("id") for x in h_als}
        h_idx_als = [dict(at) for tg, at, _ in _H_IDX if tg == "album" and at.get("id") not in seen_h]
        if h_idx_als:
            _RND.shuffle(h_idx_als)
            for at in h_idx_als[:max(0, 10 - len(h_als))]:
                h_als.append(_E.Element("album", **at))
        if lt == "random" and h_als:
            _RND.shuffle(h_als)
        if not _YL:
            await lp.run_in_executor(_REQ_POOL, _yt_search, "Th\u00f9y Dung L\u1ec7 Quy\u00ean B\u1eb1ng Ki\u1ec1u Bolero")
        yt_all = [x for x in _YL.values() if not str(x.get("id","")).startswith("loc_")]
        if lt == "recent": yt_sl = yt_all[0:10]
        elif lt == "newest": yt_sl = yt_all[10:20] or yt_all[0:10]
        elif lt == "frequent": yt_sl = yt_all[20:30] or yt_all[:10]
        else: yt_sl = _RND.sample(yt_all, min(10, len(yt_all))) if yt_all else []
        y_als = [_E.Element("album", id="al_"+s["id"], parent=s["artistId"], isDir="true", name=s["album"], title=s["album"], album=s["album"], artist=s["artist"], artistId=s["artistId"], coverArt=s["id"], songCount="1", duration=s["duration"], playCount="1", created=s["created"], year="2026", genre=s.get("genre","YouTube Music")) for s in yt_sl]
        for i in range(max(len(h_als), len(y_als))):
            if i < len(h_als): mc.append(h_als[i])
            if i < len(y_als): mc.append(y_als[i])
        return _fmt(mrt, js, cb)

    return await call_next(req)

_SCACHE.clear()

# --- K10: V1.3.3 AUTO-CLEANUP CACHE, LIVE LYRICS & SCROBBLE HISTORY ---
import shutil as _SH

_LSTS.update({"structuredLyrics", "line"})
_INTS.update({"start", "offset"})

_HIST_F = "/data/yt_history_v1.json" if _OS.path.isdir("/data") else "/tmp/yt_history_v1.json"
_LYR_F  = "/data/lyrics_cache_v1.json" if _OS.path.isdir("/data") else "/tmp/lyrics_cache_v1.json"

try:
    _YT_HIST = _J.load(open(_HIST_F))
except Exception:
    _YT_HIST = {"recent": [], "counts": {}}

try:
    _LYR_CACHE = _J.load(open(_LYR_F))
except Exception:
    _LYR_CACHE = {}

def _save_hist():
    try:
        _J.dump(_YT_HIST, open(_HIST_F, "w"))
    except Exception:
        pass

def _save_lyr():
    try:
        if len(_LYR_CACHE) > 500:
            for k in list(_LYR_CACHE.keys())[:100]:
                _LYR_CACHE.pop(k, None)
        _J.dump(_LYR_CACHE, open(_LYR_F, "w"))
    except Exception:
        pass

def _record_yt_play(vid, is_scrobble=False):
    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", str(vid or "")):
        return
    rec = _YT_HIST.setdefault("recent", [])
    if vid in rec:
        rec.remove(vid)
    rec.insert(0, vid)
    del rec[60:]
    cnts = _YT_HIST.setdefault("counts", {})
    cnts[vid] = int(cnts.get(vid, 0)) + 1
    if vid in _YL:
        _YL[vid]["playCount"] = str(cnts[vid])
    ap = _OS.path.join(_AUD_DIR, f"{vid}.aac")
    if _OS.path.exists(ap):
        try:
            _OS.utime(ap, None)
        except Exception:
            pass
    _save_hist()

def _trim_folder(folder, max_bytes, target_bytes):
    if not _OS.path.isdir(folder):
        return
    files = []
    total = 0
    for fn in _OS.listdir(folder):
        fp = _OS.path.join(folder, fn)
        if _OS.path.isfile(fp):
            try:
                st = _OS.stat(fp)
                files.append((st.st_mtime, st.st_size, fp))
                total += st.st_size
            except Exception:
                pass
    if total > max_bytes:
        files.sort(key=lambda x: x[0])
        for _, sz, fp in files:
            try:
                _OS.remove(fp)
                total -= sz
                if total <= target_bytes:
                    break
            except Exception:
                pass

def _cleanup_cache_loop():
    _TM.sleep(20)
    # Xoa cac thu muc cache anh cu tu v5 -> v19 de giai phong dung luong o cung
    if _OS.path.isdir("/data"):
        for dname in _OS.listdir("/data"):
            if dname.startswith("art_cache_") and dname != _OS.path.basename(_ART_DIR):
                try:
                    _SH.rmtree(_OS.path.join("/data", dname), ignore_errors=True)
                except Exception:
                    pass
    while True:
        try:
            # Gioi han cache nhac YouTube 2.0 GB (xoa bot file cu nhat xuong con 1.4 GB)
            _trim_folder(_AUD_DIR, 2000 * 1024 * 1024, 1400 * 1024 * 1024)
            # Gioi han cache anh bia 400 MB (xoa bot xuong con 280 MB)
            _trim_folder(_ART_DIR, 400 * 1024 * 1024, 280 * 1024 * 1024)
            for fn in _OS.listdir("/tmp"):
                if fn.startswith(("art_in_", "art_out_")):
                    try:
                        _OS.remove(_OS.path.join("/tmp", fn))
                    except Exception:
                        pass
        except Exception:
            pass
        _TM.sleep(1800)

_TH.Thread(target=_cleanup_cache_loop, daemon=True).start()

def _parse_lrc(lrc_txt):
    lines = []
    for raw_line in str(lrc_txt or "").splitlines():
        m = _RE.match(r"^\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\](.*)$", raw_line.strip())
        if m:
            mm, ss, ms_s, txt = int(m.group(1)), int(m.group(2)), (m.group(3) or "0"), m.group(4).strip()
            ms = int(ms_s.ljust(3, "0")[:3])
            lines.append((mm * 60000 + ss * 1000 + ms, txt))
    return lines

def _fetch_lyrics_data(vid, art, tit):
    ckey = vid if vid else _nfc(f"{art}_{tit}")
    if ckey in _LYR_CACHE:
        return _LYR_CACHE[ckey]

    c_art = _clean_artist_name(art)
    c_tit = _RE.sub(r"\(.*?\)|\[.*?\]", " ", _clean_seed(tit)).strip() or _clean_seed(tit)

    # 1. Tim loi bai hat dong bo thoi gian thuc (Synced LRC) tren LRCLIB
    if c_tit:
        q_str = f"{c_art} {c_tit}".strip()
        try:
            req = _U.Request(
                f"https://lrclib.net/api/search?q={_U.quote(q_str)}",
                headers={"User-Agent": "Mirasonic/1.3.3 (https://nhacuakhoa.online)"}
            )
            with _U.urlopen(req, timeout=5, context=_CTX) as r:
                items = _J.loads(r.read().decode("utf-8", "ignore"))
                if isinstance(items, list) and items:
                    best = None
                    for it in items:
                        if it.get("syncedLyrics") and _is_same_artist(c_art, it.get("artistName", ""), False):
                            best = it; break
                    if not best:
                        best = next((it for it in items if it.get("syncedLyrics")), items[0])
                    if best.get("syncedLyrics"):
                        lrc_lines = _parse_lrc(best["syncedLyrics"])
                        if lrc_lines:
                            plain = "\n".join(x[1] for x in lrc_lines if x[1])
                            res = {"synced": True, "lines": lrc_lines, "plain": plain}
                            _LYR_CACHE[ckey] = res; _save_lyr()
                            return res
                    if best.get("plainLyrics"):
                        p_txt = str(best["plainLyrics"]).strip()
                        l_arr = [(idx * 4000, ln.strip()) for idx, ln in enumerate(p_txt.splitlines()) if ln.strip()]
                        res = {"synced": False, "lines": l_arr, "plain": p_txt}
                        _LYR_CACHE[ckey] = res; _save_lyr()
                        return res
        except Exception:
            pass

    # 2. Tim loi bai hat chinh thuc tren YouTube Music (InnerTube MPLYt)
    if not vid and c_tit:
        s_items = _ytm_search_items(f"{c_art} {c_tit}".strip(), "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
        if s_items:
            vid = s_items[0]["id"]
    if vid:
        try:
            d_nx = _ytm_post("next", {"videoId": vid})
            mply = ""
            for b in _find_k(d_nx, "browseEndpoint"):
                bid = str(b.get("browseId") or "")
                if bid.startswith("MPLY"):
                    mply = bid; break
            if mply:
                d_br = _ytm_post("browse", {"browseId": mply})
                for sh in _find_k(d_br, "musicDescriptionShelfRenderer"):
                    runs = (sh.get("description") or {}).get("runs") or []
                    p_txt = "".join(x.get("text", "") for x in runs).strip()
                    if p_txt:
                        l_arr = [(idx * 4000, ln.strip()) for idx, ln in enumerate(p_txt.splitlines()) if ln.strip()]
                        res = {"synced": False, "lines": l_arr, "plain": p_txt}
                        _LYR_CACHE[ckey] = res; _save_lyr()
                        return res
        except Exception:
            pass

    return {"synced": False, "lines": [], "plain": ""}

def _build_lyrics_resp(qd, is_structured=False):
    rid = str(qd.get("id") or "").strip()
    art = _UD.normalize("NFC", str(qd.get("artist") or "")).strip()
    tit = _UD.normalize("NFC", str(qd.get("title") or "")).strip()
    vid = ""
    if rid:
        raw_id = _RE.sub(r"^(hdd\d*_|yt\d*_|al_|pl_)+", "", rid)
        if rid.startswith("hdd"):
            for tg, at, _ in _H_IDX:
                aid = _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(at.get("id", "")))
                if aid in (raw_id, "mf-" + raw_id):
                    tit = tit or at.get("title") or at.get("name") or ""
                    art = art or at.get("artist") or ""
                    break
        elif _RE.match(r"^[A-Za-z0-9_-]{11}$", raw_id):
            vid = raw_id
            if vid in _YL:
                tit = tit or _YL[vid].get("title", "")
                art = art or _YL[vid].get("artist", "")
            else:
                s = _ensure_vid_meta(vid)
                if s:
                    tit = tit or s.get("title", "")
                    art = art or s.get("artist", "")

    ldata = _fetch_lyrics_data(vid, art, tit)
    rt = _E.Element("subsonic-response", status="ok")
    if is_structured:
        ll = _E.SubElement(rt, "lyricsList")
        if ldata.get("lines"):
            sl = _E.SubElement(ll, "structuredLyrics", displayArtist=(art or "Mirasonic"), displayTitle=(tit or "Lyrics"), lang="vi", offset="0", synced=("true" if ldata.get("synced") else "false"))
            for st_ms, l_txt in ldata["lines"]:
                _E.SubElement(sl, "line", start=str(st_ms), value=l_txt)
    else:
        ly = _E.SubElement(rt, "lyrics", artist=(art or "Mirasonic"), title=(tit or "Lyrics"))
        if ldata.get("plain"):
            ly.text = ldata["plain"]
    return rt

@app.middleware("http")
async def _k10_mw(req, call_next):
    if req.method == "OPTIONS":
        return await call_next(req)
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"):
        return await call_next(req)
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    if req.method == "POST":
        bf = await req.body()
        if bf:
            try:
                qi.extend([(str(k), str(v)) for k, v in _J.loads(bf).items()] if bf.strip().startswith(b"{") else _pq(bf.decode("utf-8", "ignore"), keep_blank_values=True))
            except Exception:
                pass
        async def _rc():
            return {"type": "http.request", "body": bf, "more_body": False}
        req._receive = _rc
    qd = dict(qi); fv = qd.get("f", "").lower()
    js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    if not _check_auth(qd):
        return await call_next(req)
    lp = _A.get_running_loop()

    # 1. Xu ly Loi bai hat (getLyrics & getLyricsBySongId)
    if "getlyrics" in pl:
        rt = await lp.run_in_executor(_REQ_POOL, _build_lyrics_resp, qd, ("bysongid" in pl))
        return _fmt(rt, js, cb)

    # 2. Ghi nhan lich su nghe nhac (scrobble & stream)
    if "/scrobble" in pl:
        sid = str(qd.get("id") or "").strip()
        if sid.startswith("hdd"):
            await lp.run_in_executor(_REQ_POOL, _hdd_xml, p, qi)
        else:
            m = _RE.search(r"([A-Za-z0-9_-]{11})$", sid)
            if m:
                _record_yt_play(m.group(1), True)
        return _fmt(_E.Element("subsonic-response", status="ok"), js, cb)

    if "/stream" in pl:
        sid = str(qd.get("id") or "").strip()
        if not sid.startswith("hdd"):
            m = _RE.search(r"([A-Za-z0-9_-]{11})$", sid)
            if m:
                _record_yt_play(m.group(1), False)
        return await call_next(req)

    # 3. Dong bo lich su Recently Played & Most Played cua YouTube ra Trang chu Wavio (Tron 50-50 voi HDD)
    if "getalbumlist" in pl:
        lt = qd.get("type", "").lower()
        off = int(qd.get("offset") or 0)
        if off == 0 and lt in ("recent", "frequent"):
            hrt = await lp.run_in_executor(_REQ_POOL, _hdd_xml, p, qi)
            mrt = _E.Element("subsonic-response", status="ok")
            mc = _E.SubElement(mrt, "albumList2" if "2" in pl else "albumList")
            h_als = list(hrt[0]) if (hrt is not None and len(hrt) > 0) else []
            seen_h = {x.attrib.get("id") for x in h_als}
            h_idx_als = [dict(at) for tg, at, _ in _H_IDX if tg == "album" and at.get("id") not in seen_h]
            if h_idx_als:
                _RND.shuffle(h_idx_als)
                for at in h_idx_als[:max(0, 10 - len(h_als))]:
                    h_als.append(_E.Element("album", **at))
            if not _YL:
                await lp.run_in_executor(_REQ_POOL, _yt_search, "Th\u00f9y Dung L\u1ec7 Quy\u00ean B\u1eb1ng Ki\u1ec1u Bolero")

            yt_sl, seen_y = [], set()
            if lt == "recent":
                for vid in _YT_HIST.get("recent", []):
                    if vid in _YL and vid not in seen_y:
                        seen_y.add(vid); yt_sl.append(_YL[vid])
            else:
                top_v = sorted(_YT_HIST.get("counts", {}).items(), key=lambda x: int(x[1]), reverse=True)
                for vid, _ in top_v:
                    if vid in _YL and vid not in seen_y:
                        seen_y.add(vid); yt_sl.append(_YL[vid])

            for s in _YL.values():
                if len(yt_sl) >= 10:
                    break
                if s["id"] not in seen_y and not str(s["id"]).startswith("loc_"):
                    seen_y.add(s["id"]); yt_sl.append(s)

            y_als = [_E.Element("album", id="al_"+s["id"], parent=s["artistId"], isDir="true", name=s["album"], title=s["album"], album=s["album"], artist=s["artist"], artistId=s["artistId"], coverArt=s["id"], songCount="1", duration=s["duration"], playCount=str(_YT_HIST.get("counts",{}).get(s["id"], 1)), created=s["created"], year="2026", genre=s.get("genre","YouTube Music")) for s in yt_sl[:10]]
            for i in range(max(len(h_als), len(y_als))):
                if i < len(h_als): mc.append(h_als[i])
                if i < len(y_als): mc.append(y_als[i])
            return _fmt(mrt, js, cb)

    return await call_next(req)




# --- K11: V1.4.1 PURE 600x600 ULTRA-HD ARTWORK & INSTANT UNIFIED COVER-ID ---
_ART_DIR = "/data/art_cache_v27" if _OS.path.isdir("/data") else "/tmp/art_cache_v27"
_OS.makedirs(_ART_DIR, exist_ok=True)
_ART_RAM.clear()
_ART_LOCKS = {}
_ART_LOCKS_GUARD = _TH.Lock()
_DL_POOL = _CF.ThreadPoolExecutor(max_workers=16)

def _get_lock(ckey):
    with _ART_LOCKS_GUARD:
        if ckey not in _ART_LOCKS:
            _ART_LOCKS[ckey] = _TH.Lock()
        return _ART_LOCKS[ckey]

def _fix_url(u):
    u = str(u or "").strip()
    if u.startswith("//"):
        u = "https:" + u
    if "yt3.ggpht.com" in u or "googleusercontent.com" in u:
        u = _RE.sub(r"=s\d+[^/]*$", "=s600-c-k-c0x00ffffff-no-rj", u)
        u = _RE.sub(r"=w\d+-h\d+[^/]*$", "=w600-h600-l95-rj", u)
    return u

def _dl_fast(url, min_sz=400, timeout=2.0):
    try:
        req = _U.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with _U.urlopen(req, timeout=timeout, context=_CTX) as r:
            d = r.read()
            if r.status == 200 and len(d) >= min_sz and not d.lstrip().startswith(b"<"):
                return d
    except Exception:
        pass
    return None

def _crop_yt_hd(d, mode="square", px=600):
    if not d or len(d) < 300:
        return None
    # Neu anh da la JPEG vuong tu HDD hoac Google (mode square, px=600) -> Giu nguyen goc sac net 100%, khong nen lai!
    if mode == "square" and px == 600 and d.startswith(b"\xff\xd8"):
        return d
    tid = f"{_TH.get_ident()}_{_RND.randint(1000,9999)}"
    fin = f"/tmp/art_in_{tid}.img"
    fout = f"/tmp/art_out_{tid}.jpg"
    try:
        open(fin, "wb").write(d)
        if mode == "maxres":
            w_sc = int(px * 16 / 9) + 2
            vf = f"scale={w_sc}:{px}:force_original_aspect_ratio=increase,crop={px}:{px}"
        elif mode == "hq43":
            w_sc = int(px * 16 / 9) + 2
            h_sc = int(px * 4 / 3) + 2
            vf = f"scale={w_sc}:{h_sc},crop={px}:{px}"
        else:
            vf = f"scale={px}:{px}:force_original_aspect_ratio=increase,crop={px}:{px}"
        p = _SP.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", fin,
            "-frames:v", "1", "-vf", vf,
            "-pix_fmt", "yuvj420p", "-strict", "-2", "-q:v", "1", fout
        ], stdout=_SP.PIPE, stderr=_SP.PIPE, timeout=4)
        if p.returncode == 0 and _OS.path.exists(fout) and _OS.path.getsize(fout) > 300:
            return open(fout, "rb").read()
    except Exception:
        pass
    finally:
        for fp in (fin, fout):
            try:
                if _OS.path.exists(fp): _OS.remove(fp)
            except Exception:
                pass
    return d if d.startswith(b"\xff\xd8") else None

def _fetch_yt_hd_vid(vid):
    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", str(vid or "")):
        return None
    if vid in _YTM_THUMB:
        tu = _RE.sub(r"=w\d+-h\d+[^/]*$", "=w600-h600-l95-rj", _YTM_THUMB[vid])
        d = _dl_fast(tu, 400, 2.0)
        if d:
            return _crop_yt_hd(d, "square", 600) or d

    f_max = _DL_POOL.submit(_dl_fast, f"https://i.ytimg.com/vi/{vid}/maxresdefault.jpg", 2000, 0.9)
    f_hq  = _DL_POOL.submit(_dl_fast, f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg", 700, 1.5)

    try:
        d_max = f_max.result(timeout=1.0)
        if d_max:
            jpg = _crop_yt_hd(d_max, "maxres", 600)
            if jpg:
                return jpg
    except Exception:
        pass

    try:
        d_hq = f_hq.result(timeout=1.6)
        if d_hq:
            jpg = _crop_yt_hd(d_hq, "hq43", 600)
            if jpg:
                return jpg
    except Exception:
        pass

    d_mq = _dl_fast(f"https://i.ytimg.com/vi/{vid}/mqdefault.jpg", 400, 1.5)
    if d_mq:
        return _crop_yt_hd(d_mq, "maxres", 600) or d_mq
    return None

def _get_art_600(cid):
    if not cid:
        return None
    s = str(cid or "").strip()
    is_hdd = bool(_RE.match(r"^hdd\d*_", s))
    clean_s = _RE.sub(r"^(hdd\d*_|yt\d*_)+", "", s)
    if clean_s.startswith("al_all_"):
        clean_s = clean_s[7:]

    # 1. Anh dai dien Artist / Kenh YouTube
    if _RE.match(r"^ar_[0-9a-f]{10}$", clean_s) and not is_hdd:
        ckey = "ar_" + clean_s
        if ckey in _ART_RAM: return _ART_RAM[ckey]
        with _get_lock(ckey):
            if ckey in _ART_RAM: return _ART_RAM[ckey]
            cf = _OS.path.join(_ART_DIR, _H.md5(ckey.encode()).hexdigest() + ".jpg")
            if _OS.path.exists(cf) and _OS.path.getsize(cf) > 400:
                d = open(cf, "rb").read()
                _ART_RAM[ckey] = d; return d
            if clean_s not in _ARTIST_THUMB:
                aname = _resolve_artist_name(clean_s)
                if aname:
                    _yt_web_search(aname, "")
                    if clean_s not in _ARTIST_THUMB:
                        _ytm_search_artists_and_pls(aname)
            tu = _ARTIST_THUMB.get(clean_s, "")
            if tu:
                d = _dl_fast(_fix_url(tu), 400, 2.5)
                if d:
                    jpg = _crop_yt_hd(d, "square", 600) or d
                    open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg

    # 2. Anh bia Danh sach phat (Playlist)
    if clean_s.startswith("pl_") and len(clean_s) > 12 and not is_hdd:
        raw_pid = clean_s[3:]
        ckey = "pl_" + raw_pid
        if ckey in _ART_RAM: return _ART_RAM[ckey]
        with _get_lock(ckey):
            if ckey in _ART_RAM: return _ART_RAM[ckey]
            cf = _OS.path.join(_ART_DIR, _H.md5(ckey.encode()).hexdigest() + ".jpg")
            if _OS.path.exists(cf) and _OS.path.getsize(cf) > 400:
                d = open(cf, "rb").read()
                _ART_RAM[ckey] = d; return d
            tu = _PL_THUMB.get(raw_pid, "")
            if tu:
                m_vi = _RE.search(r"/vi/([A-Za-z0-9_-]{11})/", tu)
                if m_vi:
                    jpg = _fetch_yt_hd_vid(m_vi.group(1))
                    if jpg:
                        open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
                clean_tu = tu.split("?")[0] if "ytimg.com" in tu else _fix_url(tu)
                d = _dl_fast(clean_tu, 400, 2.5)
                if d:
                    jpg = _crop_yt_hd(d, "hq43" if "hqdefault" in clean_tu else "square", 600) or d
                    open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
            tr_list = _PL_TRACKS_CACHE.get(raw_pid) or _yt_playlist_tracks(raw_pid)
            if tr_list and tr_list[0].get("id"):
                clean_s = tr_list[0]["id"]

    # 3. Anh bia Bai hat / Video / Album (Cat bo tien to al_ neu co de dong nhat 100% ma anh khi Next bai)
    while clean_s.startswith("al_") and len(clean_s) >= 14:
        clean_s = clean_s[3:]
    raw_id = clean_s
    kind = "hdd" if is_hdd else ("yt" if (s.startswith("yt") or _RE.match(r"^[A-Za-z0-9_-]{11}$", raw_id)) else "hdd")
    k_id = (_ART_MAP.get(raw_id, "") or raw_id) if kind == "hdd" else raw_id
    ckey = f"{kind}_{k_id}"
    if ckey in _ART_RAM: return _ART_RAM[ckey]

    with _get_lock(ckey):
        if ckey in _ART_RAM: return _ART_RAM[ckey]
        cf = _OS.path.join(_ART_DIR, _H.md5(ckey.encode()).hexdigest() + ".jpg")
        if _OS.path.exists(cf) and _OS.path.getsize(cf) > 400:
            d = open(cf, "rb").read()
            if len(_ART_RAM) < 1500: _ART_RAM[ckey] = d
            return d

        if kind == "hdd" and _HDD:
            alid = _ART_MAP.get(raw_id, "")
            cands = []
            for x in ([raw_id, "mf-"+raw_id, "al-"+alid, alid, "al-"+raw_id, raw_id[3:] if raw_id.startswith(("al-","mf-")) else ""] if alid else [raw_id, "mf-"+raw_id, "al-"+raw_id, raw_id[3:] if raw_id.startswith(("al-","mf-")) else ""]):
                if x and x not in cands: cands.append(x)
            with _ART_SEM:
                for cand in cands:
                    try:
                        cq = [x for x in _hdd_q([("id", cand), ("size", "600")]) if x[0] != "f"]
                        with _U.urlopen(_U.Request(f"{_HDD}/rest/getCoverArt.view?{_ue(cq)}", headers={"User-Agent":"Resonus"}), timeout=4, context=_CTX) as r:
                            d = r.read()
                            if r.status == 200 and len(d) > 400 and not d.lstrip().startswith(b"<"):
                                jpg = _crop_yt_hd(d, "square", 600) or d
                                open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
                    except Exception:
                        pass
            qt = _HDD_META.get(raw_id) or _HDD_META.get(k_id)
            if qt:
                s_items = _ytm_search_items(qt, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
                if s_items: raw_id = s_items[0]["id"]

        m = _RE.search(r"([A-Za-z0-9_-]{11})$", raw_id)
        if m:
            jpg = _fetch_yt_hd_vid(m.group(1))
            if jpg:
                open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
    return None

def _get_art_bytes(cid, req_size=0):
    d600 = _get_art_600(cid)
    if not d600:
        return None
    # Chi thu nho neu trinh phat CHU DONG yeu cau ?size=... nho hon 400, con lai LUON tra 600x600 sac net!
    if 0 < req_size <= 400:
        px = max(90, min(req_size, 300))
        tkey = f"th{px}_" + _RE.sub(r"^(hdd\d*_|yt\d*_|al_)+", "", str(cid or "").strip())
        if tkey in _ART_RAM:
            return _ART_RAM[tkey]
        d_th = _crop_yt_hd(d600, "square", px) or d600
        _ART_RAM[tkey] = d_th
        return d_th
    return d600

def _prewarm_list(ids):
    # Chi nap nhe nhang 8 bai dau tien de CPU mini PC luon ranh roi phan hoi tuc thi khi chuyen bai
    for cid in ids[:8]:
        try:
            _get_art_600(cid)
        except Exception:
            pass

def _fmt(rt, js, cb=None):
    _cln(rt)
    warm = []
    for x in rt.iter():
        a = x.attrib
        ca = a.get("coverArt")
        if ca:
            raw_ca = _RE.sub(r"^(hdd\d*_|yt\d*_)+", "", str(ca))
            while raw_ca.startswith("al_") and len(raw_ca) >= 14:
                raw_ca = raw_ca[3:]
            if str(ca).startswith("hdd") or str(a.get("id","")).startswith("hdd_"):
                a["coverArt"] = "hdd27_" + raw_ca
            else:
                a["coverArt"] = "yt27_" + raw_ca
            warm.append(a["coverArt"])
        if x.tag in ("song","child","entry") and a.get("isDir") != "true" and not str(a.get("id","")).startswith("hdd_"):
            a.setdefault("bitRate", "256")
            a.setdefault("suffix", "aac")
            a.setdefault("contentType", "audio/aac")
            a.setdefault("samplingRate", "44100")
            a.setdefault("bitDepth", "16")
            a.setdefault("channelCount", "2")
            a.setdefault("type", "music")
    if warm:
        _ART_POOL.submit(_prewarm_list, list(dict.fromkeys(warm)))
    rt.attrib.update({"status":rt.attrib.get("status","ok"),"version":"1.16.1","type":"subsonic","serverVersion":"1.16.1"})
    if js:
        b = _J.dumps({"subsonic-response": _x2d(rt, 0)})
        return _R(content=f"{cb}({b});" if cb else b, media_type="application/json; charset=utf-8", headers=_CORS)
    rt.set("xmlns", "http://subsonic.org/restapi")
    return _R(content=b'<?xml version="1.0" encoding="UTF-8"?>\n' + _E.tostring(rt, encoding="utf-8"), media_type="application/xml; charset=utf-8", headers=_CORS)

@app.middleware("http")
async def _k11_mw(req, call_next):
    return await call_next(req)
async def _k11_mw_disabled(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"):
        return await call_next(req)
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi)
    lp = _A.get_running_loop()

    if "/getcoverart" in pl:
        cid = str(qd.get("id") or "").strip()
        sz_s = str(qd.get("size") or "").strip()
        req_sz = int(sz_s) if sz_s.isdigit() else 0
        d = await lp.run_in_executor(_ART_POOL, _get_art_bytes, cid, req_sz) if cid else None
        if d:
            return _R(content=d, media_type="image/jpeg", headers={**_CORS, "Content-Length": str(len(d)), "Cache-Control": "public, max-age=604800"})
        return _R(content=_PNG_1X1, media_type="image/png", headers={**_CORS, "Content-Length": str(len(_PNG_1X1))})

    if "/stream" in pl or "/download" in pl or "/getsong" in pl:
        sid = str(qd.get("id") or "").strip()
        if sid:
            try:
                await _A.wait_for(lp.run_in_executor(_ART_POOL, _get_art_600, sid), timeout=2.0)
            except Exception:
                pass
    return await call_next(req)

_SCACHE.clear()

# --- K12: V1.6.0 TRUE 256KBPS M4A (OPUS 251 MASTER -> 256K AAC) + AUTO MP3 CAST ---
_M4A_256_JOBS = {}
_MP3_JOBS = {}
_YT_DIRECT_URL = {}

def _is_cast_or_dlna_client(req, qd):
    fmt_q = str(qd.get("format") or "").strip().lower()
    if fmt_q in ("mp3", "mpeg", "audio/mpeg"):
        return True
    if fmt_q in ("m4a", "aac", "mp4", "raw"):
        return False

    hdr_keys = {k.lower() for k in req.headers.keys()}
    if any(k in hdr_keys for k in ("getcontentfeatures.dlna.org", "transfermode.dlna.org", "getmediainfo.sec", "cast-device-capabilities", "icy-metadata")):
        return True

    ua = req.headers.get("user-agent", "").lower()
    cast_kw = (
        "upnp", "dlna", "edifier", "wiimu", "linkplay", "sonos", "heos",
        "render", "avtransport", "mediaplayer", "gstreamer", "lavf", "ffmpeg",
        "mpg123", "vlc", "mpd", "crkey", "chromecast", "cast", "smarttv",
        "web0s", "tizen", "bravia", "xbox", "playstation", "bubbleupnp"
    )
    if any(k in ua for k in cast_kw):
        return True

    app_kw = (
        "symfonium", "yuzic", "wavio", "ultrasonic", "substreamer", "tempo", "tempus",
        "amperfy", "play:sub", "dsub", "resonus", "musly", "substars",
        "exoplayer", "media3", "androidx.media", "dalvik", "dart", "okhttp",
        "cfnetwork", "applecoremedia", "mozilla"
    )
    if any(k in ua for k in app_kw):
        return False
    return True

# Khai bao chuan M4A 256kbps (32.000 bytes/giay) khop 100% giua Metadata va Ruot file de Wavio luon hien ORIGINAL!
for _vid_k, _s_obj in list(_YL.items()):
    if isinstance(_s_obj, dict) and not str(_vid_k).startswith("hdd"):
        _s_obj["suffix"] = "m4a"
        _s_obj["contentType"] = "audio/mp4"
        _s_obj["bitRate"] = "256"
        _s_obj.pop("transcodedSuffix", None)
        _s_obj.pop("transcodedContentType", None)
        _d_s = int(_s_obj.get("duration") or 240) if str(_s_obj.get("duration","")).isdigit() else 240
        _m4p = _OS.path.join(_AUD_DIR, f"{_vid_k}_256.m4a")
        _s_obj["size"] = str(_OS.path.getsize(_m4p)) if (_OS.path.exists(_m4p) and _OS.path.getsize(_m4p) > 65536) else str(_d_s * 32000)
        if "path" in _s_obj:
            _s_obj["path"] = _RE.sub(r"\.(aac|mp3|m4a)$", ".m4a", str(_s_obj["path"]))
try:
    _save_meta()
except Exception:
    pass

_orig_make_song_k11 = _make_song
def _make_song(vid, tit, art, alb="", dur="240", is_vid=False, thumb_url=""):
    s = _orig_make_song_k11(vid, tit, art, alb, dur, is_vid, thumb_url)
    if s:
        d_int = int(s.get("duration") or 240) if str(s.get("duration","")).isdigit() else 240
        mp = _OS.path.join(_AUD_DIR, f"{vid}_256.m4a")
        f_sz = str(_OS.path.getsize(mp)) if (_OS.path.exists(mp) and _OS.path.getsize(mp) > 65536) else str(d_int * 32000)
        s["suffix"] = "m4a"
        s["contentType"] = "audio/mp4"
        s["bitRate"] = "256"
        s.pop("transcodedSuffix", None)
        s.pop("transcodedContentType", None)
        s["size"] = f_sz
        s["path"] = f"{s.get('artist','YouTube')}/{s.get('album',tit)}/{tit}.m4a"
        _YL[vid] = s
    return s

_orig_fmt_k11 = _fmt
def _fmt(rt, js, cb=None):
    for x in rt.iter():
        a = x.attrib
        if x.tag in ("song", "child", "entry") and a.get("isDir") != "true" and not str(a.get("id", "")).startswith("hdd"):
            a["suffix"] = "m4a"
            a["contentType"] = "audio/mp4"
            a["bitRate"] = "256"
            a.pop("transcodedSuffix", None)
            a.pop("transcodedContentType", None)
            d_v = int(a.get("duration") or 240) if str(a.get("duration", "")).isdigit() else 240
            vid_c = _RE.sub(r"^(yt\d*_|al_)+", "", str(a.get("id") or ""))
            mp = _OS.path.join(_AUD_DIR, f"{vid_c}_256.m4a")
            if _OS.path.exists(mp) and _OS.path.getsize(mp) > 65536:
                a["size"] = str(_OS.path.getsize(mp))
            else:
                a["size"] = str(max(d_v * 32000, 128000))
            if "path" in a:
                a["path"] = _RE.sub(r"\.(aac|mp3|m4a)$", ".m4a", str(a["path"]))
    return _orig_fmt_k11(rt, js, cb)

def _get_direct_yt_url(vid, uname=""):
    su = _k32_norm_u(uname)
    ck_key = f"{su or '_anon'}|{vid}"
    now = _TM.time()
    if ck_key in _YT_DIRECT_URL and _YT_DIRECT_URL[ck_key][1] > now:
        return _YT_DIRECT_URL[ck_key][0]
    use_ck = _k32_should_use_ck(su)
    ck_p = _k32_ck_path(su) if use_ck else ""
    attempts = [ck_p, ""] if ck_p else [""]
    for cp in attempts:
        try:
            c = ["yt-dlp", "--no-playlist", "--no-warnings", "-q", "--no-check-certificate", "--force-ipv4", "--js-runtimes", "deno"]
            if cp:
                c.extend(["--cookies", cp, "--extractor-args", "youtube:player_client=web_music,web"])
            c.extend(["-f", "141/774/251/140/bestaudio/best", "-g", f"https://{'music' if cp else 'www'}.youtube.com/watch?v={vid}"])
            u = _SP.check_output(c, timeout=25).decode("utf-8", "ignore").strip().splitlines()[0]
            if u.startswith("http"):
                _YT_DIRECT_URL[ck_key] = (u, now + 10800)
                return u
        except Exception:
            if cp:
                _k32_set_st(su, "expired", "Loi lay link tua - da tu lui ve Anonymous")
    return ""

# --- ENGINE 1: TRUE 256KBPS FRAGMENTED M4A (OPUS 251 -> 256K AAC + SIDX SEEK BAR) ---
def _ens_m4a_256(vid):
    mp = _OS.path.join(_AUD_DIR, f"{vid}_256.m4a")
    dur_raw = (_YL.get(vid) or {}).get("duration")
    dur_v = int(dur_raw) if str(dur_raw or "").isdigit() and int(dur_raw) > 0 else 240
    est_sz = max(dur_v * 32000, 128000)

    if _OS.path.exists(mp) and _OS.path.getsize(mp) > 65536 and (vid not in _M4A_256_JOBS or _M4A_256_JOBS[vid]["d"]):
        real_sz = _OS.path.getsize(mp)
        if vid in _YL:
            _YL[vid]["size"] = str(real_sz)
        return {"p": mp, "d": True, "total_sz": real_sz}

    if vid in _M4A_256_JOBS and not _M4A_256_JOBS[vid]["d"]:
        return _M4A_256_JOBS[vid]

    j = {"p": mp, "d": False, "total_sz": est_sz}
    _M4A_256_JOBS[vid] = j

    _req_u = _k32_cur_user()
    def _run():
        try:
            _ck_p = None
            for _att in range(2):
                if _ck_p:
                    _k32_set_st(_req_u, "expired", "Cookie loi khi tai nhac - da tu lui ve Anonymous")
                try:
                    if _OS.path.exists(mp):
                        _OS.remove(mp)
                except Exception:
                    pass
                _ck_p = _k32_ck_path(_req_u) if (_att == 0 and _k32_should_use_ck(_req_u)) else ""
                c1 = [
                    "yt-dlp", "--no-playlist", "--no-warnings", "-q",
                    "--no-check-certificate", "--force-ipv4",
                    "--concurrent-fragments", "4",
                    "--socket-timeout", "12", "--retries", "3", "--fragment-retries", "3",
                    "--js-runtimes", "deno", *(["--cookies", _ck_p, "--extractor-args", "youtube:player_client=web_music,web"] if _ck_p else []),
                    "-f", "141/140/bestaudio[ext=m4a]",
                    "-o", "-", f"https://{'music' if _ck_p else 'www'}.youtube.com/watch?v={vid}",
                ]
                c2 = [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-probesize", "64k", "-analyzeduration", "500000",
                    "-i", "pipe:0", "-vn", "-c:a", "copy",
                    "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                    "-flush_packets", "1", "-f", "ipod", mp,
                ]
                ok_rc = False
                for _mode in ("copy", "aac"):
                    _c1 = c1 if _mode == "copy" else [
                        "141/774/251/140/bestaudio/best" if _x == "141/140/bestaudio[ext=m4a]" else _x
                        for _x in c1
                    ]
                    _c2 = c2 if _mode == "copy" else (
                        c2[:c2.index("-c:a")] + ["-threads", "2", "-ac", "2", "-ar", "44100", "-c:a", "aac", "-b:a", "256k"] + c2[c2.index("-c:a") + 2:]
                    )
                    p1 = None
                    p2 = None
                    stalled = False
                    try:
                        p1 = _SP.Popen(_c1, stdout=_SP.PIPE, stderr=_SP.DEVNULL)
                        p2 = _SP.Popen(_c2, stdin=p1.stdout, stdout=_SP.DEVNULL, stderr=_SP.DEVNULL)
                        p1.stdout.close()
                        t_start = _TM.time()
                        last_grow = t_start
                        last_sz = 0
                        while p2.poll() is None:
                            _TM.sleep(0.1)
                            now = _TM.time()
                            cur_sz = _OS.path.getsize(mp) if _OS.path.exists(mp) else 0
                            if cur_sz > last_sz:
                                last_sz = cur_sz
                                last_grow = now
                            elif (now - last_grow) > 25 or (now - t_start) > 600:
                                stalled = True
                                break
                    finally:
                        for _pr in (p1, p2):
                            if _pr is not None:
                                try:
                                    if _pr.poll() is None:
                                        _pr.kill()
                                    _pr.wait(timeout=2)
                                except Exception:
                                    pass
                    ok_rc = (not stalled) and (p2 is not None and p2.returncode == 0)
                    if ok_rc and _OS.path.exists(mp) and _OS.path.getsize(mp) > 65536:
                        break
                    try:
                        if _OS.path.exists(mp):
                            _OS.remove(mp)
                    except Exception:
                        pass
                    if _mode == "copy":
                        print(f"[M4A] copy failed for {vid}, fallback to aac 256k", flush=True)
                if ok_rc and _OS.path.exists(mp) and _OS.path.getsize(mp) > 65536:
                    if _ck_p and (_K32_STATE.get(_req_u) or {}).get("st") not in ("premium", "ok"):
                        _k32_set_st(_req_u, "ok", "Dang hoat dong qua cookie Google")
                    j["total_sz"] = _OS.path.getsize(mp)
                    if vid in _YL:
                        _YL[vid]["size"] = str(j["total_sz"])
                    break
                try:
                    if _OS.path.exists(mp):
                        _OS.remove(mp)
                except Exception:
                    pass
                _TM.sleep(0.5)
        except Exception as _e:
            print(f"[M4A-ERR] {vid}: {_e}", flush=True)
        finally:
            j["d"] = True
            if not (_OS.path.exists(mp) and _OS.path.getsize(mp) > 65536):
                _M4A_256_JOBS.pop(vid, None)

    _TH.Thread(target=_run, daemon=True).start()
    return j

# --- ENGINE 2: MP3 CBR 256KBPS KHI CAST RA LOA EDIFIER MS50A / TV DLNA ---
def _ens_mp3_cast(vid):
    mp = _OS.path.join(_AUD_DIR, f"{vid}.mp3")
    m4p = _OS.path.join(_AUD_DIR, f"{vid}_256.m4a")
    dur_v = int((_YL.get(vid) or {}).get("duration") or 240) if str((_YL.get(vid) or {}).get("duration","")).isdigit() else 240
    est_sz = max(dur_v * 32000, 128000)

    if _OS.path.exists(mp) and _OS.path.getsize(mp) > 65536 and (vid not in _MP3_JOBS or _MP3_JOBS[vid]["d"]):
        return {"p": mp, "d": True, "total_sz": _OS.path.getsize(mp)}

    if vid in _MP3_JOBS and not _MP3_JOBS[vid]["d"]:
        return _MP3_JOBS[vid]

    j = {"p": mp, "d": False, "total_sz": est_sz}
    _MP3_JOBS[vid] = j

    def _run():
        try:
            if _OS.path.exists(m4p) and _OS.path.getsize(m4p) > 65536 and (vid not in _M4A_256_JOBS or _M4A_256_JOBS[vid]["d"]):
                c_loc = [
                    "ffmpeg", "-y", "-loglevel", "error", "-threads", "2",
                    "-i", m4p, "-vn", "-ac", "2", "-ar", "44100",
                    "-c:a", "libmp3lame", "-b:a", "256k",
                    "-write_xing", "0", "-id3v2_version", "0", "-f", "mp3", mp
                ]
                _SP.run(c_loc, stdout=_SP.DEVNULL, stderr=_SP.DEVNULL, timeout=600)
            else:
                c1 = ["yt-dlp", "--no-playlist", "--no-warnings", "-q", "--no-check-certificate", "--concurrent-fragments", "4", "-f", "141/774/251/140/bestaudio/best", "-o", "-", f"https://www.youtube.com/watch?v={vid}"]
                c2 = [
                    "ffmpeg", "-y", "-loglevel", "error", "-threads", "2",
                    "-i", "pipe:0", "-vn", "-ac", "2", "-ar", "44100",
                    "-c:a", "libmp3lame", "-b:a", "256k",
                    "-write_xing", "0", "-id3v2_version", "0", "-f", "mp3", mp
                ]
                p1 = _SP.Popen(c1, stdout=_SP.PIPE, stderr=_SP.DEVNULL)
                p2 = _SP.Popen(c2, stdin=p1.stdout, stdout=_SP.DEVNULL, stderr=_SP.DEVNULL)
                p1.stdout.close()
                p2.communicate(timeout=3600)
            if _OS.path.exists(mp) and _OS.path.getsize(mp) > 65536:
                j["total_sz"] = _OS.path.getsize(mp)
        except Exception:
            pass
        finally:
            j["d"] = True

    _TH.Thread(target=_run, daemon=True).start()
    return j

@app.middleware("http")
async def _k12_seek_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/") or ("/stream" not in pl and "/download" not in pl):
        return await call_next(req)

    _load_addon_opts()
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi)
    sid = str(qd.get("id") or "").strip()
    if not sid or sid.startswith("hdd"):
        return await call_next(req)

    clean_id = _RE.sub(r"^(hdd\d*_|yt\d*_|al_)+", "", sid)
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", clean_id)
    if not m:
        return await call_next(req)

    vid = m.group(1)
    lp = _A.get_running_loop()
    None if ((not (req.headers.get("range") or req.headers.get("Range"))) or str(req.headers.get("range") or req.headers.get("Range")).startswith("bytes=0-")) else None

    t_off = 0
    for tk in ("timeOffset", "timeoffset", "offset"):
        if str(qd.get(tk, "")).isdigit() and int(qd[tk]) > 0:
            t_off = int(qd[tk])
            break

    rng = req.headers.get("range") or req.headers.get("Range") or ""
    st_b = 0
    end_b = None
    has_range = False
    if rng.startswith("bytes="):
        has_range = True
        try:
            sp = rng[6:].split("-", 1)
            st_b = int(sp[0].strip()) if sp[0].strip().isdigit() else 0
            if len(sp) > 1 and sp[1].strip().isdigit():
                end_b = int(sp[1].strip())
        except Exception:
            st_b = 0

    if t_off > 0 and st_b == 0:
        st_b = t_off * 32000
        has_range = True

    is_cast = _is_cast_or_dlna_client(req, qd)
    j = _ens_mp3_cast(vid) if is_cast else _ens_m4a_256(vid)
    m_type = "audio/mpeg" if is_cast else "audio/mp4"
    f_fmt = "mp3" if is_cast else "ipod"
    f_codec = "libmp3lame" if is_cast else "aac"

    # Progressive fast-start: stream immediately once 24KB of fragmented M4A/MP3 is ready!
    for _ in range(500):
        if (_OS.path.exists(j["p"]) and _OS.path.getsize(j["p"]) >= 24576) or j["d"]:
            break
        await _A.sleep(0.05)
    cur_sz = _OS.path.getsize(j["p"]) if _OS.path.exists(j["p"]) else 0
    if j["d"] and cur_sz < 1024:
        print(f"[STREAM-503] vid={vid} cast={is_cast} fmt={qd.get('format')} ua={req.headers.get('user-agent','')[:40]} sz={cur_sz}", flush=True)
        return _R(content=b"", status_code=503, headers=_CORS)
    if st_b > 0 and not j["d"] and cur_sz < st_b + 65536:
        for _ in range(45):
            cur_sz = _OS.path.getsize(j["p"]) if _OS.path.exists(j["p"]) else 0
            if cur_sz >= st_b + 65536 or j["d"]:
                break
            await _A.sleep(0.07)

    cur_sz = _OS.path.getsize(j["p"]) if _OS.path.exists(j["p"]) else 0
    total_sz = cur_sz if (j["d"] and cur_sz > 65536) else max(j.get("total_sz", 7680000), cur_sz + 65536)
    if st_b >= total_sz:
        st_b = max(0, total_sz - 65536)
    real_end = min(end_b, total_sz - 1) if (end_b is not None and end_b < total_sz) else (total_sz - 1)
    content_len = max(0, real_end - st_b + 1)

    hdrs = {
        **_CORS,
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_len),
        "Cache-Control": "no-cache"
    }
    if is_cast:
        hdrs["transferMode.dlna.org"] = "Streaming"
        hdrs["contentFeatures.dlna.org"] = "DLNA.ORG_PN=MP3;DLNA.ORG_OP=01;DLNA.ORG_CI=0;DLNA.ORG_FLAGS=01700000000000000000000000000000"
    if has_range:
        hdrs["Content-Range"] = f"bytes {st_b}-{real_end}/{total_sz}"
    st_code = 206 if has_range else 200

    if req.method == "HEAD":
        return _R(content=b"", status_code=st_code, media_type=m_type, headers=hdrs)

    if not j["d"]:
        hdrs.pop("Content-Length", None)
        if st_b == 0:
            hdrs.pop("Content-Range", None)
            st_code = 200
    if st_b > 0 and not j["d"] and cur_sz < st_b + 32768:
        seek_sec = t_off if t_off > 0 else (st_b / 32000.0)
        async def _ffmpeg_seek_stream(sec, max_bytes):
            sent = 0
            for _att in range(2):
                u_out = await lp.run_in_executor(_DL_POOL, _get_direct_yt_url, vid, _k32_cur_user())
                if not u_out:
                    continue
                c2 = ["ffmpeg", "-loglevel", "error"]
                if str(u_out).startswith("http"):
                    c2.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"])
                c2.extend(["-ss", f"{sec:.2f}", "-i", u_out, "-vn", "-ac", "2", "-ar", "44100", "-c:a", f_codec, "-b:a", "256k"])
                if is_cast:
                    c2.extend(["-write_xing", "0", "-id3v2_version", "0", "-f", "mp3", "pipe:1"])
                else:
                    c2.extend(["-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "ipod", "pipe:1"])
                p2 = _SP.Popen(c2, stdout=_SP.PIPE, stderr=_SP.DEVNULL)
                try:
                    while sent < max_bytes:
                        to_r = min(32768, max_bytes - sent)
                        chunk = await lp.run_in_executor(_REQ_POOL, p2.stdout.read, to_r)
                        if not chunk:
                            break
                        yield chunk
                        sent += len(chunk)
                finally:
                    try: p2.kill()
                    except Exception: pass
                if sent > 0:
                    break
                for _cn in ("_YT_DIRECT_URL", "_DIRECT_URL_CACHE", "_YT_URL_CACHE", "_URL_CACHE", "_DIRECT_CACHE"):
                    _cd = globals().get(_cn)
                    if isinstance(_cd, dict):
                        _cd.pop(vid, None)
            while sent < max_bytes:
                pad = min(32768, max_bytes - sent)
                yield b"\x00" * pad
                sent += pad
        return _SR(_ffmpeg_seek_stream(seek_sec, content_len), status_code=st_code, media_type=m_type, headers=hdrs)

    unlimited_live = (not j["d"]) and (st_b == 0) and (end_b is None)
    async def _file_stream(start_pos, max_bytes):
        sent = 0
        if _OS.path.exists(j["p"]):
            with open(j["p"], "rb") as f:
                if start_pos > 0:
                    f.seek(start_pos)
                while unlimited_live or sent < max_bytes:
                    to_read = 65536 if unlimited_live else min(65536, max_bytes - sent)
                    c = f.read(to_read)
                    if c:
                        yield c
                        sent += len(c)
                    elif j["d"]:
                        break
                    else:
                        await _A.sleep(0.03)

    return _SR(_file_stream(st_b, content_len), status_code=st_code, media_type=m_type, headers=hdrs)

_SCACHE.clear()

# --- K13: V1.4.6 ENDLESS AUTOPLAY RADIO (STRICTLY HDD->HDD & YOUTUBE->YOUTUBE) ---
_SIM_YT_CACHE = {}
_LAST_PLAY_STATE = {"kind": "yt", "id": ""}

def _get_hdd_similar_songs(seed_id, count=30):
    if not _H_IDX:
        _init_hdd()
    all_hdd = [dict(at) for tg, at, _ in _H_IDX if tg in ("song", "child", "entry") and at.get("isDir") != "true"]
    if not all_hdd:
        return []

    raw_s = _RE.sub(r"^(hdd\d*_|hdd_|al-|mf-|ar-)+", "", str(seed_id or "").strip())
    seed_song = None
    for s in all_hdd:
        sid_c = _RE.sub(r"^(hdd\d*_|hdd_|al-|mf-)+", "", str(s.get("id", "")))
        alid_c = _RE.sub(r"^(hdd\d*_|hdd_|al-|mf-)+", "", str(s.get("albumId") or s.get("parent") or ""))
        arid_c = _RE.sub(r"^(hdd\d*_|hdd_|ar-)+", "", str(s.get("artistId") or ""))
        if raw_s and raw_s in (sid_c, alid_c, arid_c):
            seed_song = s
            break

    seed_art = (seed_song.get("artist") or "") if seed_song else ""
    seed_gen = _nfc(seed_song.get("genre") or "") if seed_song else ""
    seed_sid = (seed_song.get("id") or "") if seed_song else str(seed_id or "")

    b_art, b_gen, b_rest = [], [], []
    for s in all_hdd:
        if s.get("id") == seed_sid:
            continue
        if seed_art and _is_same_artist(seed_art, s.get("artist", ""), False):
            b_art.append(s)
        elif seed_gen and _nfc(s.get("genre", "")) == seed_gen:
            b_gen.append(s)
        else:
            b_rest.append(s)

    _RND.shuffle(b_art)
    _RND.shuffle(b_gen)
    _RND.shuffle(b_rest)

    out, seen = [], {seed_sid}
    for s in (b_art + b_gen + b_rest):
        sid = s.get("id", "")
        if sid and sid not in seen:
            seen.add(sid)
            out.append(dict(s))
            if len(out) >= count:
                break
    return out

def _ytm_automix_related(vid, fallback_art=""):
    out = []
    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", str(vid or "")):
        return out
    for pl_arg in (
        {"videoId": vid, "playlistId": "RDAMVM" + vid, "isAudioOnly": True, "enablePersistentPlaylistPanel": True},
        {"videoId": vid, "isAudioOnly": True, "enablePersistentPlaylistPanel": True}
    ):
        try:
            d_nx = _ytm_post("next", pl_arg)
            for p in _find_k(d_nx, "playlistPanelVideoRenderer"):
                v_id = str(p.get("videoId") or "").strip()
                if not _RE.match(r"^[A-Za-z0-9_-]{11}$", v_id) or v_id == vid:
                    continue
                tit = _UD.normalize("NFC", "".join(r.get("text", "") for r in (p.get("title") or {}).get("runs", []))).strip()
                if not tit:
                    continue
                byl = _UD.normalize("NFC", "".join(r.get("text", "") for r in ((p.get("longBylineText") or p.get("shortBylineText") or {}).get("runs", [])))).strip()
                parts = [x.strip() for x in byl.split("\u2022") if x.strip()]
                clean_p = [x for x in parts if not _RE.match(r"^\d+:\d+", x) and not _RE.search(r"\b(views|l\u01b0\u1ee3t xem|likes)\b", x, _RE.I)]
                art = clean_p[0] if clean_p else (fallback_art or "YouTube Music")
                alb = clean_p[1] if len(clean_p) > 1 else tit
                dstr = "".join(r.get("text", "") for r in (p.get("lengthText") or {}).get("runs", [])).strip()
                turl = ""
                for ths in _find_k(p, "thumbnails"):
                    if isinstance(ths, list) and ths and isinstance(ths[-1], dict):
                        turl = _fix_url(ths[-1].get("url") or "")
                s = _make_song(v_id, tit, art, alb, _dur_sec(dstr or "240"), is_vid=False, thumb_url=turl)
                if s:
                    out.append(s)
            if len(out) >= 8:
                break
        except Exception:
            pass
    return out

def _yt_web_next_related(vid, fallback_art=""):
    out = []
    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", str(vid or "")):
        return out
    try:
        body = {
            "context": {"client": {"clientName": "WEB", "clientVersion": "2.20250101.00.00", "hl": "vi", "gl": "VN"}},
            "videoId": vid
        }
        req = _U.Request(
            "https://www.youtube.com/youtubei/v1/next?prettyPrint=false",
            data=_J.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
            method="POST"
        )
        with _U.urlopen(req, timeout=4.0, context=_CTX) as r:
            data = _J.loads(r.read().decode("utf-8", "ignore"))

        v_nodes = list(_find_k(data, "compactVideoRenderer")) + list(_find_k(data, "videoRenderer"))
        for v in v_nodes:
            v_id = str(v.get("videoId") or "").strip()
            if not _RE.match(r"^[A-Za-z0-9_-]{11}$", v_id) or v_id == vid:
                continue
            t_obj = v.get("title") or {}
            tit = _UD.normalize("NFC", t_obj.get("simpleText") or "".join(x.get("text", "") for x in t_obj.get("runs", []))).strip()
            if not tit:
                continue
            byl = v.get("longBylineText") or v.get("shortBylineText") or v.get("ownerText") or {}
            art = _UD.normalize("NFC", "".join(x.get("text", "") for x in byl.get("runs", []))).strip() or fallback_art or "YouTube"
            d_str = _extract_v_len(v)
            if not d_str:
                continue
            s = _make_song(v_id, tit, art, tit, _dur_sec(d_str), is_vid=True)
            if s:
                out.append(s)

        for lk in _find_k(data, "lockupViewModel"):
            v_id = str(lk.get("contentId") or "").strip()
            if not _RE.match(r"^[A-Za-z0-9_-]{11}$", v_id) or v_id == vid:
                continue
            md = ((lk.get("metadata") or {}).get("lockupMetadataViewModel") or {})
            tit = _UD.normalize("NFC", str((md.get("title") or {}).get("content") or "")).strip()
            if not tit:
                continue
            art = fallback_art or "YouTube"
            rows = (((md.get("metadata") or {}).get("contentMetadataViewModel") or {}).get("metadataRows") or [])
            if rows and isinstance(rows[0], dict):
                pts = rows[0].get("metadataParts") or []
                if pts and isinstance(pts[0], dict):
                    c_art = _UD.normalize("NFC", str(((pts[0].get("text") or {}).get("content")) or "")).strip()
                    if c_art:
                        art = c_art
            d_str = ""
            for bdg in _find_k(lk, "thumbnailBadgeViewModel"):
                tx = str(bdg.get("text") or "").strip()
                if _RE.match(r"^\d+:\d+(:\d+)?$", tx):
                    d_str = tx
                    break
            s = _make_song(v_id, tit, art, tit, _dur_sec(d_str or "240"), is_vid=True)
            if s:
                out.append(s)
    except Exception:
        pass
    return out

def _get_yt_similar_songs(seed_id, count=28):
    clean_s = _RE.sub(r"^(hdd\d*_|yt\d*_|al_|pl_)+", "", str(seed_id or "").strip())
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", clean_s)
    vid = m.group(1) if m else ""
    now = _TM.time()
    if vid and vid in _SIM_YT_CACHE and _SIM_YT_CACHE[vid][1] > now:
        return [dict(x) for x in _SIM_YT_CACHE[vid][0][:count]]

    s0 = (_YL.get(vid) or _ensure_vid_meta(vid)) if vid else None
    seed_art = (s0.get("artist") if s0 else "") or _resolve_artist_name(clean_s) or ""
    seed_tit = (s0.get("title") if s0 else "") or ""
    is_vid_seed = bool(s0 and s0.get("genre") == "YouTube")

    f_ytm = _DL_POOL.submit(_ytm_automix_related, vid, seed_art) if vid else None
    f_web = _DL_POOL.submit(_yt_web_next_related, vid, seed_art) if vid else None

    ytm_list, web_list = [], []
    if f_ytm:
        try: ytm_list = f_ytm.result(timeout=3.5) or []
        except Exception: pass
    if f_web:
        try: web_list = f_web.result(timeout=4.0) or []
        except Exception: pass

    combined = (web_list + ytm_list) if is_vid_seed else (ytm_list + web_list)
    out, seen = [], ({vid} if vid else set())
    for s in combined:
        if s["id"] not in seen:
            seen.add(s["id"])
            out.append(s)

    if len(out) < 12:
        q_fb = f"{_clean_artist_name(seed_art)} {seed_tit}".strip()[:45] or "Bolero Nh\u1ea1c V\u00e0ng"
        fb_items = _ytm_search_items(q_fb, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
        for s in fb_items:
            if s["id"] not in seen:
                seen.add(s["id"])
                out.append(s)

    if out:
        if vid:
            _SIM_YT_CACHE[vid] = (out, now + 1800)
        _save_meta()
    return [dict(x) for x in out[:count]]

def _build_similar_resp(qd, tag_name="similarSongs2"):
    rid = str(qd.get("id") or qd.get("artist") or "").strip()
    cnt = int(qd.get("count") or 35) if str(qd.get("count", "")).isdigit() else 35
    if not rid:
        rid = _LAST_PLAY_STATE.get("id") or ""
    is_hdd = rid.startswith("hdd") or (not rid and _LAST_PLAY_STATE.get("kind") == "hdd")
    if not is_hdd and rid:
        raw_check = _RE.sub(r"^(al-|mf-|ar-)", "", rid)
        if any(at.get("id") == rid or _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(at.get("id", ""))) == raw_check for _, at, _ in _H_IDX):
            is_hdd = True

    tracks = _get_hdd_similar_songs(rid, cnt) if is_hdd else _get_yt_similar_songs(rid, cnt)
    rt = _E.Element("subsonic-response", status="ok")
    sim_el = _E.SubElement(rt, tag_name)
    for s in tracks:
        _E.SubElement(sim_el, "song", **s)
    return rt

def _build_endless_yt_album(rid, is_dir=False):
    clean_s = _RE.sub(r"^(yt\d*_|al_)+", "", str(rid or "").strip())
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", clean_s)
    vid = m.group(1) if m else clean_s
    s0 = _YL.get(vid) or _ensure_vid_meta(vid)
    sim_tracks = _get_yt_similar_songs(vid, 25)

    tracks = []
    if s0:
        tracks.append(dict(s0))
    for s in sim_tracks:
        if s["id"] != vid:
            tracks.append(dict(s))

    rt = _E.Element("subsonic-response", status="ok")
    tg = "directory" if is_dir else "album"
    ch_tg = "child" if is_dir else "song"
    alb_name = (s0.get("album") or s0.get("title") or "YouTube Mix") if s0 else "YouTube Mix"
    art_name = (s0.get("artist") or "YouTube Music") if s0 else "YouTube Music"
    arid = (s0.get("artistId") if s0 else None) or ("ar_" + _H.md5(_nfc(art_name).encode("utf-8")).hexdigest()[:10])
    dur_all = str(sum(int(x.get("duration", 240)) for x in tracks if str(x.get("duration", "")).isdigit()) or 7200)

    al_el = _E.SubElement(
        rt, tg,
        id="al_" + vid, parent=arid, isDir="true",
        name=alb_name, title=alb_name, album=alb_name,
        artist=art_name, artistId=arid, coverArt=vid,
        songCount=str(len(tracks)), duration=dur_all,
        created="2026-01-01T00:00:00.000Z", year="2026",
        genre=(s0.get("genre", "YouTube Music") if s0 else "YouTube Music")
    )
    for idx, s in enumerate(tracks, 1):
        sc = dict(s)
        sc["track"] = str(idx)
        _E.SubElement(al_el, ch_tg, **sc)
    return rt

def _build_endless_hdd_album(p, qi, rid):
    hrt = _hdd_xml(p, qi)
    if hrt is None or len(hrt) == 0:
        return hrt
    al_el = hrt[0]
    ch_tg = "child" if "directory" in p.lower() else "song"
    orig_songs = [x for x in al_el if x.tag in ("song", "child", "entry") and x.attrib.get("isDir") != "true"]
    seen_ids = {x.attrib.get("id", "") for x in orig_songs}
    seed_id = orig_songs[0].attrib.get("id") if orig_songs else rid
    sim_hdd = _get_hdd_similar_songs(seed_id, 25)

    next_trk = len(orig_songs) + 1
    for s in sim_hdd:
        sid = s.get("id", "")
        if sid and sid not in seen_ids:
            seen_ids.add(sid)
            sc = dict(s)
            sc["track"] = str(next_trk)
            next_trk += 1
            _E.SubElement(al_el, ch_tg, **sc)
    al_el.attrib["songCount"] = str(next_trk - 1)
    return hrt

@app.middleware("http")
async def _k13_endless_mw(req, call_next):
    if req.method == "OPTIONS":
        return await call_next(req)
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"):
        return await call_next(req)

    _load_addon_opts()
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    if req.method == "POST":
        bf = await req.body()
        if bf:
            try:
                qi.extend([(str(k), str(v)) for k, v in _J.loads(bf).items()] if bf.strip().startswith(b"{") else _pq(bf.decode("utf-8", "ignore"), keep_blank_values=True))
            except Exception:
                pass
        async def _rc():
            return {"type": "http.request", "body": bf, "more_body": False}
        req._receive = _rc

    qd = dict(qi); fv = qd.get("f", "").lower()
    js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    if not _check_auth(qd):
        return await call_next(req)
    lp = _A.get_running_loop()

    # 1. Ghi nhan nguon phat (HDD vs YouTube) va nap truoc danh sach Endless Radio ngay khi bat dau hat
    if "/stream" in pl or "/download" in pl:
        sid = str(qd.get("id") or "").strip()
        if sid:
            if sid.startswith("hdd"):
                _LAST_PLAY_STATE["kind"] = "hdd"
                _LAST_PLAY_STATE["id"] = sid
            else:
                _LAST_PLAY_STATE["kind"] = "yt"
                _LAST_PLAY_STATE["id"] = sid
                _DL_POOL.submit(_get_yt_similar_songs, sid, 28)
        return await call_next(req)

    # 2. Xu ly API Endless Radio / Autoplay (getSimilarSongs & getSimilarSongs2): Tach biet tuyet doi HDD va YouTube
    if "getsimilarsongs" in pl:
        tg = "similarSongs2" if "2" in pl else "similarSongs"
        rt = await lp.run_in_executor(_REQ_POOL, _build_similar_resp, qd, tg)
        return _fmt(rt, js, cb)

    # 3. Khi nhan vao bat ky bai hat nao ngoai Home hoac Album khi Tim kiem -> Tu dong kem 25 bai tuong tu cung nguon!
    if "/getalbum" in pl or "/getmusicdirectory" in pl:
        if "getalbumlist" not in pl:
            rid = str(qd.get("id") or "").strip()
            is_dir = "directory" in pl
            if rid.startswith("hdd"):
                hrt = await lp.run_in_executor(_REQ_POOL, _build_endless_hdd_album, p, qi, rid)
                if hrt is not None:
                    return _fmt(hrt, js, cb)
            elif not rid.startswith(("pl_", "al_all_", "ar_")):
                clean_r = _RE.sub(r"^(yt\d*_|al_)+", "", rid)
                if _RE.match(r"^[A-Za-z0-9_-]{11}$", clean_r):
                    rt = await lp.run_in_executor(_REQ_POOL, _build_endless_yt_album, rid, is_dir)
                    return _fmt(rt, js, cb)

    return await call_next(req)

_SCACHE.clear()


# --- K14: V1.4.8 TRUE VIETNAMESE/INTL LANGUAGE SEPARATION & FULL HDD INDEXER ---
_HDD_SIM_CACHE = {}
_FULL_HDD_SONGS = []
_FULL_HDD_TS = 0
_FULL_HDD_LOCK = _TH.Lock()

# Chi chua cac tu thuan Viet 100% (Da loai bo hoan toan cac tu trung voi tieng Anh nhu: may, long, song, me, do, la, con, co, don, ha, tim, van, son, lan)
_STRICT_VN_WORDS = {
    "anh", "em", "yeu", "tinh", "buon", "dem", "mua", "nho", "thuong", "doi",
    "kiep", "ngheo", "xua", "chieu", "trang", "bien", "que", "huong", "nguoi",
    "xuan", "thu", "dong", "hoa", "canh", "chim", "troi", "gio", "nuoc",
    "duong", "pho", "cuoi", "dau", "khoc", "sau", "le", "loi", "viet", "voi",
    "khuc", "vang", "bolero", "lien", "tuyet", "pham", "nhac", "thanh", "bong",
    "thoi", "nua", "vung", "tau", "sai", "gon", "noi", "hue", "mien", "ngay",
    "thang", "nam", "duyen", "phan", "ngan", "cach", "biet", "ly", "hon", "au",
    "lo", "vui", "chuyen", "chung", "minh", "coi", "vong", "tay", "mat", "moi"
}

_STRICT_VN_ARTISTS = (
    "huong lan", "che linh", "tuan vu", "giao linh", "nhu quynh", "truong vu",
    "manh quynh", "phi nhung", "le quyen", "bang kieu", "thuy dung", "quang le",
    "dan nguyen", "ngoc son", "duy khanh", "thanh tuyen", "khanh ly", "tuan ngoc",
    "elvis phuong", "ngoc lan", "don ho", "minh tuyet", "cam ly", "dam vinh hung",
    "my tam", "ha anh tuan", "quang dung", "hong nhung", "thanh lam", "my linh",
    "lam anh", "luu bich", "to chan phong", "khanh ha", "phuong dung", "hoang oanh",
    "trung chinh", "manh dinh", "son tuyen", "vu khanh", "ngoc ha", "y lan",
    "quang linh", "cam van", "khac trieu", "trinh cong son", "ngo thuy mien",
    "vu thanh an", "lam phuong", "chau ky", "truc phuong", "buitruonglinh",
    "cukak", "chung thanh duy", "1 9 6 7", "1967", "den vau", "son tung",
    "ho ngoc ha", "noo phuoc thinh", "bich phuong", "binz", "soobin", "justatee",
    "phan manh quynh", "vu.", "dalab", "chillies", "ngot", " ca hoi hoang"
)

# Bo nhan dien ky tu co dau tieng Viet chinh xac (Khong bat nham dau nhay cong hay ky hieu cua nhac Anh)
_VN_CHAR_RE = _RE.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ"
    r"ÀẢÃÁẠẰẲẴẮẶẦẨẪẤẬÈẺẼÉẸỀỂỄẾỆÌỈĨÍỊÒỎÕÓỌỒỔỖỐỘỜỞỠỚỢÙỦŨÚỤỪỬỮỨỰỲỶỸÝỴ]"
)

_REMIX_RE = _RE.compile(r"\b(remix|vinahouse|nonstop|cukak|1\s*9\s*6\s*7|dj|club\s*mix|EDM|lofi)\b", _RE.I)

def _is_vn_track_strict(s):
    if not isinstance(s, dict):
        return False
    tit = _UD.normalize("NFC", str(s.get("title") or s.get("name") or ""))
    art = _UD.normalize("NFC", str(s.get("artist") or ""))
    alb = _UD.normalize("NFC", _RE.sub(r"\[HDD\]", "", str(s.get("album") or ""), flags=_RE.I))
    core_txt = f"{tit} {art} {alb}"

    # 1. Kiem tra ky tu tieng Viet co dau chinh xac
    if _VN_CHAR_RE.search(core_txt):
        return True

    # 2. Kiem tra ten Ca si Viet Nam khong dau
    low_txt = _no_acc(core_txt.lower())
    for kw in _STRICT_VN_ARTISTS:
        if kw in low_txt:
            return True

    # 3. Kiem tra tu vung Tieng Viet khong dau (Yeu cau it nhat 2 tu thuan Viet trong ten bai/album)
    words = [w for w in _RE.sub(r"[^a-z0-9\s]", " ", low_txt).split() if len(w) >= 2]
    if not words:
        return False
    vn_hits = sum(1 for w in words if w in _STRICT_VN_WORDS)
    return vn_hits >= 2

def _is_remix_track(s):
    tit = str(s.get("title") or s.get("name") or "")
    art = str(s.get("artist") or "")
    alb = str(s.get("album") or "")
    return bool(_REMIX_RE.search(f"{tit} {art} {alb}"))

def _get_all_hdd_songs():
    global _FULL_HDD_SONGS, _FULL_HDD_TS
    now = _TM.time()
    if _FULL_HDD_SONGS and (now - _FULL_HDD_TS < 1800):
        return _FULL_HDD_SONGS
    with _FULL_HDD_LOCK:
        if _FULL_HDD_SONGS and (now - _FULL_HDD_TS < 1800):
            return _FULL_HDD_SONGS
        songs_map = {}
        if not _H_IDX:
            _init_hdd()
        for tg, at, _ in _H_IDX:
            if tg in ("song", "child", "entry") and at.get("isDir") != "true":
                sid = at.get("id", "")
                if sid:
                    songs_map[sid] = dict(at)
        # Quet toan bo kho nhac Navidrome (toi da 5000 bai) de khong bo sot bat ky bai nao tren HDD
        for off in range(0, 5000, 500):
            try:
                rt = _hdd_xml("/rest/search3.view", [("query", ""), ("songCount", "500"), ("songOffset", str(off)), ("albumCount", "0"), ("artistCount", "0")])
                if rt is None or len(rt) == 0:
                    break
                batch = [x for x in rt[0] if x.tag in ("song", "child", "entry") and x.attrib.get("isDir") != "true"]
                if not batch:
                    break
                for x in batch:
                    sid = x.attrib.get("id", "")
                    if sid:
                        songs_map[sid] = dict(x.attrib)
                if len(batch) < 500:
                    break
            except Exception:
                break
        if songs_map:
            _FULL_HDD_SONGS = list(songs_map.values())
            _FULL_HDD_TS = now
        return _FULL_HDD_SONGS

def _fetch_single_hdd_meta(seed_id):
    raw_s = _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(seed_id or "").strip())
    if not raw_s:
        return None
    for ep in ("/rest/getSong.view", "/rest/getAlbum.view"):
        try:
            rt = _hdd_xml(ep, [("id", raw_s)])
            if rt is not None and len(rt) > 0:
                if rt[0].tag in ("song", "child", "entry"):
                    return dict(rt[0].attrib)
                for x in rt[0]:
                    if x.tag in ("song", "child", "entry") and x.attrib.get("isDir") != "true":
                        return dict(x.attrib)
        except Exception:
            pass
    return None

def _get_hdd_similar_songs(seed_id, count=30, seed_meta=None):
    all_hdd = _get_all_hdd_songs()
    if not all_hdd:
        return []

    raw_s = _RE.sub(r"^(hdd\d*_|hdd_|al-|mf-|ar-)+", "", str(seed_id or "").strip())
    seed_song = dict(seed_meta) if (isinstance(seed_meta, dict) and (seed_meta.get("title") or seed_meta.get("artist"))) else None

    if not seed_song and raw_s:
        for s in all_hdd:
            sid_c = _RE.sub(r"^(hdd\d*_|hdd_|al-|mf-)+", "", str(s.get("id", "")))
            alid_c = _RE.sub(r"^(hdd\d*_|hdd_|al-|mf-)+", "", str(s.get("albumId") or s.get("parent") or ""))
            if raw_s in (sid_c, alid_c):
                seed_song = dict(s)
                break

    if not seed_song and raw_s:
        seed_song = _fetch_single_hdd_meta(seed_id)

    if not seed_song:
        return []

    seed_sid = str(seed_song.get("id") or seed_id or "")
    seed_tit = str(seed_song.get("title") or seed_song.get("name") or "")
    seed_art = str(seed_song.get("artist") or "")
    seed_alb = str(seed_song.get("album") or "")
    seed_gen = _no_acc(_nfc(seed_song.get("genre") or ""))
    seed_is_vn = _is_vn_track_strict(seed_song)
    seed_is_rmx = _is_remix_track(seed_song)

    ckey = f"{'vn' if seed_is_vn else 'intl'}_{'rmx' if seed_is_rmx else 'std'}_{_no_acc(_nfc(seed_art))}_{_no_acc(_nfc(seed_tit))}"
    now = _TM.time()
    if ckey in _HDD_SIM_CACHE and _HDD_SIM_CACHE[ckey][1] > now:
        cached = list(_HDD_SIM_CACHE[ckey][0])
        _RND.shuffle(cached)
        return cached[:count]

    # Hoi nhanh YouTube Music de lay danh sach Ca si cung phong cach voi bai dang phat
    ytm_rel_artists = set()
    try:
        q_ytm = f"{_clean_artist_name(seed_art)} {seed_tit}".strip()
        if q_ytm:
            s_matches = _ytm_search_items(q_ytm, "EgWKAQIIAWoKEAkQBRAKEAMQBA==", False)
            if s_matches:
                vid0 = s_matches[0]["id"]
                rel_yt = _ytm_automix_related(vid0, seed_art)
                for ry in (s_matches[:3] + rel_yt):
                    ra = _no_acc(_nfc(_clean_artist_name(ry.get("artist", ""))))
                    if len(ra) >= 3:
                        ytm_rel_artists.add(ra)
    except Exception:
        pass

    t_same_art = []      # 1. Cung ca si tren HDD
    t_ytm_art = []       # 2. Ca si tuong dong theo goi y cua YouTube Music tren HDD
    t_same_style = []    # 3. Cung dong nhac (Bolero/Tru tinh vs Remix/Pop/Rock) & cung ngon ngu tren HDD
    t_same_lang = []     # 4. Cung ngon ngu (Viet ra Viet, Anh ra Anh) tren HDD

    seed_art_parts = [p.strip() for p in _RE.split(r"[,&/]|va\b|feat\.?|ft\.?", _no_acc(_nfc(seed_art))) if len(p.strip()) >= 3]

    for s in all_hdd:
        sid = str(s.get("id") or "")
        if not sid or sid == seed_sid:
            continue
        if seed_tit and _no_acc(_nfc(s.get("title") or "")) == _no_acc(_nfc(seed_tit)) and _is_same_artist(seed_art, s.get("artist", ""), False):
            continue

        s_is_vn = _is_vn_track_strict(s)
        # KHOA NGON NGU TUYET DOI: Nhac Viet chi di voi Nhac Viet, Nhac Anh chi di voi Nhac Anh!
        if s_is_vn != seed_is_vn:
            continue

        s_is_rmx = _is_remix_track(s)
        s_art = str(s.get("artist") or "")
        s_art_no = _no_acc(_nfc(_clean_artist_name(s_art)))
        s_gen = _no_acc(_nfc(s.get("genre") or ""))

        # 1. Kiem tra cung Ca si (Ho tro ca album song ca nhu Che Linh & Huong Lan)
        if (seed_art and _is_same_artist(seed_art, s_art, False)) or (s_art_no and any(p in s_art_no for p in seed_art_parts)):
            t_same_art.append(s)
            continue

        # 2. Tach biet nhac Bolero/Tru tinh voi nhac Remix/Vinahouse
        if s_is_rmx != seed_is_rmx:
            t_same_lang.append(s)
            continue

        # 3. Kiem tra trung Ca si tuong dong tu YouTube Music Automix
        if s_art_no and any((ra in s_art_no or s_art_no in ra) for ra in ytm_rel_artists if len(ra) >= 4):
            t_ytm_art.append(s)
            continue

        # 4. Kiem tra cung The loai hoac cung nhom Ca si Nhac Vang / Bolero
        if seed_is_vn and not seed_is_rmx and any(kw in s_art_no for kw in _STRICT_VN_ARTISTS[:45]):
            t_same_style.append(s)
        elif seed_gen and seed_gen not in ("other", "unknown", "") and s_gen == seed_gen:
            t_same_style.append(s)
        else:
            t_same_lang.append(s)

    for b in (t_same_art, t_ytm_art, t_same_style, t_same_lang):
        _RND.shuffle(b)

    prioritized = t_same_art[:10] + t_ytm_art + t_same_style + t_same_art[10:] + t_same_lang
    out, seen = [], {seed_sid}
    for s in prioritized:
        sid = s.get("id", "")
        if sid and sid not in seen:
            seen.add(sid)
            out.append(dict(s))
            if len(out) >= 45:
                break

    if out:
        _HDD_SIM_CACHE[ckey] = (out, now + 900)
    return out[:count]

def _build_endless_hdd_album(p, qi, rid):
    hrt = _hdd_xml(p, qi)
    if hrt is None or len(hrt) == 0:
        return hrt
    al_el = hrt[0]
    ch_tg = "child" if "directory" in p.lower() else "song"
    orig_songs = [x for x in al_el if x.tag in ("song", "child", "entry") and x.attrib.get("isDir") != "true"]

    seed_meta = dict(orig_songs[0].attrib) if orig_songs else dict(al_el.attrib)
    if not seed_meta.get("artist") and al_el.attrib.get("artist"):
        seed_meta["artist"] = al_el.attrib.get("artist")
    if not seed_meta.get("album") and (al_el.attrib.get("name") or al_el.attrib.get("title")):
        seed_meta["album"] = al_el.attrib.get("name") or al_el.attrib.get("title")

    seed_id = seed_meta.get("id") or rid
    sim_hdd = _get_hdd_similar_songs(seed_id, 28, seed_meta=seed_meta)

    seen_ids = {x.attrib.get("id", "") for x in orig_songs}
    next_trk = len(orig_songs) + 1
    for s in sim_hdd:
        sid = s.get("id", "")
        if sid and sid not in seen_ids:
            seen_ids.add(sid)
            sc = dict(s)
            sc["track"] = str(next_trk)
            next_trk += 1
            _E.SubElement(al_el, ch_tg, **sc)
    al_el.attrib["songCount"] = str(next_trk - 1)
    return hrt

_TH.Thread(target=_get_all_hdd_songs, daemon=True).start()
_SCACHE.clear()

# --- K15: V1.5.0 PER-USER ISOLATION (RECENTLY PLAYED, MOST PLAYED & PLAY QUEUE) ---
import contextvars as _CV
import datetime as _DT

_CUR_USER_CTX = _CV.ContextVar("_CUR_USER_CTX", default="admin")
_USER_PROF_FILE = "/data/user_profiles_v150.json" if _OS.path.isdir("/data") else "/tmp/user_profiles_v150.json"
_USER_PROF_LOCK = _TH.Lock()
_USER_LAST_REC = {}

def _load_user_profiles():
    try:
        if _OS.path.exists(_USER_PROF_FILE):
            d = _J.loads(open(_USER_PROF_FILE, "r", encoding="utf-8").read())
            if isinstance(d, dict):
                return d
    except Exception:
        pass
    return {}

_U_PROFILES = _load_user_profiles()

def _save_user_profiles():
    try:
        with _USER_PROF_LOCK:
            tmp_f = _USER_PROF_FILE + ".tmp"
            with open(tmp_f, "w", encoding="utf-8") as f:
                f.write(_J.dumps(_U_PROFILES, ensure_ascii=False))
            _OS.replace(tmp_f, _USER_PROF_FILE)
    except Exception:
        pass

def _get_u_prof(uname=None):
    u = str(uname or _CUR_USER_CTX.get() or "admin").strip().lower() or "admin"
    with _USER_PROF_LOCK:
        if u not in _U_PROFILES or not isinstance(_U_PROFILES[u], dict):
            _U_PROFILES[u] = {
                "recent": [],
                "counts": {},
                "ts": {},
                "hdd_meta": {},
                "last_play": {"kind": "yt", "id": ""},
                "queue": {"current": "", "position": "0", "ids": [], "changed": ""}
            }
        p = _U_PROFILES[u]
        p.setdefault("recent", [])
        p.setdefault("counts", {})
        p.setdefault("ts", {})
        p.setdefault("hdd_meta", {})
        p.setdefault("last_play", {"kind": "yt", "id": ""})
        p.setdefault("queue", {"current": "", "position": "0", "ids": [], "changed": ""})
        return p

def _now_iso():
    return _DT.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.000Z")

def _record_user_item(uname, item_key, hdd_info=None):
    u = str(uname or _CUR_USER_CTX.get() or "admin").strip().lower() or "admin"
    now = _TM.time()
    deb_key = f"{u}_{item_key}"
    is_repeat_req = (now - _USER_LAST_REC.get(deb_key, 0.0)) < 25.0
    _USER_LAST_REC[deb_key] = now

    p = _get_u_prof(u)
    with _USER_PROF_LOCK:
        rec = p["recent"]
        if item_key in rec:
            rec.remove(item_key)
        rec.insert(0, item_key)
        if len(rec) > 150:
            del rec[150:]
        if not is_repeat_req:
            p["counts"][item_key] = int(p["counts"].get(item_key, 0)) + 1
        p["ts"][item_key] = _now_iso()
        if hdd_info and isinstance(hdd_info, dict):
            p["hdd_meta"][item_key] = hdd_info
            if len(p["hdd_meta"]) > 200:
                oldest_k = next(iter(p["hdd_meta"]))
                if oldest_k != item_key:
                    p["hdd_meta"].pop(oldest_k, None)
    if not is_repeat_req:
        _DL_POOL.submit(_save_user_profiles)

# Ghi de _record_yt_play de moi luong phat YouTube chi luu vao dung User dang dang nhap
def _record_yt_play(vid, is_vid=False):
    clean_v = _RE.sub(r"^(yt\d*_|al_)+", "", str(vid or "").strip())
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", clean_v)
    if not m:
        return
    v = m.group(1)
    u = _CUR_USER_CTX.get() or "admin"
    p = _get_u_prof(u)
    p["last_play"] = {"kind": "yt", "id": v}
    _record_user_item(u, f"yt:{v}")

def _record_hdd_play_for_user(u, sid):
    raw_s = _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(sid or "").strip())
    if not raw_s:
        return
    all_hdd = _get_all_hdd_songs()
    song_d = None
    for s in all_hdd:
        sid_c = _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(s.get("id", "")))
        alid_c = _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(s.get("albumId") or s.get("parent") or ""))
        if raw_s in (sid_c, alid_c):
            song_d = dict(s)
            break
    if not song_d:
        song_d = _fetch_single_hdd_meta(sid)
    if not song_d:
        return

    raw_al = _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(song_d.get("albumId") or song_d.get("parent") or song_d.get("id") or raw_s))
    hdd_al_id = "hdd_" + raw_al
    alb_name = str(song_d.get("album") or song_d.get("title") or song_d.get("name") or "HDD Album")
    if not alb_name.startswith("[HDD]"):
        alb_name = "[HDD] " + alb_name
    art_name = str(song_d.get("artist") or "HDD Artist")
    arid = str(song_d.get("artistId") or "hdd_ar")
    if arid and not arid.startswith("hdd_"):
        arid = "hdd_" + _RE.sub(r"^hdd\d*_", "", arid)

    alb_meta = {
        "id": hdd_al_id,
        "parent": arid,
        "isDir": "true",
        "name": alb_name,
        "title": alb_name,
        "album": alb_name,
        "artist": art_name,
        "artistId": arid,
        "coverArt": hdd_al_id,
        "songCount": str(song_d.get("songCount") or "10"),
        "duration": str(song_d.get("duration") or "240"),
        "year": str(song_d.get("year") or "2026"),
        "genre": str(song_d.get("genre") or "HDD Music"),
        "seedSongId": "hdd_" + _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(song_d.get("id") or raw_s))
    }
    p = _get_u_prof(u)
    p["last_play"] = {"kind": "hdd", "id": alb_meta["seedSongId"]}
    _record_user_item(u, f"hdd:{hdd_al_id}", hdd_info=alb_meta)

def _build_user_album_list(u, ltype, size, offset, tag_name):
    p = _get_u_prof(u)
    if ltype == "frequent":
        cnts = p.get("counts") or {}
        ordered_keys = [k for k, _ in sorted(cnts.items(), key=lambda x: (-int(x[1]), p["recent"].index(x[0]) if x[0] in p["recent"] else 9999))]
    else:
        ordered_keys = list(p.get("recent") or [])

    sliced = ordered_keys[offset : offset + size]
    rt = _E.Element("subsonic-response", status="ok")
    al_list = _E.SubElement(rt, tag_name)

    for item_k in sliced:
        play_cnt = str((p.get("counts") or {}).get(item_k, 1))
        played_ts = (p.get("ts") or {}).get(item_k) or _now_iso()

        if item_k.startswith("hdd:"):
            hm = (p.get("hdd_meta") or {}).get(item_k)
            if hm and isinstance(hm, dict):
                at = {k: str(v) for k, v in hm.items() if k != "seedSongId"}
                at["created"] = played_ts
                at["played"] = played_ts
                at["playCount"] = play_cnt
                _E.SubElement(al_list, "album", **at)
        elif item_k.startswith("yt:"):
            vid = item_k[3:]
            s = _YL.get(vid) or _ensure_vid_meta(vid)
            if not s:
                continue
            tit = s.get("title") or s.get("album") or vid
            art = s.get("artist") or "YouTube Music"
            arid = s.get("artistId") or ("ar_" + _H.md5(_nfc(art).encode("utf-8")).hexdigest()[:10])
            at = {
                "id": "al_" + vid,
                "parent": arid,
                "isDir": "true",
                "name": tit,
                "title": tit,
                "album": s.get("album") or tit,
                "artist": art,
                "artistId": arid,
                "coverArt": vid,
                "songCount": "1",
                "duration": str(s.get("duration") or "240"),
                "created": played_ts,
                "played": played_ts,
                "year": "2026",
                "genre": s.get("genre") or "YouTube Music",
                "playCount": play_cnt
            }
            _E.SubElement(al_list, "album", **at)
    return rt

@app.middleware("http")
async def _k15_user_isolation_mw(req, call_next):
    if req.method == "OPTIONS":
        return await call_next(req)
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"):
        return await call_next(req)

    _load_addon_opts()
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    if req.method == "POST":
        bf = await req.body()
        if bf:
            try:
                qi.extend([(str(k), str(v)) for k, v in _J.loads(bf).items()] if bf.strip().startswith(b"{") else _pq(bf.decode("utf-8", "ignore"), keep_blank_values=True))
            except Exception:
                pass
        async def _rc():
            return {"type": "http.request", "body": bf, "more_body": False}
        req._receive = _rc

    qd = dict(qi); fv = qd.get("f", "").lower()
    js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    if not _check_auth(qd):
        return await call_next(req)

    uname = str(qd.get("u") or "admin").strip().lower() or "admin"
    tok = _CUR_USER_CTX.set(uname)
    lp = _A.get_running_loop()

    try:
        u_prof = _get_u_prof(uname)
        # Dong bo trang thai bai hat cuoi cung cua rieng User nay cho Endless Autoplay
        if u_prof.get("last_play", {}).get("id"):
            _LAST_PLAY_STATE["kind"] = u_prof["last_play"].get("kind", "yt")
            _LAST_PLAY_STATE["id"] = u_prof["last_play"]["id"]

        # 1. Ghi nhan lich su nghe nhac HDD rieng theo tung User khi Stream
        if "/stream" in pl or "/download" in pl:
            sid = str(qd.get("id") or "").strip()
            if sid and sid.startswith("hdd"):
                _DL_POOL.submit(_record_hdd_play_for_user, uname, sid)
            return await call_next(req)

        # 2. Xu ly Scrobble rieng theo tung User (Chan khong cho ban be ghi de scrobble xuong Navidrome cua de tu)
        if "/scrobble" in pl:
            sid = str(qd.get("id") or "").strip()
            subm = str(qd.get("submission") or "true").lower() != "false"
            if sid and subm:
                if sid.startswith("hdd"):
                    _DL_POOL.submit(_record_hdd_play_for_user, uname, sid)
                else:
                    _record_yt_play(sid, False)
            rt = _E.Element("subsonic-response", status="ok")
            return _fmt(rt, js, cb)

        # 3. Tra ve Recently Played (recent) & Most Played (frequent) CUA RIENG USER DANG DANG NHAP
        if "getalbumlist" in pl:
            ltype = str(qd.get("type") or "").strip().lower()
            if ltype in ("recent", "frequent"):
                sz = int(qd.get("size") or 30) if str(qd.get("size", "")).isdigit() else 30
                off = int(qd.get("offset") or 0) if str(qd.get("offset", "")).isdigit() else 0
                tg_name = "albumList2" if "2" in pl else "albumList"
                rt = await lp.run_in_executor(_REQ_POOL, _build_user_album_list, uname, ltype, sz, off, tg_name)
                return _fmt(rt, js, cb)

        # 4. Tach biet Hang doi phat nhac (savePlayQueue / getPlayQueue) theo tung User
        if "saveplayqueue" in pl:
            q_ids = [str(v).strip() for k, v in qi if k == "id" and str(v).strip()]
            u_prof["queue"] = {
                "current": str(qd.get("current") or (q_ids[0] if q_ids else "")),
                "position": str(qd.get("position") or "0"),
                "ids": q_ids[:100],
                "changed": _now_iso(),
                "changedBy": str(qd.get("c") or "Mirasonic")
            }
            _DL_POOL.submit(_save_user_profiles)
            rt = _E.Element("subsonic-response", status="ok")
            return _fmt(rt, js, cb)

        if "getplayqueue" in pl:
            rt = _E.Element("subsonic-response", status="ok")
            q_data = u_prof.get("queue") or {}
            q_ids = q_data.get("ids") or []
            if q_ids:
                pq_el = _E.SubElement(
                    rt, "playQueue",
                    current=str(q_data.get("current") or q_ids[0]),
                    position=str(q_data.get("position") or "0"),
                    username=uname,
                    changed=str(q_data.get("changed") or _now_iso()),
                    changedBy=str(q_data.get("changedBy") or "Mirasonic")
                )
                for qid in q_ids:
                    if not qid.startswith("hdd"):
                        clean_v = _RE.sub(r"^(yt\d*_|al_)+", "", qid)
                        s = _YL.get(clean_v) or _ensure_vid_meta(clean_v)
                        if s:
                            _E.SubElement(pq_el, "entry", **s)
            return _fmt(rt, js, cb)

        return await call_next(req)
    finally:
        _CUR_USER_CTX.reset(tok)

_SCACHE.clear()

# --- K16: V1.8.0 TURBO RAM ARTWORK ENGINE (0.002S PIL + DIRECT YTM PASS-THROUGH) ---
try:
    from PIL import Image as _PIL_IMG
    _HAS_PIL = True
except Exception:
    try:
        _SP.run(["pip", "install", "--quiet", "--no-cache-dir", "Pillow"], timeout=25)
        from PIL import Image as _PIL_IMG
        _HAS_PIL = True
    except Exception:
        _HAS_PIL = False

_ART_DIR = "/data/art_cache_v36" if _OS.path.isdir("/data") else "/tmp/art_cache_v36"
_OS.makedirs(_ART_DIR, exist_ok=True)

try:
    for _old_v in ("v31", "v32", "v33", "v34", "v35"):
        _od = f"/data/art_cache_{_old_v}"
        if _OS.path.isdir(_od):
            for _fn in _OS.listdir(_od):
                _src = _OS.path.join(_od, _fn)
                _dst = _OS.path.join(_ART_DIR, _fn)
                if not _OS.path.exists(_dst) and _OS.path.getsize(_src) > 300:
                    try: _OS.link(_src, _dst)
                    except Exception: pass
except Exception:
    pass

_FAST_ART_POOL = _CF.ThreadPoolExecutor(max_workers=16)

def _fix_url_500(u):
    u = str(u or "").strip()
    if u.startswith("//"):
        u = "https:" + u
    if "yt3.ggpht.com" in u or "googleusercontent.com" in u:
        u = _RE.sub(r"=s\d+[^/]*$", "=s500-c-k-c0x00ffffff-no-rj", u)
        u = _RE.sub(r"=w\d+-h\d+[^/]*$", "=w500-h500-l85-rj", u)
    return u

def _crop_500_square(d, mode="square"):
    if not d or len(d) < 250:
        return None
    if mode == "square" and d.startswith(b"\xff\xd8"):
        return d

    if _HAS_PIL:
        try:
            im = _PIL_IMG.open(_IO.BytesIO(d)).convert("RGB")
            w, h = im.size
            if w == h:
                if w > 500:
                    im = im.resize((500, 500), getattr(_PIL_IMG, "Resampling", _PIL_IMG).BILINEAR)
            else:
                if mode == "hq43" or (w == 480 and h == 360):
                    h_169 = int(w * 9 / 16)
                    if h > h_169:
                        top = (h - h_169) // 2
                        im = im.crop((0, top, w, top + h_169))
                        w, h = im.size
                side = min(w, h)
                left = (w - side) // 2
                top = (h - side) // 2
                im = im.crop((left, top, left + side, top + side))
                if side != 500:
                    im = im.resize((500, 500), getattr(_PIL_IMG, "Resampling", _PIL_IMG).BILINEAR)
            buf = _IO.BytesIO()
            im.save(buf, format="JPEG", quality=84)
            out_b = buf.getvalue()
            if len(out_b) > 300:
                return out_b
        except Exception:
            pass

    try:
        vf = "crop=ih*9/16:ih*9/16:(iw-ih*9/16)/2:ih*7/32,scale=500:500" if mode == "hq43" else "crop=ih:ih:(iw-ih)/2:0,scale=500:500"
        p = _SP.run(
            ["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", "pipe:0", "-frames:v", "1", "-vf", vf, "-q:v", "4", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"],
            input=d, stdout=_SP.PIPE, stderr=_SP.DEVNULL, timeout=1.5
        )
        if p.returncode == 0 and len(p.stdout) > 300 and p.stdout.startswith(b"\xff\xd8"):
            return p.stdout
    except Exception:
        pass
    return d if d.startswith(b"\xff\xd8") else None

def _fetch_yt_500_vid(vid):
    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", str(vid or "")):
        return None
    if vid in _YTM_THUMB:
        tu = _fix_url_500(_YTM_THUMB[vid])
        d = _dl_fast(tu, 300, 0.9)
        if d:
            if ("googleusercontent.com" in tu or "ggpht.com" in tu) and d.startswith(b"\xff\xd8"):
                return d
            jpg = _crop_500_square(d, "hq43" if "hqdefault" in tu else "square")
            if jpg:
                return jpg

    d_hq = _dl_fast(f"https://i.ytimg.com/vi/{vid}/maxresdefault.jpg", 6000, 2.2) or _dl_fast(f"https://i.ytimg.com/vi/{vid}/sddefault.jpg", 4000, 1.8) or _dl_fast(f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg", 400, 0.9)
    if d_hq:
        jpg = _crop_500_square(d_hq, "hq43")
        if jpg:
            return jpg

    d_mq = _dl_fast(f"https://i.ytimg.com/vi/{vid}/mqdefault.jpg", 300, 0.8)
    if d_mq:
        return _crop_500_square(d_mq, "maxres")
    return None

def _norm_art_key(cid):
    s = str(cid or "").strip()
    is_hdd = bool(_RE.match(r"^hdd\d*_", s))
    clean_s = _RE.sub(r"^(hdd\d*_|yt\d*_|trk_)+", "", s)
    if clean_s.startswith("al_all_"):
        clean_s = clean_s[7:]
    if _RE.match(r"^ar_[0-9a-f]{10}$", clean_s) and not is_hdd:
        return ("ar", clean_s, clean_s)
    if clean_s.startswith("pl_") and len(clean_s) > 12 and not is_hdd:
        return ("pl", clean_s[3:], clean_s[3:])
    while clean_s.startswith("al_") and len(clean_s) >= 14:
        clean_s = clean_s[3:]
    raw_id = clean_s
    kind = "hdd" if is_hdd else ("yt" if (s.startswith("yt") or _RE.match(r"^[A-Za-z0-9_-]{11}$", raw_id)) else "hdd")
    if kind == "hdd":
        raw_hdd = _RE.sub(r"^(al_|al-|mf-)", "", raw_id)
        k_id = _ART_MAP.get(raw_id) or _ART_MAP.get(raw_hdd) or raw_hdd
        k_id = _RE.sub(r"^(al_|al-|mf-)", "", str(k_id))
        return ("hdd", k_id, raw_hdd)
    m_v = _RE.search(r"([A-Za-z0-9_-]{11})$", raw_id)
    k_id = m_v.group(1) if m_v else raw_id
    return ("yt", k_id, raw_id)

def _get_art_600(cid):
    if not cid:
        return None
    kind, k_id, raw_id = _norm_art_key(cid)
    ckey = f"{kind}_{k_id}"
    if ckey in _ART_RAM:
        return _ART_RAM[ckey]

    with _get_lock(ckey):
        if ckey in _ART_RAM:
            return _ART_RAM[ckey]
        cf = _OS.path.join(_ART_DIR, _H.md5(ckey.encode()).hexdigest() + ".jpg")
        if _OS.path.exists(cf) and _OS.path.getsize(cf) > 300:
            d = open(cf, "rb").read()
            if len(_ART_RAM) < 1200:
                _ART_RAM[ckey] = d
            return d

        if kind == "ar":
            tu = _ARTIST_THUMB.get(k_id, "")
            if tu:
                d = _dl_fast(_fix_url_500(tu), 300, 1.0)
                if d and d.startswith(b"\xff\xd8"):
                    open(cf, "wb").write(d); _ART_RAM[ckey] = d; return d
            return None

        if kind == "pl":
            tu = _PL_THUMB.get(k_id, "")
            if tu:
                m_vi = _RE.search(r"/vi/([A-Za-z0-9_-]{11})/", tu)
                if m_vi:
                    jpg = _fetch_yt_500_vid(m_vi.group(1))
                    if jpg:
                        open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
                d = _dl_fast(_fix_url_500(tu), 300, 1.0)
                jpg = _crop_500_square(d, "hq43" if "hqdefault" in tu else "square")
                if jpg:
                    open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
            return None

        if kind == "hdd" and _HDD:
            cands = []
            for x in [raw_id, k_id, "al-" + k_id, "mf-" + raw_id, "al-" + raw_id]:
                if x and x not in cands:
                    cands.append(x)
            for cand in cands:
                try:
                    cq = [x for x in _hdd_q([("id", cand), ("size", "500")]) if x[0] != "f"]
                    with _U.urlopen(_U.Request(f"{_HDD}/rest/getCoverArt.view?{_ue(cq)}", headers={"User-Agent": "Resonus"}), timeout=1.8, context=_CTX) as r:
                        d = r.read()
                        if r.status == 200 and len(d) > 300 and not d.lstrip().startswith(b"<"):
                            open(cf, "wb").write(d); _ART_RAM[ckey] = d; return d
                except Exception:
                    pass

        if _RE.match(r"^[A-Za-z0-9_-]{11}$", k_id):
            jpg = _fetch_yt_500_vid(k_id)
            if jpg:
                open(cf, "wb").write(jpg); _ART_RAM[ckey] = jpg; return jpg
    return None

def _get_art_bytes(cid, req_size=0):
    return _get_art_600(cid)

def _prewarm_list(ids):
    return

_orig_fmt_base_k16 = _orig_fmt_k11
def _patched_fmt_k16(rt, js, cb=None):
    _cln(rt)
    for x in rt.iter():
        a = x.attrib
        sid = str(a.get("id") or "")
        ca = str(a.get("coverArt") or "")
        if x.tag in ("song", "child", "entry") and a.get("isDir") != "true":
            t_name = str(a.get("title") or a.get("name") or sid)
            cur_alb = str(a.get("album") or "").strip()
            p_str = str(a.get("path") or "").strip()
            if (not cur_alb or cur_alb == t_name) and "/" in p_str:
                p_parts = [z.strip() for z in p_str.split("/") if z.strip()]
                if len(p_parts) >= 3 and p_parts[-2].lower() not in ("youtube", "youtube music", "unknown", "unknown album"):
                    cur_alb = p_parts[-2]
            if sid.startswith("hdd"):
                alid = _RE.sub(r"^(hdd\d*_|hdd_|realal_|al_|al-|mf-)+", "", str(a.get("albumId") or a.get("parent") or ""))
                rid_clean = _RE.sub(r"^(hdd\d*_|hdd_|realal_|al_|al-|mf-)+", "", sid)
                orig_al = _ART_MAP.get(rid_clean) or alid or rid_clean
                if alid and rid_clean and alid != rid_clean:
                    _ART_MAP[rid_clean] = alid
                    orig_al = alid
                a["coverArt"] = "hdd36_trk_" + rid_clean
                a["albumId"] = "hdd_realal_" + orig_al
                a["parent"] = "hdd_realal_" + orig_al
                a["album"] = cur_alb or t_name
            else:
                vid_clean = _RE.sub(r"^(yt\d*_|realalb_|al_)+", "", sid)
                a["coverArt"] = "yt36_trk_" + vid_clean
                a["albumId"] = "realalb_" + vid_clean
                a["parent"] = "realalb_" + vid_clean
                a["album"] = cur_alb or t_name
        elif ca:
            raw_ca = _RE.sub(r"^(hdd\d*_|yt\d*_|trk_)+", "", ca)
            while raw_ca.startswith("al_") and len(raw_ca) >= 14:
                raw_ca = raw_ca[3:]
            if ca.startswith("hdd") or sid.startswith("hdd"):
                a["coverArt"] = "hdd36_" + raw_ca
            else:
                a["coverArt"] = "yt36_" + raw_ca

    rt.attrib.update({"status": rt.attrib.get("status", "ok"), "version": "1.16.1", "type": "subsonic", "serverVersion": "1.16.1"})
    if js:
        b = _J.dumps({"subsonic-response": _x2d(rt, 0)})
        return _R(content=f"{cb}({b});" if cb else b, media_type="application/json; charset=utf-8", headers=_CORS)
    rt.set("xmlns", "http://subsonic.org/restapi")
    return _R(content=b'<?xml version="1.0" encoding="UTF-8"?>\n' + _E.tostring(rt, encoding="utf-8"), media_type="application/xml; charset=utf-8", headers=_CORS)

_orig_fmt_k11 = _patched_fmt_k16

@app.middleware("http")
async def _k16_ondemand_art_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"):
        return await call_next(req)

    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi)
    lp = _A.get_running_loop()

    if "/getcoverart" in pl:
        cid = str(qd.get("id") or "").strip()
        if cid:
            kind, k_id, _ = _norm_art_key(cid)
            ckey = f"{kind}_{k_id}"
            d = _ART_RAM.get(ckey)
            if not d:
                d = await lp.run_in_executor(_FAST_ART_POOL, _get_art_600, cid)
            if d:
                return _R(
                    content=d,
                    media_type="image/jpeg",
                    headers={
                        **_CORS,
                        "Content-Length": str(len(d)),
                        "Cache-Control": "public, max-age=604800, immutable"
                    }
                )
        return _R(content=b"", status_code=404, headers={**_CORS, "Cache-Control": "no-store"})

    if "/stream" in pl or "/download" in pl:
        sid = str(qd.get("id") or "").strip()
        rng = req.headers.get("range") or req.headers.get("Range") or ""
        if sid and qd.get("preload") != "1" and ((not rng) or rng.startswith("bytes=0-")):
            kind, k_id, _ = _norm_art_key(sid)
            if f"{kind}_{k_id}" not in _ART_RAM:
                _FAST_ART_POOL.submit(_get_art_600, sid)

    return await call_next(req)

# --- K17: V1.7.6 100% STRICT USER ISOLATION (RECENTLY PLAYED, MOST PLAYED, PLAYLISTS & STARRED) ---
def _clean_uname(u):
    s = str(u or "").strip().lower()
    return s if s else "admin"

def _ensure_u_collections(u):
    uname = _clean_uname(u)
    p = _get_u_prof(uname)
    with _USER_PROF_LOCK:
        if "playlists" not in p or not isinstance(p["playlists"], dict):
            p["playlists"] = {}
        if "starred" not in p or not isinstance(p["starred"], dict):
            p["starred"] = {"songs": {}, "albums": {}, "artists": {}}
        p["starred"].setdefault("songs", {})
        p["starred"].setdefault("albums", {})
        p["starred"].setdefault("artists", {})
    return p

# Ghi lich su nghe TRUC TIEP vao ho so rieng cua `u` (Tuyet doi khong dung ContextVar tren luong ngam!)
def _record_u_yt_strict(u, vid):
    try:
        uname = _clean_uname(u)
        clean_v = _RE.sub(r"^(hdd\d*_|yt\d*_|al_|trk_)+", "", str(vid or "").strip())
        m = _RE.search(r"([A-Za-z0-9_-]{11})$", clean_v)
        if not m:
            return
        v = m.group(1)
        _ensure_vid_meta(v)
        sd = _YL.get(v) or {}
        p = _get_u_prof(uname)
        item_k = f"yt:{v}"
        now_s = _now_iso()
        with _USER_PROF_LOCK:
            rec = p.setdefault("recent", [])
            if item_k in rec:
                rec.remove(item_k)
            rec.insert(0, item_k)
            del rec[80:]
            cnts = p.setdefault("counts", {})
            cnts[item_k] = int(cnts.get(item_k, 0)) + 1
            p.setdefault("ts", {})[item_k] = now_s
            p["last_play"] = {
                "kind": "yt",
                "source": "yt",
                "id": v,
                "title": str(sd.get("title") or ""),
                "artist": str(sd.get("artist") or ""),
                "ts": _TM.time()
            }
        _save_user_profiles()
    except Exception:
        pass

def _record_u_hdd_strict(u, sid):
    try:
        uname = _clean_uname(u)
        d = _fetch_single_hdd_meta(sid)
        if not d:
            return
        raw_s = _RE.sub(r"^(hdd\d*_|hdd_|al-|mf-)+", "", str(d.get("id") or sid))
        raw_al = _RE.sub(r"^(hdd\d*_|hdd_|al-|mf-)+", "", str(d.get("albumId") or d.get("parent") or raw_s))
        al_id = "hdd_al-" + raw_al
        song_id = "hdd_" + raw_s
        p = _get_u_prof(uname)
        item_k = f"hdd:{al_id}"
        now_s = _now_iso()
        with _USER_PROF_LOCK:
            rec = p.setdefault("recent", [])
            if item_k in rec:
                rec.remove(item_k)
            rec.insert(0, item_k)
            del rec[80:]
            cnts = p.setdefault("counts", {})
            cnts[item_k] = int(cnts.get(item_k, 0)) + 1
            p.setdefault("ts", {})[item_k] = now_s
            p.setdefault("hdd_meta", {})[item_k] = {
                "id": al_id,
                "parent": str(d.get("artistId") or "hdd_ar"),
                "isDir": "true",
                "title": str(d.get("album") or d.get("title") or "HDD Album"),
                "name": str(d.get("album") or d.get("title") or "HDD Album"),
                "album": str(d.get("album") or d.get("title") or "HDD Album"),
                "artist": str(d.get("artist") or "Artist"),
                "coverArt": song_id,
                "seedSongId": song_id
            }
            p["last_play"] = {
                "kind": "hdd",
                "source": "hdd",
                "id": song_id,
                "title": str(d.get("title") or ""),
                "artist": str(d.get("artist") or ""),
                "ts": _TM.time()
            }
        _save_user_profiles()
    except Exception:
        pass

# Khoa _record_yt_play cu (khong co tham so u) de cac luong tim kiem ngam khong bao gio day nhac cua nguoi khac vao tk admin!
def _record_yt_play(vid, is_search=False):
    return

def _record_hdd_play_for_user(u, sid):
    if u:
        _record_u_hdd_strict(u, sid)

def _artist_id(name):
    import hashlib as _h
    s = str(name or "Unknown").strip().lower()
    return "ar_" + _h.md5(s.encode("utf-8", "ignore")).hexdigest()[:12]

def _u_item_to_album_node(u, item_k):
    p = _get_u_prof(u)
    p_cnt = str((p.get("counts") or {}).get(item_k, 1))
    p_ts = str((p.get("ts") or {}).get(item_k) or _now_iso())

    if item_k.startswith("hdd:"):
        hm = (p.get("hdd_meta") or {}).get(item_k)
        if not hm:
            return None
        at = dict(hm)
        at["playCount"] = p_cnt
        at["played"] = p_ts
        at["created"] = str(at.get("created") or "2026-01-01T00:00:00.000Z")
        return at

    if item_k.startswith("yt:"):
        vid = item_k[3:]
        if not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid):
            return None
        s = _YL.get(vid) or _ensure_vid_meta(vid)
        if not s:
            return None
        tit = str(s.get("title") or vid)
        art = str(s.get("artist") or "YouTube")
        arid = str(s.get("artistId") or _artist_id(art))
        return {
            "id": "al_" + vid,
            "parent": arid,
            "artistId": arid,
            "isDir": "true",
            "title": tit,
            "name": tit,
            "album": tit,
            "artist": art,
            "coverArt": "yt36_trk_" + vid,
            "songCount": "25",
            "duration": str(s.get("duration") or "240"),
            "playCount": p_cnt,
            "played": p_ts,
            "created": str(s.get("created") or "2026-01-01T00:00:00.000Z"),
            "year": "2026"
        }
    return None

# Ghi de ham _build_user_album_list cua K15:
# - `recent` (Recently Played): CHI LAY 100% TU `p["recent"]` CUA RIENG USER DO!
# - `frequent` (Most Played): CHI LAY 100% TU `p["counts"]` CUA RIENG USER DO!
def _build_user_album_list(u, ltype, sz, off, tag_name):
    uname = _clean_uname(u)
    p = _get_u_prof(uname)
    rt = _E.Element("subsonic-response", status="ok")
    al_el = _E.SubElement(rt, tag_name)
    items = []

    if ltype == "random":
        if "_build_random_hdd_songs_as_albums" in globals():
            return _build_random_hdd_songs_as_albums(sz, tag_name)

    if ltype == "recent":
        for k in list(p.get("recent") or []):
            nd = _u_item_to_album_node(uname, k)
            if nd:
                items.append(nd)

    elif ltype == "frequent":
        cnts = p.get("counts") or {}
        rec_l = list(p.get("recent") or [])
        sorted_k = sorted(
            cnts.keys(),
            key=lambda k: (-int(cnts.get(k, 0)), rec_l.index(k) if k in rec_l else 9999)
        )
        for k in sorted_k:
            if int(cnts.get(k, 0)) > 0:
                nd = _u_item_to_album_node(uname, k)
                if nd:
                    items.append(nd)

    elif ltype == "starred":
        st_alb = (p.get("starred") or {}).get("albums") or {}
        for alid, ts in list(st_alb.items()):
            clean_v = _RE.sub(r"^(yt\d*_|al_|trk_)+", "", alid)
            item_k = f"hdd:{alid}" if alid.startswith("hdd") else f"yt:{clean_v}"
            nd = _u_item_to_album_node(uname, item_k)
            if nd:
                nd["starred"] = str(ts)
                items.append(nd)

    else:
        seen = set()
        for k in list(p.get("recent") or []):
            nd = _u_item_to_album_node(uname, k)
            if nd and nd["id"] not in seen:
                seen.add(nd["id"])
                items.append(nd)

        if _HDD:
            try:
                hq = _hdd_q([("type", "newest"), ("size", "40"), ("offset", "0")])
                with _U.urlopen(_U.Request(f"{_HDD}/rest/getAlbumList2.view?{_ue(hq)}", headers={"User-Agent": "Resonus"}), timeout=3, context=_CTX) as r:
                    hrt = _E.fromstring(r.read())
                    for x in hrt.iter():
                        if x.tag in ("album", "child") and x.attrib.get("id"):
                            ha = dict(x.attrib)
                            raw_aid = _RE.sub(r"^(hdd\d*_|hdd_|al-|mf-)+", "", ha["id"])
                            ha["id"] = "hdd_al-" + raw_aid
                            ha["parent"] = "hdd_" + _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(ha.get("parent") or ha.get("artistId") or "ar"))
                            ha["title"] = "[HDD] " + str(ha.get("title") or ha.get("name") or ha.get("album") or "Album")
                            ha["name"] = ha["title"]
                            ha["album"] = ha["title"]
                            ha["isDir"] = "true"
                            if ha["id"] not in seen:
                                seen.add(ha["id"])
                                items.append(ha)
            except Exception:
                pass

        if ltype == "random":
            _RND.shuffle(items)

    sliced = items[off : off + sz]
    child_tag = "album" if "2" in tag_name else "child"
    for nd in sliced:
        _E.SubElement(al_el, child_tag, **nd)
    return rt

def _resolve_any_song_dict(sid):
    s = str(sid or "").strip()
    if not s:
        return None
    if s.startswith("hdd"):
        raw_s = _RE.sub(r"^(hdd\d*_|hdd_)+", "", s)
        for h_item in _get_all_hdd_songs():
            if _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(h_item.get("id", ""))) == raw_s:
                return dict(h_item)
        d = _fetch_single_hdd_meta(s)
        if d:
            d["id"] = "hdd_" + _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(d.get("id") or raw_s))
            return d
        return None
    clean_v = _RE.sub(r"^(yt\d*_|al_|trk_)+", "", s)
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", clean_v)
    vid = m.group(1) if m else clean_v
    return dict(_YL.get(vid) or _ensure_vid_meta(vid) or {})

def _build_user_playlists_xml(u):
    uname = _clean_uname(u)
    p = _ensure_u_collections(uname)
    rt = _E.Element("subsonic-response", status="ok")
    pls_el = _E.SubElement(rt, "playlists")

    u_pls = p.get("playlists") or {}
    for pid, pl_obj in list(u_pls.items()):
        if not isinstance(pl_obj, dict):
            continue
        # Chi hien thi Playlist thuoc so huu cua CHINH USER NAY!
        if pl_obj.get("owner") and _clean_uname(pl_obj.get("owner")) != uname:
            continue
        s_ids = list(pl_obj.get("songs") or pl_obj.get("tracks") or [])
        dur_sum = 0
        for sid in s_ids:
            sd = _YL.get(_RE.sub(r"^(yt\d*_|al_|trk_)+", "", str(sid)))
            dur_sum += int(sd.get("duration", 240)) if (sd and str(sd.get("duration", "")).isdigit()) else 240
        cov = str(pl_obj.get("coverArt") or (s_ids[0] if s_ids else pid))
        _E.SubElement(
            pls_el, "playlist",
            id=str(pid),
            name=str(pl_obj.get("name") or "Playlist"),
            owner=uname,
            public="false",
            songCount=str(len(s_ids)),
            duration=str(dur_sum),
            created=str(pl_obj.get("created") or _now_iso()),
            changed=str(pl_obj.get("changed") or _now_iso()),
            coverArt=cov
        )
    return rt

def _build_single_user_playlist_xml(u, pid):
    uname = _clean_uname(u)
    p = _ensure_u_collections(uname)
    u_pls = p.get("playlists") or {}
    if pid in u_pls:
        pl_obj = u_pls[pid]
        s_ids = list(pl_obj.get("songs") or pl_obj.get("tracks") or [])
        resolved = []
        for sid in s_ids:
            sd = _resolve_any_song_dict(sid)
            if sd and sd.get("id"):
                resolved.append(sd)
        dur_sum = sum(int(x.get("duration", 240)) for x in resolved if str(x.get("duration", "")).isdigit())
        cov = str(pl_obj.get("coverArt") or (resolved[0]["id"] if resolved else pid))
        rt = _E.Element("subsonic-response", status="ok")
        pl_el = _E.SubElement(
            rt, "playlist",
            id=str(pid),
            name=str(pl_obj.get("name") or "Playlist"),
            owner=uname,
            public="false",
            songCount=str(len(resolved)),
            duration=str(dur_sum),
            created=str(pl_obj.get("created") or _now_iso()),
            changed=str(pl_obj.get("changed") or _now_iso()),
            coverArt=cov
        )
        for idx, sd in enumerate(resolved, 1):
            sc = dict(sd)
            sc["track"] = str(idx)
            _E.SubElement(pl_el, "entry", **sc)
        return rt
    return None

def _mutate_user_playlist(u, pl_path, qd, qi):
    uname = _clean_uname(u)
    p = _ensure_u_collections(uname)
    u_pls = p["playlists"]
    pid = str(qd.get("playlistId") or qd.get("id") or "").strip()

    if "deleteplaylist" in pl_path:
        if pid:
            with _USER_PROF_LOCK:
                u_pls.pop(pid, None)
            _save_user_profiles()
        return _E.Element("subsonic-response", status="ok")

    if "createplaylist" in pl_path:
        name = str(qd.get("name") or "").strip()
        s_ids = [str(v).strip() for k, v in qi if k == "songId" and str(v).strip()]
        if not pid or pid not in u_pls:
            pid = f"upl_{uname}_{int(_TM.time()*1000)}"
        with _USER_PROF_LOCK:
            cur = u_pls.get(pid) or {
                "id": pid,
                "name": name or "New Playlist",
                "owner": uname,
                "created": _now_iso(),
                "songs": []
            }
            if name:
                cur["name"] = name
            if s_ids:
                cur["songs"] = s_ids
            cur["owner"] = uname
            cur["changed"] = _now_iso()
            u_pls[pid] = cur
        _save_user_profiles()
        return _build_single_user_playlist_xml(uname, pid) or _E.Element("subsonic-response", status="ok")

    if "updateplaylist" in pl_path and pid:
        with _USER_PROF_LOCK:
            if pid not in u_pls:
                u_pls[pid] = {"id": pid, "name": "Playlist", "owner": uname, "created": _now_iso(), "songs": []}
            cur = u_pls[pid]
            cur_songs = list(cur.get("songs") or cur.get("tracks") or [])
            if qd.get("name"):
                cur["name"] = str(qd.get("name")).strip()
            rm_idx = sorted(
                [int(v) for k, v in qi if k == "songIndexToRemove" and str(v).strip().isdigit()],
                reverse=True
            )
            for idx in rm_idx:
                if 0 <= idx < len(cur_songs):
                    cur_songs.pop(idx)
            add_ids = [str(v).strip() for k, v in qi if k == "songIdToAdd" and str(v).strip()]
            for aid in add_ids:
                cur_songs.append(aid)
            cur["songs"] = cur_songs
            cur["owner"] = uname
            cur.pop("tracks", None)
            cur["changed"] = _now_iso()
            u_pls[pid] = cur
        _save_user_profiles()
        return _E.Element("subsonic-response", status="ok")

    return _E.Element("subsonic-response", status="ok")

def _handle_user_star(u, is_unstar, qi):
    uname = _clean_uname(u)
    p = _ensure_u_collections(uname)
    st = p["starred"]
    now_s = _now_iso()
    s_ids = [str(v).strip() for k, v in qi if k == "id" and str(v).strip()]
    al_ids = [str(v).strip() for k, v in qi if k == "albumId" and str(v).strip()]
    ar_ids = [str(v).strip() for k, v in qi if k == "artistId" and str(v).strip()]

    with _USER_PROF_LOCK:
        for sid in s_ids:
            if sid.startswith("al_") or sid.startswith("hdd_al-"):
                if is_unstar: st["albums"].pop(sid, None)
                else: st["albums"][sid] = now_s
            elif sid.startswith("ar_") or sid.startswith("hdd_ar-"):
                if is_unstar: st["artists"].pop(sid, None)
                else: st["artists"][sid] = now_s
            else:
                if is_unstar: st["songs"].pop(sid, None)
                else: st["songs"][sid] = now_s
        for alid in al_ids:
            if is_unstar: st["albums"].pop(alid, None)
            else: st["albums"][alid] = now_s
        for arid in ar_ids:
            if is_unstar: st["artists"].pop(arid, None)
            else: st["artists"][arid] = now_s
    _save_user_profiles()
    return _E.Element("subsonic-response", status="ok")

def _build_user_starred_xml(u, tag_name):
    uname = _clean_uname(u)
    p = _ensure_u_collections(uname)
    st = p["starred"]
    rt = _E.Element("subsonic-response", status="ok")
    st_el = _E.SubElement(rt, tag_name)

    for arid, ts in list((st.get("artists") or {}).items()):
        aname = _resolve_artist_name(arid) or "Artist"
        _E.SubElement(st_el, "artist", id=arid, name=aname, coverArt=arid, albumCount="10", starred=ts)

    for alid, ts in list((st.get("albums") or {}).items()):
        clean_v = _RE.sub(r"^(yt\d*_|al_|trk_)+", "", alid)
        sd = _resolve_any_song_dict(clean_v)
        if sd:
            at = {
                "id": alid,
                "parent": str(sd.get("artistId") or "ar_yt"),
                "isDir": "true",
                "name": str(sd.get("album") or sd.get("title") or alid),
                "title": str(sd.get("album") or sd.get("title") or alid),
                "album": str(sd.get("album") or sd.get("title") or alid),
                "artist": str(sd.get("artist") or "Artist"),
                "coverArt": str(sd.get("id") or clean_v),
                "songCount": "1",
                "duration": str(sd.get("duration") or "240"),
                "created": ts,
                "starred": ts
            }
            _E.SubElement(st_el, "album", **at)

    for sid, ts in list((st.get("songs") or {}).items()):
        sd = _resolve_any_song_dict(sid)
        if sd and sd.get("id"):
            sc = dict(sd)
            sc["starred"] = ts
            _E.SubElement(st_el, "song", **sc)
    return rt

@app.middleware("http")
async def _k17_private_users_mw(req, call_next):
    if req.method == "OPTIONS":
        return await call_next(req)
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"):
        return await call_next(req)

    _load_addon_opts()
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi); fv = qd.get("f", "").lower()
    js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    if not _check_auth(qd):
        return await call_next(req)

    uname = _clean_uname(qd.get("u"))
    lp = _A.get_running_loop()

    # 1. Ghi nhan Scrobble & Stream byte 0 vao DUNG tai khoan `uname`
    if "/stream" in pl or "/download" in pl:
        sid = str(qd.get("id") or "").strip()
        rng = req.headers.get("range") or req.headers.get("Range") or ""
        if sid and qd.get("preload") != "1" and ((not rng) or rng.startswith("bytes=0-")):
            if sid.startswith("hdd"):
                _DL_POOL.submit(_record_u_hdd_strict, uname, sid)
            else:
                _DL_POOL.submit(_record_u_yt_strict, uname, sid)

    if "/scrobble" in pl:
        s_ids = [str(v).strip() for k, v in qi if k == "id" and str(v).strip()]
        subm = str(qd.get("submission") or "true").lower() != "false"
        if subm:
            for sid in s_ids:
                if sid.startswith("hdd"):
                    _DL_POOL.submit(_record_u_hdd_strict, uname, sid)
                else:
                    _DL_POOL.submit(_record_u_yt_strict, uname, sid)
        return _fmt(_E.Element("subsonic-response", status="ok"), js, cb)

    # 2. Recently Played & Most Played CUA RIENG USER DO
    if "getalbumlist" in pl:
        ltype = str(qd.get("type") or "newest").strip()
        sz = int(qd.get("size") or 36) if str(qd.get("size", "")).isdigit() else 36
        off = int(qd.get("offset") or 0) if str(qd.get("offset", "")).isdigit() else 0
        tg = "albumList2" if "2" in pl else "albumList"
        rt = await lp.run_in_executor(_REQ_POOL, _build_user_album_list, uname, ltype, sz, off, tg)
        return _fmt(rt, js, cb)

    # 3. Playlists CUA RIENG USER DO
    if "/getplaylists" in pl:
        rt = await lp.run_in_executor(_REQ_POOL, _build_user_playlists_xml, uname)
        return _fmt(rt, js, cb)

    if "/getplaylist" in pl and "/getplaylists" not in pl:
        pid = str(qd.get("id") or "").strip()
        if pid and not pid.startswith("pl_"):
            rt = await lp.run_in_executor(_REQ_POOL, _build_single_user_playlist_xml, uname, pid)
            if rt is not None:
                return _fmt(rt, js, cb)

    if any(k in pl for k in ("/createplaylist", "/updateplaylist", "/deleteplaylist")):
        rt = await lp.run_in_executor(_REQ_POOL, _mutate_user_playlist, uname, pl, qd, qi)
        return _fmt(rt, js, cb)

    # 4. Starred / Favorites CUA RIENG USER DO
    if "/star" in pl or "/unstar" in pl:
        is_un = "/unstar" in pl
        rt = await lp.run_in_executor(_REQ_POOL, _handle_user_star, uname, is_un, qi)
        return _fmt(rt, js, cb)

    if "/getstarred" in pl:
        tg = "starred2" if "2" in pl else "starred"
        rt = await lp.run_in_executor(_REQ_POOL, _build_user_starred_xml, uname, tg)
        return _fmt(rt, js, cb)

    return await call_next(req)

try:
    for _uk, _up in list(_USER_PROFILES.items()):
        if isinstance(_up, dict):
            if isinstance(_up.get("last_play"), dict):
                _lp = _up["last_play"]
                _lp["kind"] = _lp.get("kind") or _lp.get("source") or "yt"
                _lp["source"] = _lp.get("source") or _lp.get("kind") or "yt"
            if isinstance(_up.get("playlists"), dict):
                for _pk, _pv in list(_up["playlists"].items()):
                    if isinstance(_pv, dict) and _pv.get("owner") and _clean_uname(_pv["owner"]) != _clean_uname(_uk):
                        _up["playlists"].pop(_pk, None)
    _save_user_profiles()
except Exception:
    pass

_SCACHE.clear()

# --- K18: V1.8.3 TRUE ENDLESS RADIO ENGINE (20-TRACK ROLLING QUEUE + SESSION DEDUP FOR HDD/YTM/YT) ---
_VN_CHARS_RE = _RE.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]")

_NON_MUSIC_JUNK_RE = _RE.compile(
    r"\b(review\s*phim|tóm\s*tắt|tom\s*tat|thế\s*chiến|the\s*chien|lịch\s*sử|lich\s*su|"
    r"sử\s*để\s*hiểu|chủ\s*tịch|chu\s*tich|giả\s*làm|gia\s*lam|rổ\s*phim|ro\s*phim|"
    r"tiểu\s*tâm|tieu\s*tam|thời\s*sự|thoi\s*su|tin\s*tức|tin\s*tuc|bản\s*tin|"
    r"truyện\s*ma|truyện\s*đêm|đọc\s*truyện|phim\s*ngắn|tập\s*\d+|full\s*bộ|"
    r"thuyết\s*minh|lồng\s*tiếng|reaction|podcast|interview|phỏng\s*vấn|"
    r"gameplay|walkthrough|highlights|bóng\s*đá|trực\s*tiếp)\b",
    _RE.I
)

_VN_UNACCENTED_KW = _RE.compile(
    r"\b(nhac\s*viet|bolero|tru\s*tinh|que\s*huong|cai\s*luong|lien\s*khuc|tinh\s*khuc|"
    r"manh\s*dinh|che\s*linh|tuan\s*vu|khanh\s*ly|le\s*quyen|bang\s*kieu|nhu\s*quynh|"
    r"dan\s*nguyen|quang\s*le|ngoc\s*son|duy\s*khanh|thanh\s*tuyen|giao\s*linh|huong\s*lan|"
    r"hoang\s*dung|my\s*tam|dam\s*vinh\s*hung|hong\s*nhung|my\s*linh|thanh\s*lam|"
    r"trinh\s*cong\s*son|vu\s*thanh\s*an|ngo\s*thuy\s*mien|lam\s*phuong|chuyen\s*gian)\b",
    _RE.I
)

_INSTRUMENTAL_KW = _RE.compile(
    r"\b(orchestra|symphony|philharmonic|instrumental|relaxing\s*instrumental|classic\s*dream|"
    r"paul\s*mauriat|richard\s*clayderman|kenny\s*g|yanni|secret\s*garden|bandari|vangelis|"
    r"kitaro|james\s*last|mantovani|francis\s*goya|fausto\s*papetti|acker\s*bilk|shadows|"
    r"rondò\s*veneziano|rondo\s*veneziano|andre\s*rieu|andré\s*rieu|yo-yo\s*ma|enya|"
    r"hoa\s*tau|hòa\s*tấu|khong\s*loi|không\s*lời|độc\s*tấu|doc\s*tau|giao\s*huong|giao\s*hưởng|"
    r"piano\s*solo|guitar\s*solo|saxophone\s*solo|violin\s*solo|sáo\s*trúc|đàn\s*bầu|đàn\s*tranh)\b",
    _RE.I
)

_ROCK_BALLAD_KW = _RE.compile(
    r"\b(rock|metal|hard\s*rock|classic\s*rock|punk|grunge|alternative|"
    r"scorpions|guns\s*n|metallica|bon\s*jovi|queen|eagles|deep\s*purple|pink\s*floyd|"
    r"led\s*zeppelin|ac/dc|aerosmith|dire\s*straits|def\s*leppard|whitesnake|europe|"
    r"skid\s*row|nirvana|linkin\s*park|green\s*day|u2|cranberries|bryan\s*adams|"
    r"rod\s*stewart|phil\s*collins|eric\s*clapton|gary\s*moore|santana|journey|"
    r"foreigner|toto|styx|boston|kansas|chicago|police|sting|genesis|"
    r"michael\s*learns\s*to\s*rock|mltr|steelheart|firehouse|warrant|poison|cinderella)\b",
    _RE.I
)

_DISCO_DANCE_KW = _RE.compile(
    r"\b(disco|euro\s*disco|italo\s*disco|eurodance|dance|synthpop|80s\s*pop|remix|club|"
    r"modern\s*talking|c\.c\.\s*catch|cc\s*catch|sandra|boney\s*m|abba|bad\s*boys\s*blue|"
    r"joy|fancy|silent\s*circle|alphaville|pet\s*shop\s*boys|depeche\s*mode|erasure|"
    r"a-ha|aha|rick\s*astley|kylie\s*minogue|madonna|michael\s*jackson|bee\s*gees|"
    r"village\s*people|donna\s*summer|gloria\s*gaynor|laura\s*branigan|irene\s*cara|"
    r"baltimora|gazebo|savage|ken\s*laszlo|radiorama|scotch|valerie\s*dore|sabrina|"
    r"ace\s*of\s*base|haddaway|la\s*bouche|corona|snap|2\s*unlimited|aqua|vengaboys|"
    r"britney\s*spears|backstreet\s*boys|nsync|westlife|boyzone|take\s*that|spice\s*girls)\b",
    _RE.I
)

_VN_REMIX_DANCE_KW = _RE.compile(
    r"\b(remix|vinahouse|nonstop|dj|club|edm|dance|lofi\s*chill|anh\s*yêu\s*vội\s*thế)\b",
    _RE.I
)

_VN_TRINH_PRE75_KW = _RE.compile(
    r"\b(khánh\s*ly|khanh\s*ly|trịnh\s*công\s*sơn|trinh\s*cong\s*son|tuấn\s*ngọc|tuan\s*ngoc|"
    r"lệ\s*thu|le\s*thu|sĩ\s*phú|si\s*phu|thái\s*thanh|thai\s*thanh|hồng\s*nhung|hong\s*nhung|"
    r"bằng\s*kiều|bang\s*kieu|quang\s*dũng|quang\s*dung|trần\s*thu\s*hà|ngọc\s*lan|ngoc\s*lan)\b",
    _RE.I
)

_YT_RADIO_POOL_CACHE = {}
_HDD_MEM_POOL = {"songs": [], "ts": 0}
_USER_SESSION_SEEN = {}  # {uname: {"yt": [vid...], "hdd": [raw_id...]}}

def _mark_session_seen(u, kind, raw_ids):
    uname = _clean_uname(u)
    st = _USER_SESSION_SEEN.setdefault(uname, {"yt": [], "hdd": []})
    lst = st.setdefault(kind, [])
    for rid in raw_ids:
        if not rid:
            continue
        if rid in lst:
            lst.remove(rid)
        lst.append(rid)
    if len(lst) > 250:
        del lst[:-250]

def _get_session_seen_set(u, kind):
    uname = _clean_uname(u)
    return set((_USER_SESSION_SEEN.get(uname) or {}).get(kind) or [])

def _clear_session_seen(u, kind):
    uname = _clean_uname(u)
    if uname in _USER_SESSION_SEEN:
        _USER_SESSION_SEEN[uname][kind] = []

def _has_vietnamese(s):
    return bool(_VN_CHARS_RE.search(str(s or "")))

def _is_non_music_junk(title, artist=""):
    return bool(_NON_MUSIC_JUNK_RE.search(f"{title} {artist}"))

def _is_ytm_track(vid):
    tu = str(_YTM_THUMB.get(vid) or "")
    if "googleusercontent.com" in tu or "ggpht.com" in tu:
        return True
    s = _YL.get(vid) or {}
    if s.get("isVideo") == "true" or "[Video]" in str(s.get("title") or ""):
        return False
    if vid in _YTM_THUMB:
        return True
    return False

def _parse_dur_str(ds):
    parts = [int(x) for x in str(ds or "").split(":") if x.strip().isdigit()]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 240

def _is_hdd_vietnamese_song(d):
    t_str = f"{d.get('title','')} {d.get('artist','')} {d.get('album','')} {d.get('genre','')} {d.get('path','')}"
    return _has_vietnamese(t_str) or bool(_VN_UNACCENTED_KW.search(t_str))

def _is_hdd_instrumental(d):
    t_str = f"{d.get('title','')} {d.get('artist','')} {d.get('album','')} {d.get('genre','')} {d.get('path','')}"
    return bool(_INSTRUMENTAL_KW.search(t_str))

def _get_hdd_mood_cluster(d, is_vn):
    if _is_hdd_instrumental(d):
        return "instrumental"
    t_str = f"{d.get('title','')} {d.get('artist','')} {d.get('album','')} {d.get('genre','')} {d.get('path','')}"
    if is_vn:
        if _VN_REMIX_DANCE_KW.search(t_str): return "vn_remix"
        if _VN_TRINH_PRE75_KW.search(t_str): return "vn_trinh_lyric"
        return "vn_bolero_gold"
    else:
        if _ROCK_BALLAD_KW.search(t_str): return "en_rock"
        if _DISCO_DANCE_KW.search(t_str): return "en_disco_pop"
        return "en_pop_ballad"

def _get_hdd_folder_dir(d):
    p = str(d.get("path") or "").strip()
    return p.rsplit("/", 1)[0].lower() if "/" in p else ""

def _get_hdd_orig_album_key(d):
    raw_sid = _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(d.get("id") or ""))
    al_id = _ART_MAP.get(raw_sid) or _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(d.get("albumId") or d.get("parent") or ""))
    if al_id and al_id != raw_sid:
        return str(al_id).lower()
    return _get_hdd_folder_dir(d)

def _fetch_pure_ytm_pool(seed_vid, seed_title, seed_artist, is_vn_seed, pool_limit=48):
    out = []
    seen = {seed_vid}

    def _add_ytm_item(vid, tit, art, dur_s, thumb_u):
        if not vid or vid in seen or not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid):
            return
        if not tit or _is_non_music_junk(tit, art):
            return
        item_is_vn = _has_vietnamese(tit) or _has_vietnamese(art)
        if not is_vn_seed and item_is_vn:
            return
        if is_vn_seed and not item_is_vn and len(out) < 25:
            return
        if dur_s < 65 or dur_s > 900:
            return
        seen.add(vid)
        if thumb_u and "ytimg.com" in thumb_u.lower():
            return
        if thumb_u and ("googleusercontent.com" in thumb_u.lower() or "ggpht.com" in thumb_u.lower()):
            _YTM_THUMB[vid] = thumb_u
        sd = _make_song(vid, tit, art, tit, str(dur_s), is_vid=False, thumb_url=thumb_u)
        if sd:
            out.append(sd)

    def _task_radio():
        try:
            pl_body = _J.dumps({
                "context": {
                    "client": {
                        "clientName": "WEB_REMIX",
                        "clientVersion": "1.20260101.01.00",
                        "hl": "vi" if is_vn_seed else "en",
                        "gl": "VN" if is_vn_seed else "US"
                    }
                },
                "videoId": seed_vid,
                "playlistId": f"RDAMVM{seed_vid}",
                "isAudioOnly": True
            }).encode("utf-8")
            req = _U.Request(
                "https://music.youtube.com/youtubei/v1/next?prettyPrint=false",
                data=pl_body,
                headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0", "Origin": "https://music.youtube.com", "Referer": "https://music.youtube.com/"}
            )
            with _U.urlopen(req, timeout=3.0, context=_CTX) as r:
                data = _J.loads(r.read().decode("utf-8", "ignore"))
                def _walk_ytm(node):
                    if isinstance(node, dict):
                        if "playlistPanelVideoRenderer" in node:
                            pvr = node["playlistPanelVideoRenderer"]
                            v_id = str(pvr.get("videoId") or "")
                            t_runs = (pvr.get("title") or {}).get("runs") or []
                            t_str = "".join(str(x.get("text") or "") for x in t_runs).strip()
                            b_runs = (pvr.get("longBylineText") or pvr.get("shortBylineText") or {}).get("runs") or []
                            a_str = str(b_runs[0].get("text") or "YouTube Music").strip() if b_runs else "YouTube Music"
                            l_runs = (pvr.get("lengthText") or {}).get("runs") or []
                            d_sec = _parse_dur_str(l_runs[0].get("text") if l_runs else "4:00")
                            thumbs = ((pvr.get("thumbnail") or {}).get("thumbnails") or [])
                            t_url = str(thumbs[-1].get("url") or "") if thumbs else ""
                            _add_ytm_item(v_id, t_str, a_str, d_sec, t_url)
                        for val in node.values():
                            _walk_ytm(val)
                    elif isinstance(node, list):
                        for item in node:
                            _walk_ytm(item)
                _walk_ytm(data)
        except Exception:
            pass

    def _task_artist_songs():
        try:
            clean_art = _RE.sub(r"(?i)\b(official|topic|vevo|channel|music|band)\b", "", str(seed_artist or "")).strip()
            q_s = f"{clean_art} tuyển chọn bài hát hay nhất" if is_vn_seed else f"{clean_art} best songs hits"
            for s_item in (_ytm_api_search(q_s, limit=24) or []):
                v_id = str(s_item.get("id") or "")
                t_str = str(s_item.get("title") or "")
                a_str = str(s_item.get("artist") or "")
                d_sec = int(s_item.get("duration") or 240) if str(s_item.get("duration", "")).isdigit() else 240
                t_url = str(_YTM_THUMB.get(v_id) or "")
                _add_ytm_item(v_id, t_str, a_str, d_sec, t_url)
        except Exception:
            pass

    f1 = _REQ_POOL.submit(_task_radio)
    f2 = _REQ_POOL.submit(_task_artist_songs)
    try: f1.result(timeout=3.2)
    except Exception: pass
    try: f2.result(timeout=3.2)
    except Exception: pass
    return out[:pool_limit]

def _fetch_pure_yt_video_pool(seed_vid, seed_title, seed_artist, is_vn_seed, pool_limit=48):
    out = []
    seen = {seed_vid}

    def _add_yt_vid_item(vid, tit, art, dur_s):
        if not vid or vid in seen or not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid):
            return
        if not tit or _is_non_music_junk(tit, art):
            return
        item_is_vn = _has_vietnamese(tit) or _has_vietnamese(art)
        if not is_vn_seed and item_is_vn:
            return
        if is_vn_seed and not item_is_vn and len(out) < 25:
            return
        if dur_s < 65 or dur_s > 3600:
            return
        seen.add(vid)
        sd = _make_song(vid, tit, art, tit, str(dur_s), is_vid=True)
        if sd:
            out.append(sd)

    hl_code = "vi-VN,vi;q=0.9" if is_vn_seed else "en-US,en;q=0.9"
    gl_param = "VN" if is_vn_seed else "US"
    try:
        u_mix = f"https://www.youtube.com/watch?v={seed_vid}&list=RD{seed_vid}&hl={'vi' if is_vn_seed else 'en'}&gl={gl_param}"
        req = _U.Request(u_mix, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept-Language": hl_code})
        with _U.urlopen(req, timeout=3.2, context=_CTX) as r:
            html = r.read().decode("utf-8", "ignore")
            m = _RE.search(r"var ytInitialData\s*=\s*(\{.*?\});</script>", html)
            if m:
                data = _J.loads(m.group(1))
                def _walk_yt_watch(node):
                    if isinstance(node, dict):
                        for k_rend in ("playlistPanelVideoRenderer", "compactVideoRenderer", "lockupViewModel"):
                            if k_rend in node:
                                rv = node[k_rend]
                                v_id = str(rv.get("videoId") or rv.get("contentId") or "")
                                t_runs = (rv.get("title") or {}).get("runs") or []
                                t_str = "".join(str(x.get("text") or "") for x in t_runs).strip() or str((rv.get("title") or {}).get("simpleText") or "")
                                b_runs = (rv.get("longBylineText") or rv.get("shortBylineText") or {}).get("runs") or []
                                a_str = str(b_runs[0].get("text") or "YouTube").strip() if b_runs else "YouTube"
                                l_txt = str((rv.get("lengthText") or {}).get("simpleText") or "")
                                if not l_txt and (rv.get("lengthText") or {}).get("runs"):
                                    l_txt = str(rv["lengthText"]["runs"][0].get("text") or "")
                                if l_txt:
                                    _add_yt_vid_item(v_id, t_str, a_str, _parse_dur_str(l_txt))
                        for val in node.values():
                            _walk_yt_watch(val)
                    elif isinstance(node, list):
                        for item in node:
                            _walk_yt_watch(item)
                _walk_yt_watch(data)
    except Exception:
        pass

    if len(out) < 30:
        clean_art = _RE.sub(r"(?i)\b(official|topic|vevo|channel|music)\b", "", str(seed_artist or "")).strip()
        q_fb = f"{clean_art} {seed_title[:25]} music" if not is_vn_seed else f"{clean_art} nhạc hay nhất"
        try:
            for v_item in (_yt_web_search(q_fb, "") or []):
                v_id = str(v_item.get("id") or "")
                t_str = str(v_item.get("title") or "")
                a_str = str(v_item.get("artist") or "")
                d_sec = int(v_item.get("duration") or 240) if str(v_item.get("duration", "")).isdigit() else 240
                _add_yt_vid_item(v_id, t_str, a_str, d_sec)
        except Exception:
            pass
    return out[:pool_limit]

def _refresh_yt_pool_bg(v, seed_tit, seed_art, is_vn_seed, is_ytm):
    try:
        new_p = _fetch_pure_ytm_pool(v, seed_tit, seed_art, is_vn_seed, 50) if is_ytm else _fetch_pure_yt_video_pool(v, seed_tit, seed_art, is_vn_seed, 50)
        if len(new_p) >= 10:
            old_p = (_YT_RADIO_POOL_CACHE.get(v) or ([], 0))[0]
            merged = list(new_p)
            seen_ids = {x.get("id") for x in merged}
            for ox in old_p:
                if ox.get("id") not in seen_ids:
                    seen_ids.add(ox.get("id"))
                    merged.append(ox)
            _YT_RADIO_POOL_CACHE[v] = (merged[:80], _TM.time() + 3600)
    except Exception:
        pass

def _get_yt_next_batch(u, vid, count=19, exclude_seen=True):
    clean_v = _RE.sub(r"^(hdd\d*_|yt\d*_|al_|trk_)+", "", str(vid or "").strip())
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", clean_v)
    v = m.group(1) if m else clean_v

    seed_s = _YL.get(v) or _ensure_vid_meta(v) or _make_song(v, v, "YouTube", v, "240")
    seed_tit = str(seed_s.get("title") or v)
    seed_art = str(seed_s.get("artist") or "YouTube")
    is_vn_seed = _has_vietnamese(seed_tit) or _has_vietnamese(seed_art)
    is_ytm = _is_ytm_track(v)

    now_t = _TM.time()
    seen_set = _get_session_seen_set(u, "yt") if exclude_seen else set()
    seen_set.add(v)

    if v in _YT_RADIO_POOL_CACHE and len(_YT_RADIO_POOL_CACHE[v][0]) >= 12:
        pool_tracks = list(_YT_RADIO_POOL_CACHE[v][0])
        if _YT_RADIO_POOL_CACHE[v][1] < now_t + 3300:
            _DL_POOL.submit(_refresh_yt_pool_bg, v, seed_tit, seed_art, is_vn_seed, is_ytm)
    else:
        pool_tracks = _fetch_pure_ytm_pool(v, seed_tit, seed_art, is_vn_seed, 48) if is_ytm else _fetch_pure_yt_video_pool(v, seed_tit, seed_art, is_vn_seed, 48)
        _YT_RADIO_POOL_CACHE[v] = (list(pool_tracks), now_t + 3600)

    fresh_tracks = [x for x in pool_tracks if x.get("id") not in seen_set]
    # Neu Pool hien tai bi trung nhieu voi cac bai vua nghe -> Goi nong them 1 luong moi tu chinh bai hat giong `v`!
    if len(fresh_tracks) < count:
        more_tracks = _fetch_pure_ytm_pool(v, seed_tit, seed_art, is_vn_seed, 48) if is_ytm else _fetch_pure_yt_video_pool(v, seed_tit, seed_art, is_vn_seed, 48)
        cur_ids = {x.get("id") for x in fresh_tracks}
        for mt in more_tracks:
            if mt.get("id") not in seen_set and mt.get("id") not in cur_ids:
                fresh_tracks.append(mt)
                cur_ids.add(mt.get("id"))
        if more_tracks:
            _YT_RADIO_POOL_CACHE[v] = (list(more_tracks)[:70], now_t + 3600)

    _RND.shuffle(fresh_tracks)
    chosen = fresh_tracks[:count]
    if len(chosen) < count:
        # Fallback nhe neu qua it bai moi
        rem = [x for x in pool_tracks if x.get("id") != v and x.get("id") not in {c.get("id") for c in chosen}]
        _RND.shuffle(rem)
        chosen.extend(rem[:count - len(chosen)])

    _mark_session_seen(u, "yt", [v] + [c.get("id") for c in chosen])
    return seed_s, chosen

# 1. MO BAI YOUTUBE/YTMUSIC O HOME -> 20 BAI GON NHE (BAI CHON + 19 BAI MOI XAO TRON)
def _build_endless_yt_album(vid, req_album_id=None, uname="admin"):
    clean_v = _RE.sub(r"^(hdd\d*_|yt\d*_|al_|trk_)+", "", str(vid or "").strip())
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", clean_v)
    v = m.group(1) if m else clean_v

    seed_s, next_tracks = _get_yt_next_batch(uname, v, count=19, exclude_seen=False)
    seed_tit = str(seed_s.get("title") or v)
    seed_art = str(seed_s.get("artist") or "YouTube")
    seed_arid = str(seed_s.get("artistId") or _artist_id(seed_art))

    all_tracks = [dict(seed_s)] + [dict(x) for x in next_tracks if x.get("id") != v]
    total_dur = sum(int(x.get("duration") or 240) for x in all_tracks if str(x.get("duration", "")).isdigit())

    al_id_out = str(req_album_id or ("al_" + v))
    rt = _E.Element("subsonic-response", status="ok")
    al_el = _E.SubElement(
        rt, "album",
        id=al_id_out, parent=seed_arid, artistId=seed_arid, isDir="true",
        name=seed_tit, title=seed_tit, album=seed_tit, artist=seed_art,
        coverArt="yt36_trk_" + v, songCount=str(len(all_tracks)),
        duration=str(total_dur), created=str(seed_s.get("created") or _now_iso()), year="2026"
    )
    for idx, tr in enumerate(all_tracks, 1):
        tc = dict(tr)
        tc["track"] = str(idx)
        _E.SubElement(al_el, "song", **tc)
    return rt

def _get_cached_hdd_pool():
    now_t = _TM.time()
    if _HDD_MEM_POOL["songs"] and _HDD_MEM_POOL["ts"] > now_t:
        return list(_HDD_MEM_POOL["songs"])
    songs = _get_all_hdd_songs()
    if songs:
        _HDD_MEM_POOL["songs"] = songs
        _HDD_MEM_POOL["ts"] = now_t + 600
    return list(songs)

def _norm_hdd_song_node(d):
    sc = dict(d)
    raw_sid = _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(sc.get("id") or ""))
    raw_alid = _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(sc.get("albumId") or sc.get("parent") or raw_sid))
    raw_arid = _RE.sub(r"^(hdd\d*_|hdd_|ar_|ar-)+", "", str(sc.get("artistId") or "ar"))
    if raw_alid and raw_sid:
        _ART_MAP[raw_sid] = raw_alid
    sc["id"] = "hdd_" + raw_sid
    sc["albumId"] = "hdd_al_" + raw_sid
    sc["parent"] = "hdd_al_" + raw_sid
    sc["artistId"] = "hdd_" + raw_arid
    sc["coverArt"] = "hdd36_trk_" + raw_sid
    sc["isDir"] = "false"
    sc["type"] = "music"
    return sc

def _pick_hdd_next_batch(u, ref_s, count=19, exclude_seen=True, already_ids=None):
    all_hdd = _get_cached_hdd_pool()
    first_art = str(ref_s.get("artist") or "").strip().lower()
    first_folder = _get_hdd_folder_dir(ref_s)
    first_orig_alb = _get_hdd_orig_album_key(ref_s)
    seed_is_vn = _is_hdd_vietnamese_song(ref_s)
    seed_is_inst = _is_hdd_instrumental(ref_s)
    seed_mood = _get_hdd_mood_cluster(ref_s, seed_is_vn)

    ref_raw = _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(ref_s.get("id") or ""))
    skip_ids = set(already_ids or set())
    skip_ids.add(ref_raw)
    if exclude_seen:
        skip_ids |= _get_session_seen_set(u, "hdd")

    def _collect(skip_set):
        t1, t2, t3, t4 = [], [], [], []
        for hs in all_hdd:
            hs_raw = _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(hs.get("id") or ""))
            if not hs_raw or hs_raw in skip_set:
                continue
            hs_is_vn = _is_hdd_vietnamese_song(hs)
            if hs_is_vn != seed_is_vn:
                continue
            hs_is_inst = _is_hdd_instrumental(hs)
            if hs_is_inst != seed_is_inst:
                continue
            hs_art = str(hs.get("artist") or "").strip().lower()
            hs_folder = _get_hdd_folder_dir(hs)
            hs_orig_alb = _get_hdd_orig_album_key(hs)
            hs_mood = _get_hdd_mood_cluster(hs, hs_is_vn)
            if first_art and first_art not in ("unknown", "various artists", "va", "hdd artist") and hs_art == first_art:
                t1.append(hs)
            elif (first_orig_alb and hs_orig_alb == first_orig_alb) or (first_folder and hs_folder == first_folder):
                t2.append(hs)
            elif hs_mood == seed_mood:
                t3.append(hs)
            else:
                t4.append(hs)
        return t1, t2, t3, t4

    t1, t2, t3, t4 = _collect(skip_ids)
    # Neu da nghe sach het nhac cung gu trong HDD -> Tu dong reset lich su phien HDD de tiep tuc vong moi!
    if exclude_seen and (len(t1) + len(t2) + len(t3) + len(t4)) < min(5, count):
        _clear_session_seen(u, "hdd")
        base_skip = set(already_ids or set())
        base_skip.add(ref_raw)
        t1, t2, t3, t4 = _collect(base_skip)

    _RND.shuffle(t1); _RND.shuffle(t2); _RND.shuffle(t3); _RND.shuffle(t4)
    lead = (t1[:3] + t2[:3] + t3[:3])[:4]
    lead_ids = {_RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(x.get("id") or "")) for x in lead}
    _RND.shuffle(lead)
    rem = [x for x in (t1 + t2 + t3) if _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(x.get("id") or "")) not in lead_ids]
    _RND.shuffle(rem)
    chosen = (lead + rem)[:count]
    if len(chosen) < count:
        chosen.extend(t4[:count - len(chosen)])

    normed = [_norm_hdd_song_node(x) for x in chosen]
    _mark_session_seen(u, "hdd", [ref_raw] + [_RE.sub(r"^(hdd\d*_|hdd_)+", "", str(x.get("id") or "")) for x in normed])
    return normed

# 2. MO BAI HDD O HOME -> 20 BAI GON NHE (BAI CHON + 19 BAI HDD CUNG GU MOOD & NGON NGU)
def _build_endless_hdd_mix(req_id, uname="admin"):
    raw_id = _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-|trk_)+", "", str(req_id or "").strip())
    all_hdd = _get_cached_hdd_pool()

    album_tracks = []
    seed_song = None

    for hs in all_hdd:
        hs_raw = _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(hs.get("id") or ""))
        if hs_raw == raw_id:
            seed_song = dict(hs)
            break

    if not seed_song and _HDD and raw_id:
        try:
            hq = [x for x in _hdd_q([("id", raw_id)]) if x[0] != "f"]
            with _U.urlopen(_U.Request(f"{_HDD}/rest/getAlbum.view?{_ue(hq)}", headers={"User-Agent": "Resonus"}), timeout=2.5, context=_CTX) as r:
                hrt = _E.fromstring(r.read())
                if hrt.attrib.get("status") == "ok":
                    raw_alb_songs = [dict(x.attrib) for x in hrt.iter() if x.tag in ("song", "child", "entry") and x.attrib.get("isDir") != "true" and x.attrib.get("id")]
                    if raw_alb_songs:
                        seed_song = raw_alb_songs[0]
                        album_tracks = [_norm_hdd_song_node(ras) for ras in raw_alb_songs]
        except Exception:
            pass

    if not album_tracks and not seed_song and raw_id:
        d_single = _fetch_single_hdd_meta(raw_id)
        if d_single and d_single.get("id"):
            seed_song = dict(d_single)

    if seed_song and not album_tracks:
        album_tracks = [_norm_hdd_song_node(seed_song)]

    if not album_tracks and all_hdd:
        picked = list(all_hdd)
        _RND.shuffle(picked)
        seed_song = dict(picked[0])
        album_tracks = [_norm_hdd_song_node(seed_song)]

    if not album_tracks:
        return None

    ref_s = seed_song if seed_song else album_tracks[0]
    first_s = album_tracks[0]
    seen_sids = {_RE.sub(r"^(hdd\d*_|hdd_)+", "", str(x.get("id") or "")) for x in album_tracks}
    extra_needed = max(0, 20 - len(album_tracks))

    if extra_needed > 0:
        album_tracks.extend(_pick_hdd_next_batch(uname, ref_s, count=extra_needed, exclude_seen=False, already_ids=seen_sids))

    total_dur = sum(int(x.get("duration") or 240) for x in album_tracks if str(x.get("duration", "")).isdigit())
    first_raw = _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(first_s.get("id") or raw_id))
    tit_out = str(first_s.get("title") or first_s.get("album") or "HDD Lossless")
    art_out = str(first_s.get("artist") or "HDD Artist")
    arid_out = str(first_s.get("artistId") or "hdd_ar")

    rt = _E.Element("subsonic-response", status="ok")
    al_el = _E.SubElement(
        rt, "album",
        id=str(req_id), parent=arid_out, artistId=arid_out, isDir="true",
        name=tit_out, title=tit_out, album=tit_out, artist=art_out,
        coverArt="hdd36_trk_" + first_raw, songCount=str(len(album_tracks)),
        duration=str(total_dur), created="2026-01-01T00:00:00.000Z", year="2026"
    )
    for idx, tr in enumerate(album_tracks, 1):
        tc = dict(tr)
        tc["track"] = str(idx)
        _E.SubElement(al_el, "song", **tc)
    return rt

# 3. BOM THEM 20 BAI MOI LIEN TUC KHONG TRUNG LAP KHI WAVIO GOI AUTOPLAY / RADIO (getSimilarSongs / getSimilarSongs2 / getRandomSongs)
def _get_similar_songs_xml_v183(uname, sid, count=20, tag_name="similarSongs2"):
    s_str = str(sid or "").strip()
    cnt = max(10, min(int(count or 20), 50))
    rt = _E.Element("subsonic-response", status="ok")
    sim_el = _E.SubElement(rt, tag_name)

    if s_str.startswith("hdd"):
        raw_id = _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-|trk_)+", "", s_str)
        ref_s = None
        for hs in _get_cached_hdd_pool():
            if _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(hs.get("id") or "")) == raw_id:
                ref_s = dict(hs)
                break
        if not ref_s:
            ref_s = _fetch_single_hdd_meta(raw_id) or {"id": s_str}
        # Chi tra ve 20 bai HDD MOI CHUA PHAT trong phien (Bo qua chinh bai dang phat!)
        next_hdd = _pick_hdd_next_batch(uname, ref_s, count=cnt, exclude_seen=True)
        for tr in next_hdd:
            _E.SubElement(sim_el, "song", **dict(tr))
        return rt

    clean_v = _RE.sub(r"^(hdd\d*_|yt\d*_|al_|trk_)+", "", s_str)
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", clean_v)
    if not m:
        return rt
    v = m.group(1)
    # Lay chinh bai cuoi `v` lam hat giong moi -> Sinh 20 bai YTMusic/YouTube MOI CHUA PHAT trong phien!
    _, next_yt = _get_yt_next_batch(uname, v, count=cnt, exclude_seen=True)
    for tr in next_yt:
        _E.SubElement(sim_el, "song", **dict(tr))
    return rt

def _build_random_hdd_songs_as_albums(sz=24, tag_name="albumList2"):
    rt = _E.Element("subsonic-response", status="ok")
    al_el = _E.SubElement(rt, tag_name)
    pool = _get_cached_hdd_pool()
    if not pool:
        return rt
    _RND.shuffle(pool)
    child_tag = "album" if "2" in tag_name else "child"
    seen = set()
    cnt = 0
    for hs in pool:
        if cnt >= sz:
            break
        raw_sid = _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(hs.get("id") or ""))
        if not raw_sid or raw_sid in seen:
            continue
        seen.add(raw_sid)
        raw_alid = _RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-)+", "", str(hs.get("albumId") or hs.get("parent") or raw_sid))
        raw_arid = _RE.sub(r"^(hdd\d*_|hdd_|ar_|ar-)+", "", str(hs.get("artistId") or "ar"))
        if raw_alid and raw_sid:
            _ART_MAP[raw_sid] = raw_alid
        tit = str(hs.get("title") or hs.get("name") or "HDD Song")
        art = str(hs.get("artist") or "HDD Artist")
        dur = str(hs.get("duration") or "240") if str(hs.get("duration", "")).isdigit() else "240"
        yr = str(hs.get("year") or "2026") if str(hs.get("year", "")).isdigit() else "2026"
        nd = {
            "id": "hdd_al_" + raw_sid,
            "parent": "hdd_" + raw_arid,
            "artistId": "hdd_" + raw_arid,
            "isDir": "true",
            "title": tit,
            "name": tit,
            "album": tit,
            "artist": art,
            "coverArt": "hdd36_trk_" + raw_sid,
            "songCount": "20",
            "duration": dur,
            "created": str(hs.get("created") or "2026-01-01T00:00:00.000Z"),
            "year": yr
        }
        _E.SubElement(al_el, child_tag, **nd)
        cnt += 1
    return rt

def _get_smart_random_songs_v183(uname, count=20):
    p = _get_u_prof(_clean_uname(uname))
    lp_info = p.get("last_play") or {}
    last_id = str(lp_info.get("id") or "").strip()
    if last_id:
        return _get_similar_songs_xml_v183(uname, last_id, count=count, tag_name="randomSongs")
    # Neu user chua phat bai nao -> Lay ngau nhien 20 bai HDD
    rt = _E.Element("subsonic-response", status="ok")
    rnd_el = _E.SubElement(rt, "randomSongs")
    pool = _get_cached_hdd_pool()
    _RND.shuffle(pool)
    for hs in pool[:count]:
        _E.SubElement(rnd_el, "song", **_norm_hdd_song_node(hs))
    return rt

_get_similar_songs_xml = lambda sid, count=20, tag_name="similarSongs2": _get_similar_songs_xml_v183("admin", sid, count, tag_name)

@app.middleware("http")
async def _k18_dynamic_radio_and_hdd_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"):
        return await call_next(req)
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi); fv = qd.get("f", "").lower()
    js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    if not _check_auth(qd):
        return await call_next(req)

    uname = _clean_uname(qd.get("u"))
    lp = _A.get_running_loop()

    # Ghi nhan bai dang phat vao bo nho phien de khong bao gio lap lai khi Autoplay bom them 20 bai moi!
    if "/stream" in pl or "/download" in pl:
        sid = str(qd.get("id") or "").strip()
        rng = req.headers.get("range") or req.headers.get("Range") or ""
        if sid and qd.get("preload") != "1" and ((not rng) or rng.startswith("bytes=0-")):
            if sid.startswith("hdd"):
                _mark_session_seen(uname, "hdd", [_RE.sub(r"^(hdd\d*_|hdd_|al_|al-|mf-|trk_)+", "", sid)])
            else:
                _mark_session_seen(uname, "yt", [_RE.sub(r"^(yt\d*_|al_|trk_)+", "", sid)])

    if ("/getalbum" in pl and "getalbumlist" not in pl) or "/getmusicdirectory" in pl:
        aid = str(qd.get("id") or "").strip()
        if aid and not aid.startswith("pl_"):
            if aid.startswith("hdd"):
                rt = await lp.run_in_executor(_REQ_POOL, _build_endless_hdd_mix, aid, uname)
                if rt is not None:
                    if "/getmusicdirectory" in pl:
                        for x in rt.iter():
                            if x.tag == "album": x.tag = "directory"
                            elif x.tag == "song": x.tag = "child"
                    return _fmt(rt, js, cb)
            else:
                clean_v = _RE.sub(r"^(yt\d*_|al_|trk_)+", "", aid)
                if _RE.match(r"^[A-Za-z0-9_-]{11}$", clean_v):
                    rt = await lp.run_in_executor(_REQ_POOL, _build_endless_yt_album, clean_v, aid, uname)
                    if "/getmusicdirectory" in pl:
                        for x in rt.iter():
                            if x.tag == "album": x.tag = "directory"
                            elif x.tag == "song": x.tag = "child"
                    return _fmt(rt, js, cb)

    if "getsimilarsongs" in pl:
        sid = str(qd.get("id") or "").strip()
        cnt = int(qd.get("count") or 20) if str(qd.get("count", "")).isdigit() else 20
        tg = "similarSongs2" if "2" in pl else "similarSongs"
        if sid:
            rt = await lp.run_in_executor(_REQ_POOL, _get_similar_songs_xml_v183, uname, sid, cnt, tg)
            return _fmt(rt, js, cb)

    # Tab "Random" tren Wavio (ke ben Random songs) -> Chi tra ve cac bai hat ngau nhien 100% tu kho o cung HDD!
    if "getalbumlist" in pl and str(qd.get("type") or "").strip().lower() == "random":
        sz = int(qd.get("size") or 24) if str(qd.get("size", "")).isdigit() else 24
        tg = "albumList2" if "2" in pl else "albumList"
        rt = await lp.run_in_executor(_REQ_POOL, _build_random_hdd_songs_as_albums, sz, tg)
        resp = _fmt(rt, js, cb)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return resp

    if "getrandomsongs" in pl and not qd.get("genre") and not qd.get("fromYear"):
        cnt = int(qd.get("size") or 20) if str(qd.get("size", "")).isdigit() else 20
        rt = await lp.run_in_executor(_REQ_POOL, _get_smart_random_songs_v183, uname, cnt)
        return _fmt(rt, js, cb)

    return await call_next(req)

_DL_POOL.submit(_get_cached_hdd_pool)
_SCACHE.clear()

# --- K19: V1.8.7 STRICT SOURCE PREFIX BADGES ([HDD] / [YTM] / [YT]) ---
_PFX_CLEAN_RE = _RE.compile(r"^\s*\[(HDD|YTM|YT)\]\s*", _RE.I)

# Don sach cac video YouTube (ytimg.com) bi luu nham trong _YTM_THUMB tu cac ban truoc
for _k_ytm, _v_ytm in list(_YTM_THUMB.items()):
    if "ytimg.com" in str(_v_ytm or "").lower():
        _YTM_THUMB.pop(_k_ytm, None)

def _is_ytm_track(vid):
    tu = str(_YTM_THUMB.get(vid) or "").lower()
    if not tu or "ytimg.com" in tu:
        return False
    if "googleusercontent.com" in tu or "ggpht.com" in tu:
        return True
    return False

def _detect_source_prefix(sid, ca=""):
    s = str(sid or "").strip()
    c = str(ca or "").strip()
    if s.startswith("hdd") or c.startswith("hdd"):
        return "[HDD] "
    raw_v = _RE.sub(r"^(yt\d*_|al_|trk_)+", "", s)
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", raw_v)
    vid = m.group(1) if m else raw_v
    if vid and _is_ytm_track(vid):
        return "[YTM] "
    return "[YT] "

def _apply_src_pfx(val, pfx):
    s = _PFX_CLEAN_RE.sub("", str(val or "")).strip()
    return f"{pfx}{s}" if s else val

_orig_fmt_k16_for_k19 = _orig_fmt_k11
def _patched_fmt_k19(rt, js, cb=None):
    for x in rt.iter():
        a = x.attrib
        sid = str(a.get("id") or "")
        ca = str(a.get("coverArt") or "")
        if not sid or sid.startswith("pl_") or sid.startswith("upl_") or sid.startswith("ar_"):
            continue
        if x.tag in ("song", "child", "entry") and a.get("isDir") != "true":
            pfx = _detect_source_prefix(sid, ca)
            if a.get("title"):
                a["title"] = _apply_src_pfx(a["title"], pfx)
            if a.get("name"):
                a["name"] = _apply_src_pfx(a["name"], pfx)
            if a.get("album"):
                a["album"] = _apply_src_pfx(a["album"], pfx)
        elif x.tag in ("album", "directory") or (x.tag == "child" and a.get("isDir") == "true"):
            pfx = _detect_source_prefix(sid, ca)
            if a.get("name"):
                a["name"] = _apply_src_pfx(a["name"], pfx)
            if a.get("title"):
                a["title"] = _apply_src_pfx(a["title"], pfx)
            if a.get("album"):
                a["album"] = _apply_src_pfx(a["album"], pfx)
    return _orig_fmt_k16_for_k19(rt, js, cb)

_orig_fmt_k11 = _patched_fmt_k19
_SCACHE.clear()


# --- K20: V1.8.8 INSTANT-NEXT ROLLING ARTWORK PREFETCH (NEXT-3 RAM CACHE + ANTI-404) ---
_NEXT_ART_MAP = {}
_PREFETCH_ART_POOL = _CF.ThreadPoolExecutor(max_workers=2)

# 1. Noi thoi gian cho tai anh (1.8s) + tu thu lai de bam Next dot ngot khong bi rot 404
def _fetch_yt_500_vid(vid):
    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", str(vid or "")):
        return None
    if vid in _YTM_THUMB:
        tu = _fix_url_500(_YTM_THUMB[vid])
        d = _dl_fast(tu, 300, 1.8)
        if d:
            if ("googleusercontent.com" in tu or "ggpht.com" in tu) and d.startswith(b"\xff\xd8"):
                return d
            jpg = _crop_500_square(d, "hq43" if "hqdefault" in tu else "square")
            if jpg:
                return jpg

    for _attempt in range(2):
        d_hq = _dl_fast(f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg", 400, 1.8)
        if d_hq:
            jpg = _crop_500_square(d_hq, "hq43")
            if jpg:
                return jpg

    d_mq = _dl_fast(f"https://i.ytimg.com/vi/{vid}/mqdefault.jpg", 300, 1.5)
    if d_mq:
        return _crop_500_square(d_mq, "maxres")
    return None

def _prefetch_cids_quiet(cids):
    for cid in cids:
        if not cid:
            continue
        try:
            kind, k_id, _ = _norm_art_key(cid)
            if f"{kind}_{k_id}" not in _ART_RAM:
                _get_art_600(cid)
        except Exception:
            pass

# 2. Ghi nho thu tu bai hat trong Album / Queue / Radio de biet truoc 3 bai ke tiep
_orig_fmt_k19_for_k20 = _orig_fmt_k11
def _patched_fmt_k20(rt, js, cb=None):
    resp = _orig_fmt_k19_for_k20(rt, js, cb)
    try:
        seq = []
        for x in rt.iter():
            a = x.attrib
            if x.tag in ("song", "child", "entry") and a.get("isDir") != "true":
                ca = str(a.get("coverArt") or a.get("id") or "").strip()
                sid = str(a.get("id") or ca).strip()
                if ca and sid:
                    _, k_id, _ = _norm_art_key(sid)
                    seq.append((k_id, ca))
        if len(seq) >= 2:
            for i in range(len(seq) - 1):
                _NEXT_ART_MAP[seq[i][0]] = [seq[j][1] for j in range(i + 1, min(i + 4, len(seq)))]
            if len(_NEXT_ART_MAP) > 600:
                for old_k in list(_NEXT_ART_MAP.keys())[:200]:
                    _NEXT_ART_MAP.pop(old_k, None)
        # Nap nhe 3 bai dau tien cua danh sach vua mo vao RAM
        if seq:
            _PREFETCH_ART_POOL.submit(_prefetch_cids_quiet, [x[1] for x in seq[:3]])
    except Exception:
        pass
    return resp

_orig_fmt_k11 = _patched_fmt_k20

# 3. Khi bai hien tai phat on dinh duoc 1.0 giay -> Goi dau san anh cua 3 bai ke tiep vao RAM!
@app.middleware("http")
async def _k20_next_art_prefetch_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if pl.startswith("/rest/") and ("/stream" in pl or "/download" in pl):
        qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
        qd = dict(qi)
        sid = str(qd.get("id") or "").strip()
        rng = req.headers.get("range") or req.headers.get("Range") or ""
        if sid and qd.get("preload") != "1" and ((not rng) or rng.startswith("bytes=0-")):
            try:
                _, cur_k, _ = _norm_art_key(sid)
                nxt_list = list(_NEXT_ART_MAP.get(cur_k) or [])
                if nxt_list:
                    t_pf = _TH.Timer(1.0, lambda lst=nxt_list: _PREFETCH_ART_POOL.submit(_prefetch_cids_quiet, lst))
                    t_pf.daemon = True
                    t_pf.start()
                    # K33 Turbo: gently pre-warm the 1st upcoming YouTube track audio on disk after 3s
                    _first_nxt = nxt_list[0]
                    if _first_nxt and not str(_first_nxt).lower().startswith("hdd"):
                        _mn = _RE.search(r"([A-Za-z0-9_-]{11})$", str(_first_nxt))
                        if _mn:
                            _nvid = _mn.group(1)
                            def _warm_nxt_aud(v=_nvid):
                                try:
                                    _act = sum(1 for _jv in list(_M4A_256_JOBS.values()) if isinstance(_jv, dict) and not _jv.get("d"))
                                    if _act < 2:
                                        _ens_m4a_256(v)
                                except Exception:
                                    pass
                            _ta = _TH.Timer(3.0, _warm_nxt_aud)
                            _ta.daemon = True
                            _ta.start()
            except Exception:
                pass
    return await call_next(req)

_SCACHE.clear()


# --- K21: V1.8.9 FIX [DS PHAT] YOUTUBE PLAYLIST PLAYBACK & HD 600x600 YOUTUBE COVER ART ---
_ART_DIR = "/data/art_cache_v37" if _OS.path.isdir("/data") else "/tmp/art_cache_v37"
_OS.makedirs(_ART_DIR, exist_ok=True)
_ART_RAM.clear()

# Giu lai cache anh HDD tu v36, chi tai lai anh YouTube/YTM o do phan giai HD 600x600
_YT_PL_TRACKS_CACHE = {}

def _fix_url_500(u):
    u = str(u or "").strip()
    if u.startswith("//"):
        u = "https:" + u
    if "yt3.ggpht.com" in u or "googleusercontent.com" in u:
        u = _RE.sub(r"=s\d+[^/]*$", "=s600-c-k-c0x00ffffff-no-rj", u)
        u = _RE.sub(r"=w\d+-h\d+[^/]*$", "=w600-h600-l92-rj", u)
    return u

def _crop_500_square(d, mode="square"):
    if not d or len(d) < 300:
        return None
    if mode == "square" and d.startswith(b"\xff\xd8"):
        return d

    if _HAS_PIL:
        try:
            im = _PIL_IMG.open(_IO.BytesIO(d)).convert("RGB")
            w, h = im.size
            if mode == "hq43" or (w == 480 and h == 360) or (w == 640 and h == 480):
                h_169 = int(w * 9 / 16)
                if h > h_169:
                    top = (h - h_169) // 2
                    im = im.crop((0, top, w, top + h_169))
                    w, h = im.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            im = im.crop((left, top, left + side, top + side))
            if side != 600:
                im = im.resize((600, 600), getattr(_PIL_IMG, "Resampling", _PIL_IMG).LANCZOS)
            buf = _IO.BytesIO()
            im.save(buf, format="JPEG", quality=90, optimize=True)
            out_b = buf.getvalue()
            if len(out_b) > 300:
                return out_b
        except Exception:
            pass

    try:
        vf = "crop=ih*9/16:ih*9/16:(iw-ih*9/16)/2:ih*7/32,scale=600:600" if mode == "hq43" else "crop=ih:ih:(iw-ih)/2:0,scale=600:600"
        p = _SP.run(
            ["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", "pipe:0", "-frames:v", "1", "-vf", vf, "-q:v", "2", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"],
            input=d, stdout=_SP.PIPE, stderr=_SP.DEVNULL, timeout=2.0
        )
        if p.returncode == 0 and len(p.stdout) > 300 and p.stdout.startswith(b"\xff\xd8"):
            return p.stdout
    except Exception:
        pass
    return d if d.startswith(b"\xff\xd8") else None

def _fetch_yt_500_vid(vid):
    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", str(vid or "")):
        return None

    # 1. YouTube Music anh vuong goc 600x600
    if vid in _YTM_THUMB:
        tu = _fix_url_500(_YTM_THUMB[vid])
        d = _dl_fast(tu, 400, 1.8)
        if d:
            if ("googleusercontent.com" in tu or "ggpht.com" in tu) and d.startswith(b"\xff\xd8"):
                return d
            jpg = _crop_500_square(d, "hq43" if "hqdefault" in tu else "maxres")
            if jpg:
                return jpg

    # 2. Uu tien maxresdefault.jpg (1280x720 -> cat vuong 720x720 -> 600x600 LANCZOS sac net!)
    d_max = _dl_fast(f"https://i.ytimg.com/vi/{vid}/maxresdefault.jpg", 6000, 1.2)
    if d_max and len(d_max) > 6000:
        jpg = _crop_500_square(d_max, "maxres")
        if jpg:
            return jpg

    # 3. Du phong sddefault.jpg (640x480 -> net hon hqdefault gap doi!)
    d_sd = _dl_fast(f"https://i.ytimg.com/vi/{vid}/sddefault.jpg", 4000, 1.2)
    if d_sd and len(d_sd) > 4000:
        jpg = _crop_500_square(d_sd, "hq43")
        if jpg:
            return jpg

    # 4. Du phong cuoi cung hqdefault.jpg (480x360)
    d_hq = _dl_fast(f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg", 400, 1.5)
    if d_hq:
        jpg = _crop_500_square(d_hq, "hq43")
        if jpg:
            return jpg
    return None

def _clean_pl_raw_id(pid):
    s = str(pid or "").strip()
    s = _RE.sub(r"^(yt\d*_|al_|trk_)+", "", s)
    if s.startswith("pl_"):
        s = s[3:]
    return s.strip()

def _fetch_yt_playlist_tracks(pid):
    raw_pl = _clean_pl_raw_id(pid)
    if not raw_pl:
        return []
    now_t = _TM.time()
    if raw_pl in _YT_PL_TRACKS_CACHE and _YT_PL_TRACKS_CACHE[raw_pl][1] > now_t:
        return list(_YT_PL_TRACKS_CACHE[raw_pl][0])

    tracks = []
    seen = set()

    def _push_tr(vid, tit, art, dur_s, thumb_u=""):
        if not vid or vid in seen or not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid):
            return
        seen.add(vid)
        is_ytm = bool(thumb_u and ("googleusercontent.com" in thumb_u.lower() or "ggpht.com" in thumb_u.lower()))
        if is_ytm:
            _YTM_THUMB[vid] = thumb_u
        sd = _make_song(vid, tit or vid, art or "YouTube", tit or vid, str(dur_s or 240), is_vid=(not is_ytm), thumb_url=(thumb_u if is_ytm else ""))
        if sd:
            tracks.append(sd)

    # A. Goi trang YouTube Playlist chinh thuc
    try:
        req = _U.Request(
            f"https://www.youtube.com/playlist?list={raw_pl}&hl=en",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept-Language": "en-US,en;q=0.9"}
        )
        with _U.urlopen(req, timeout=4.5, context=_CTX) as r:
            html = r.read().decode("utf-8", "ignore")
            m = _RE.search(r"var ytInitialData\s*=\s*(\{.*?\});</script>", html)
            if m:
                data = _J.loads(m.group(1))
                def _walk_pl(node):
                    if isinstance(node, dict):
                        if "playlistVideoRenderer" in node:
                            rv = node["playlistVideoRenderer"]
                            vid = str(rv.get("videoId") or "")
                            t_runs = (rv.get("title") or {}).get("runs") or []
                            tit = "".join(str(x.get("text") or "") for x in t_runs).strip() or str((rv.get("title") or {}).get("simpleText") or "")
                            b_runs = (rv.get("shortBylineText") or {}).get("runs") or []
                            art = str(b_runs[0].get("text") or "YouTube").strip() if b_runs else "YouTube"
                            dur_s = int(rv.get("lengthSeconds") or 0) if str(rv.get("lengthSeconds", "")).isdigit() else 0
                            if not dur_s:
                                l_txt = str((rv.get("lengthText") or {}).get("simpleText") or "")
                                dur_s = _parse_dur_str(l_txt) if l_txt else 240
                            _push_tr(vid, tit, art, dur_s)
                        for val in node.values():
                            _walk_pl(val)
                    elif isinstance(node, list):
                        for item in node:
                            _walk_pl(item)
                _walk_pl(data)
    except Exception:
        pass

    # B. Du phong YouTube Music Browse API (cho cac playlist OLAK / RDCLAK cua YTMusic)
    if not tracks:
        try:
            bid = raw_pl if raw_pl.startswith("VL") else ("VL" + raw_pl)
            pl_body = _J.dumps({
                "context": {"client": {"clientName": "WEB_REMIX", "clientVersion": "1.20260101.01.00", "hl": "en", "gl": "US"}},
                "browseId": bid
            }).encode("utf-8")
            req = _U.Request(
                "https://music.youtube.com/youtubei/v1/browse?prettyPrint=false",
                data=pl_body,
                headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0", "Origin": "https://music.youtube.com"}
            )
            with _U.urlopen(req, timeout=4.5, context=_CTX) as r:
                data = _J.loads(r.read().decode("utf-8", "ignore"))
                def _walk_ytm_pl(node):
                    if isinstance(node, dict):
                        if "musicResponsiveListItemRenderer" in node:
                            rv = node["musicResponsiveListItemRenderer"]
                            vid = ""
                            nav = (((rv.get("overlay") or {}).get("musicItemThumbnailOverlayRenderer") or {}).get("content") or {}).get("musicPlayButtonRenderer", {}).get("playNavigationEndpoint", {})
                            vid = str((nav.get("watchEndpoint") or {}).get("videoId") or "")
                            if not vid:
                                vid = str((rv.get("playlistItemData") or {}).get("videoId") or "")
                            if vid:
                                cols = rv.get("flexColumns") or []
                                tit = ""
                                art = "YouTube Music"
                                if len(cols) >= 1:
                                    r0 = ((cols[0].get("musicResponsiveListItemFlexColumnRenderer") or {}).get("text") or {}).get("runs") or []
                                    tit = "".join(str(x.get("text") or "") for x in r0).strip()
                                if len(cols) >= 2:
                                    r1 = ((cols[1].get("musicResponsiveListItemFlexColumnRenderer") or {}).get("text") or {}).get("runs") or []
                                    if r1:
                                        art = str(r1[0].get("text") or "YouTube Music").strip()
                                thumbs = ((((rv.get("thumbnail") or {}).get("musicThumbnailRenderer") or {}).get("thumbnail") or {}).get("thumbnails") or [])
                                t_u = str(thumbs[-1].get("url") or "") if thumbs else ""
                                _push_tr(vid, tit, art, 240, t_u)
                        for val in node.values():
                            _walk_ytm_pl(val)
                    elif isinstance(node, list):
                        for item in node:
                            _walk_ytm_pl(item)
                _walk_ytm_pl(data)
        except Exception:
            pass

    if tracks:
        _YT_PL_TRACKS_CACHE[raw_pl] = (list(tracks), now_t + 1800)
        # Luu anh bia HD cua bai dau tien cho Playlist
        if raw_pl not in _PL_THUMB or "hqdefault" in str(_PL_THUMB.get(raw_pl, "")):
            first_v = tracks[0].get("id")
            if first_v:
                _PL_THUMB[raw_pl] = _YTM_THUMB.get(first_v) or f"https://i.ytimg.com/vi/{first_v}/maxresdefault.jpg"
    return tracks

def _build_yt_playlist_xml(req_id, root_tag="album"):
    tracks = _fetch_yt_playlist_tracks(req_id)
    if not tracks:
        return None
    raw_pl = _clean_pl_raw_id(req_id)
    first_s = tracks[0]
    tit = str(first_s.get("album") or first_s.get("title") or "YouTube Playlist")
    art = str(first_s.get("artist") or "YouTube")
    total_dur = sum(int(x.get("duration") or 240) for x in tracks if str(x.get("duration", "")).isdigit())
    cov = "yt37_trk_" + str(first_s.get("id"))
    rt = _E.Element("subsonic-response", status="ok")
    if root_tag == "playlist":
        el = _E.SubElement(
            rt, "playlist", id=str(req_id), name=tit, owner="admin", public="true",
            songCount=str(len(tracks)), duration=str(total_dur),
            created=_now_iso(), changed=_now_iso(), coverArt=cov
        )
        c_tag = "entry"
    elif root_tag == "directory":
        el = _E.SubElement(rt, "directory", id=str(req_id), name=tit)
        c_tag = "child"
    else:
        el = _E.SubElement(
            rt, "album", id=str(req_id), parent="ar_yt", artistId="ar_yt", isDir="true",
            name=tit, title=tit, album=tit, artist=art, coverArt=cov,
            songCount=str(len(tracks)), duration=str(total_dur),
            created=_now_iso(), year="2026"
        )
        c_tag = "song"
    for idx, tr in enumerate(tracks, 1):
        tc = dict(tr)
        tc["track"] = str(idx)
        _E.SubElement(el, c_tag, **tc)
    return rt

# Nang cap ma coverArt len yt37_ de App tu dong tai lai anh HD 600x600 + Giu nguyen ma pl_ khong bi gan al_pl_
_orig_fmt_k20_for_k21 = _orig_fmt_k11
def _patched_fmt_k21(rt, js, cb=None):
    for x in rt.iter():
        a = x.attrib
        sid = str(a.get("id") or "")
        if sid.startswith("pl_") or sid.startswith("al_pl_"):
            raw_pl = _clean_pl_raw_id(sid)
            a["id"] = "pl_" + raw_pl
            a["albumId"] = "pl_" + raw_pl
            a["parent"] = "pl_" + raw_pl
    resp = _orig_fmt_k20_for_k21(rt, js, cb)
    try:
        body = resp.body
        if body and (b"yt36_" in body or b"al_pl_" in body):
            body = body.replace(b"yt36_", b"yt37_").replace(b"al_pl_", b"pl_")
            return _R(content=body, status_code=resp.status_code, media_type=resp.media_type, headers=dict(resp.headers))
    except Exception:
        pass
    return resp

_orig_fmt_k11 = _patched_fmt_k21

@app.middleware("http")
async def _k21_playlist_and_hd_art_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"):
        return await call_next(req)

    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi); fv = qd.get("f", "").lower()
    js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    if not _check_auth(qd):
        return await call_next(req)

    lp = _A.get_running_loop()

    # 1. Neu App bam phat truc tiep 1 [DS Phat] (/stream?id=pl_...) -> Tu dong boc bai hat dau tien trong DS Phat de phat ngay!
    if "/stream" in pl or "/download" in pl:
        sid = str(qd.get("id") or "").strip()
        if sid.startswith("pl_") or sid.startswith("al_pl_"):
            tracks = await lp.run_in_executor(_REQ_POOL, _fetch_yt_playlist_tracks, sid)
            if tracks and tracks[0].get("id"):
                first_vid = tracks[0]["id"]
                new_qi = [(k, first_vid if k == "id" else v) for k, v in qi]
                req.scope["query_string"] = _ue(new_qi).encode("utf-8")

    # 2. Mo [DS Phat] duoi dang Album / Playlist / Directory -> Tra ve tron bo bai hat that ben trong DS Phat!
    if ("/getalbum" in pl and "getalbumlist" not in pl) or ("/getplaylist" in pl and "/getplaylists" not in pl) or "/getmusicdirectory" in pl:
        aid = str(qd.get("id") or "").strip()
        if aid.startswith("pl_") or aid.startswith("al_pl_"):
            r_tag = "playlist" if "/getplaylist" in pl else ("directory" if "/getmusicdirectory" in pl else "album")
            rt = await lp.run_in_executor(_REQ_POOL, _build_yt_playlist_xml, aid, r_tag)
            if rt is not None:
                return _fmt(rt, js, cb)

    return await call_next(req)

_SCACHE.clear()


# --- K22: V1.8.10 BLOCK FAKE "YOUTUBE MUSIC TRACK" GHOST ENTRIES & AUTO-PURGE HISTORY ---
_GHOST_TITLES = {"", "youtube music track", "youtube track", "unknown", "unknown title"}

def _is_ghost_yt_meta(vid, sd):
    if not isinstance(sd, dict):
        return True
    tit = str(sd.get("title") or "").strip().lower()
    art = str(sd.get("artist") or "").strip().lower()
    if tit in _GHOST_TITLES or tit == str(vid or "").strip().lower():
        return True
    if art == "youtube music" and ("youtube music track" in tit or len(tit) < 2):
        return True
    return False

# 1. Ghi de ham ghi lich su nghe YT: Chan 100% ma playlist (pl_/upl_) va chi nhan dung ma video 11 ky tu chinh xac!
def _record_u_yt_strict(u, vid):
    try:
        raw_in = str(vid or "").strip()
        if not raw_in or raw_in.startswith("hdd") or "pl_" in raw_in or "upl_" in raw_in or "ar_" in raw_in:
            return
        clean_v = _RE.sub(r"^(yt\d*_|al_|trk_)+", "", raw_in)
        if not _RE.match(r"^[A-Za-z0-9_-]{11}$", clean_v):
            return
        v = clean_v
        _ensure_vid_meta(v)
        sd = _YL.get(v) or {}
        if _is_ghost_yt_meta(v, sd):
            _YL.pop(v, None)
            return
        uname = _clean_uname(u)
        p = _get_u_prof(uname)
        item_k = f"yt:{v}"
        now_s = _now_iso()
        with _USER_PROF_LOCK:
            rec = p.setdefault("recent", [])
            if item_k in rec:
                rec.remove(item_k)
            rec.insert(0, item_k)
            del rec[80:]
            cnts = p.setdefault("counts", {})
            cnts[item_k] = int(cnts.get(item_k, 0)) + 1
            p.setdefault("ts", {})[item_k] = now_s
            p["last_play"] = {
                "kind": "yt",
                "source": "yt",
                "id": v,
                "title": str(sd.get("title") or ""),
                "artist": str(sd.get("artist") or ""),
                "ts": _TM.time()
            }
        _save_user_profiles()
    except Exception:
        pass

# 2. Loc sach bai ma "YouTube Music Track" truoc khi tra ve danh sach Recently played / Recently added / Most played
_orig_u_item_k17 = _u_item_to_album_node
def _u_item_to_album_node(u, item_k):
    if str(item_k or "").startswith("yt:"):
        vid = str(item_k)[3:]
        if not _RE.match(r"^[A-Za-z0-9_-]{11}$", vid):
            return None
        sd = _YL.get(vid)
        if sd is not None and _is_ghost_yt_meta(vid, sd):
            return None
    nd = _orig_u_item_k17(u, item_k)
    if isinstance(nd, dict):
        t_chk = str(nd.get("title") or nd.get("name") or "").strip().lower()
        if t_chk in _GHOST_TITLES or "youtube music track" in t_chk:
            return None
    return nd

# 3. Tu dong quet va xoa sach cac muc rac "YouTube Music Track" da lo luu trong user_profiles.json ngay khi khoi dong
try:
    _purged_cnt = 0
    for _gk, _gv in list(_YL.items()):
        if not str(_gk).startswith("hdd") and _is_ghost_yt_meta(_gk, _gv):
            _YL.pop(_gk, None)
            _purged_cnt += 1
    with _USER_PROF_LOCK:
        for _uk, _up in list(_USER_PROFILES.items()):
            if not isinstance(_up, dict):
                continue
            _bad_keys = set()
            for _rk in list(_up.get("recent") or []) + list((_up.get("counts") or {}).keys()):
                if str(_rk).startswith("yt:"):
                    _v = str(_rk)[3:]
                    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", _v) or _is_ghost_yt_meta(_v, _YL.get(_v)):
                        _bad_keys.add(_rk)
            if _bad_keys:
                _up["recent"] = [x for x in (_up.get("recent") or []) if x not in _bad_keys]
                for _bk in _bad_keys:
                    (_up.get("counts") or {}).pop(_bk, None)
                    (_up.get("ts") or {}).pop(_bk, None)
                _purged_cnt += len(_bad_keys)
    if _purged_cnt > 0:
        _save_user_profiles()
except Exception:
    pass

_SCACHE.clear()


# --- K23: V1.8.11 ZERO-FALLBACK STRICT USER ISOLATION & NO-CACHE PRIVATE VIEWS ---
def _strict_uname_or_none(u):
    s = str(u or "").strip().lower()
    return s if s else None

_orig_rec_yt_k22 = _record_u_yt_strict
def _record_u_yt_strict(u, vid):
    uname = _strict_uname_or_none(u)
    if not uname:
        return
    return _orig_rec_yt_k22(uname, vid)

_orig_rec_hdd_k17 = _record_u_hdd_strict
def _record_u_hdd_strict(u, sid):
    uname = _strict_uname_or_none(u)
    if not uname:
        return
    return _orig_rec_hdd_k17(uname, sid)

@app.middleware("http")
async def _k23_private_nocache_guard_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    resp = await call_next(req)
    if pl.startswith("/rest/") and any(k in pl for k in (
        "getalbumlist", "getplaylists", "getplaylist", "getstarred", "getnowplaying", "getplayqueue"
    )):
        resp.headers["Cache-Control"] = "private, no-store, no-cache, must-revalidate"
        resp.headers["Pragma"] = "no-cache"
    return resp

_SCACHE.clear()


# --- K24: V1.8.13 NAVIC FULL COMPAT (USER JSON, 20-SONG ALBUM SYNC & ORIGINAL M4A STREAM) ---
try:
    _LSTS = set(_LSTS) | {
        "folder", "musicFolder", "index", "artist", "album", "song", "child",
        "entry", "playlist", "genre", "openSubsonicExtensions", "versions", "bookmark"
    }
    _INTS = set(_INTS) | {
        "maxBitRate", "size", "duration", "bitRate", "track", "discNumber", "year",
        "playCount", "songCount", "albumCount", "offset", "start",
        "samplingRate", "bitDepth", "channelCount", "userRating", "position"
    }
except Exception:
    pass

_K24_EMPTY_OBJ_TAGS = {
    "albumList", "albumList2", "starred", "starred2", "playlists",
    "artists", "indexes", "genres", "nowPlaying", "playQueue",
    "bookmarks", "musicFolders", "randomSongs", "similarSongs",
    "similarSongs2", "topSongs", "searchResult2", "searchResult3"
}

_orig_x2d_k24 = _x2d
def _x2d(e, d=0):
    res = _orig_x2d_k24(e, d)
    tag = getattr(e, "tag", "")
    if res == "" and tag in _K24_EMPTY_OBJ_TAGS:
        return {}
    if res == "" and tag == "openSubsonicExtensions":
        return []
    if tag == "user" and isinstance(res, dict):
        fv = res.get("folder")
        if fv is None:
            res["folder"] = [1]
        elif isinstance(fv, list):
            res["folder"] = [int(x) for x in fv if str(x).strip().isdigit()] or [1]
        else:
            res["folder"] = [int(fv)] if str(fv).strip().isdigit() else [1]
        if "maxBitRate" in res and not isinstance(res["maxBitRate"], int):
            res["maxBitRate"] = int(res["maxBitRate"]) if str(res["maxBitRate"]).strip().isdigit() else 0
    return res

def _is_navic_client(req, qd):
    c_val = str(qd.get("c") or "").lower()
    ua_val = str(req.headers.get("user-agent") or "").lower()
    return ("navic" in c_val) or ("navic" in ua_val) or ("ktor" in ua_val) or ("zt64" in ua_val)

def _k24_patch_navic_json(data):
    sr = data.get("subsonic-response")
    if not isinstance(sr, dict):
        return False
    changed = False

    # 1. Dong bo albumId cua tat ca 20 bai ve dung id cua Album dang mo de Navic (Room SQLite) hien du 20 bai
    alb = sr.get("album")
    if isinstance(alb, dict) and alb.get("id"):
        al_id = alb["id"]
        songs = alb.get("song")
        if isinstance(songs, list):
            for s in songs:
                if isinstance(s, dict):
                    s["albumId"] = al_id
                    s["parent"] = al_id
                    changed = True

    d_obj = sr.get("directory")
    if isinstance(d_obj, dict) and d_obj.get("id"):
        d_id = d_obj["id"]
        children = d_obj.get("child")
        if isinstance(children, list):
            for s in children:
                if isinstance(s, dict) and not s.get("isDir"):
                    s["albumId"] = d_id
                    s["parent"] = d_id
                    changed = True

    # 2. Chuan hoa dinh dang M4A (audio/mp4) cho nhac YouTube/YTM tren Navic, bo transcodedSuffix MP3
    def _walk_fix_m4a(node):
        nonlocal changed
        if isinstance(node, dict):
            sid = str(node.get("id") or "")
            if sid and not node.get("isDir") and ("suffix" in node or "contentType" in node):
                if not sid.startswith("hdd"):
                    if node.get("suffix") != "m4a" or node.get("contentType") != "audio/mp4":
                        node["suffix"] = "m4a"
                        node["contentType"] = "audio/mp4"
                        changed = True
                    if "transcodedSuffix" in node or "transcodedContentType" in node:
                        node.pop("transcodedSuffix", None)
                        node.pop("transcodedContentType", None)
                        changed = True
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk_fix_m4a(v)
        elif isinstance(node, list):
            for it in node:
                if isinstance(it, (dict, list)):
                    _walk_fix_m4a(it)

    _walk_fix_m4a(sr)
    return changed

@app.middleware("http")
async def _k24_navic_compat_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"):
        return await call_next(req)

    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi)
    fv = qd.get("f", "").lower()
    js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    if not _check_auth(qd):
        return await call_next(req)

    is_navic = _is_navic_client(req, qd)

    # 1. Chan Navic ep chuyen ma sang MP3 khi phat nhac -> Giu nguyen goc M4A 256kbps / FLAC
    if is_navic and ("/stream" in pl or "/download" in pl):
        if str(qd.get("format") or "").lower() == "mp3" or qd.get("maxBitRate"):
            new_qi = [(k, v) for k, v in qi if k not in ("format", "maxBitRate")]
            new_qi.append(("format", "raw"))
            req.scope["query_string"] = _ue(new_qi).encode("utf-8")

    # 2. Tra ve JSON chuan cho getUser & getOpenSubsonicExtensions
    if "/getuser" in pl and "/getusers" not in pl and js:
        uname = str(qd.get("username") or qd.get("u") or "admin").strip()
        payload = {
            "subsonic-response": {
                "status": "ok",
                "version": "1.16.1",
                "type": "subsonic",
                "serverVersion": "1.16.1",
                "openSubsonic": True,
                "user": {
                    "username": uname,
                    "scrobblingEnabled": True,
                    "maxBitRate": 0,
                    "adminRole": uname.lower() == "admin",
                    "settingsRole": True,
                    "downloadRole": True,
                    "uploadRole": False,
                    "playlistRole": True,
                    "coverArtRole": True,
                    "commentRole": True,
                    "podcastRole": True,
                    "streamRole": True,
                    "jukeboxRole": False,
                    "shareRole": True,
                    "videoConversionRole": False,
                    "folder": [1]
                }
            }
        }
        b = _J.dumps(payload)
        return _R(content=f"{cb}({b});" if cb else b, media_type="application/json; charset=utf-8", headers=_CORS)

    if "getopensubsonicextensions" in pl and js:
        payload = {
            "subsonic-response": {
                "status": "ok",
                "version": "1.16.1",
                "type": "subsonic",
                "serverVersion": "1.16.1",
                "openSubsonic": True,
                "openSubsonicExtensions": []
            }
        }
        b = _J.dumps(payload)
        return _R(content=f"{cb}({b});" if cb else b, media_type="application/json; charset=utf-8", headers=_CORS)

    resp = await call_next(req)

    # 3. Hau xu ly rieng JSON tra ve cho Navic (Hien du 20 bai trong Album + Dung nhan M4A)
    if is_navic and js and resp.status_code == 200 and not cb:
        try:
            body = getattr(resp, "body", b"")
            if body and body.lstrip().startswith(b"{"):
                data = _J.loads(body.decode("utf-8", "ignore"))
                if _k24_patch_navic_json(data):
                    new_b = _J.dumps(data).encode("utf-8")
                    hdrs = {k: v for k, v in resp.headers.items() if k.lower() != "content-length"}
                    return _R(content=new_b, status_code=200, media_type="application/json; charset=utf-8", headers=hdrs)
        except Exception:
            pass

    return resp

_SCACHE.clear()


# --- K25: V1.8.14 STRICT VIETNAMESE DETECTOR (BLOCK FRENCH/EURO ACCENTS LIKE CÉLINE DION) ---
_VN_EXCLUSIVE_RE = _RE.compile(
    r"[ăắằẳẵặấầẩẫậếềểễệơớờởỡợưứừửữựđạảẹẻẽịỉĩọỏụủũỳýỵỷỹ"
    r"ĂẮẰẲẴẶẤẦẨẪẬẾỀỂỄỆƠỚỜỞỠỢƯỨỪỬỮỰĐẠẢẸẺẼỊỈĨỌỎỤỦŨỲÝỴỶỸ]"
)
_EURO_SHARED_ACCENT_RE = _RE.compile(r"[àáèéìíòóùúâêôÀÁÈÉÌÍÒÓÙÚÂÊÔ]")

_VN_BASIC_WORDS_RE = _RE.compile(
    r"\b(mùa|tình|khúc|vàng|lá|mưa|buồn|nhớ|khóc|ngày|anh|em|yêu|cho|trong|về|xa|"
    r"tim|hồn|sầu|mộng|phố|trăng|hoa|xuân|thu|đông|nhạc|việt|hát|ca|sĩ|cô|nàng|chàng|"
    r"quê|gió|mây|sông|núi|bến|lòng|duyên|kiếp|tơ|bay|tàn|phai|xưa|nhau|nào|bao|nếu|"
    r"khi|dù|thôi|nhé|nha|của|và|là|có|mà|từ|trên|bên|ngoài|sau|này|kia|thì|quá|nhiều)\b",
    _RE.I
)

_FOREIGN_ACCENT_ARTIST_RE = _RE.compile(
    r"\b(céline\s*dion|celine\s*dion|andré\s*rieu|andre\s*rieu|beyoncé|beyonce|"
    r"josé\s*feliciano|lara\s*fabian|mylène\s*farmer|alizée|julio\s*iglesias|"
    r"enrique\s*iglesias|luis\s*miguel|andrea\s*bocelli|tiësto|mötley\s*crüe|"
    r"björk|sigur\s*rós|röyksopp|bésame\s*mucho|corazón|café\s*del\s*mar)\b",
    _RE.I
)

def _has_vietnamese(s):
    st = str(s or "")
    if not st:
        return False
    if _VN_EXCLUSIVE_RE.search(st):
        return True
    if _EURO_SHARED_ACCENT_RE.search(st) and _VN_BASIC_WORDS_RE.search(st):
        return True
    return False

def _is_hdd_vietnamese_song(d):
    meta_str = f"{d.get('title','')} {d.get('artist','')} {d.get('album','')} {d.get('genre','')}"
    if _FOREIGN_ACCENT_ARTIST_RE.search(meta_str):
        return False
    path_str = str(d.get("path") or "")
    full_str = f"{meta_str} {path_str}"
    if _has_vietnamese(full_str):
        return True
    if _VN_UNACCENTED_KW.search(full_str):
        return True
    return False

_SCACHE.clear()

# --- K26: V1.8.19 TWO-PASS OFFICIAL YTMUSIC ALBUM BUILDER (FIX ARTIST, YTM BADGE & ALBUM COVER) ---
_REAL_YTM_ALBUM_CACHE = {}
_REAL_ALBUM_NOTES_CACHE = {}
_K26_ART_REFRESHED = set()
_YTM_ORIGIN = "https:" + "//music.youtube.com"

_orig_norm_art_k26 = _norm_art_key
def _norm_art_key(cid):
    s = str(cid or "").strip()
    if s.startswith("yt38_"):
        s = "yt37_" + s[5:]
    return _orig_norm_art_k26(s)

def _dg(obj, *keys):
    cur = obj
    for k in keys:
        if isinstance(cur, dict):
            cur = cur.get(k)
        elif isinstance(cur, list) and isinstance(k, int) and 0 <= k < len(cur):
            cur = cur[k]
        else:
            return None
    return cur

def _runs_text(runs):
    if not isinstance(runs, list):
        return ""
    return "".join(str(x.get("text") or "") for x in runs if isinstance(x, dict)).strip()

def _pick_valid_artist(runs, fallback):
    if isinstance(runs, list):
        for rn in runs:
            if not isinstance(rn, dict):
                continue
            tx = str(rn.get("text") or "").strip()
            tl = tx.lower()
            if not tx or tx in ("•", "-", "|", ",", "&"):
                continue
            if _RE.match(r"^(19|20)\d{2}$", tl):
                continue
            if _RE.match(r"^\d+[:\.,]?\d*\s*(tr|k|m|b)?$", tl):
                continue
            if any(w in tl for w in ("lượt phát", "lượt xem", "plays", "views", "đĩa nhạc", "album", "ep", "single", "bài hát", "song", "youtube music")):
                continue
            return tx
    return fallback

def _set_ytm_album_thumb(v_id, thumb_u):
    if not v_id or not thumb_u:
        return
    tl = str(thumb_u).lower()
    if "googleusercontent.com" in tl or "ggpht.com" in tl:
        old_u = _YTM_THUMB.get(v_id)
        _YTM_THUMB[v_id] = thumb_u
        if old_u != thumb_u or v_id not in _K26_ART_REFRESHED:
            _K26_ART_REFRESHED.add(v_id)
            _ART_RAM.pop(f"yt_{v_id}", None)
            try:
                fp = _OS.path.join(_ART_DIR, f"yt_{v_id}.jpg")
                if _OS.path.isfile(fp):
                    _OS.remove(fp)
            except Exception:
                pass

def _find_first_mpreb(node):
    if isinstance(node, dict):
        bid = str(_dg(node, "browseEndpoint", "browseId") or "")
        if bid.startswith("MPREb_"):
            return bid
        for v in node.values():
            res = _find_first_mpreb(v)
            if res:
                return res
    elif isinstance(node, list):
        for it in node:
            res = _find_first_mpreb(it)
            if res:
                return res
    return ""

def _find_first_watch_vid(node):
    if isinstance(node, dict):
        v = str(_dg(node, "watchEndpoint", "videoId") or "")
        if _RE.match(r"^[A-Za-z0-9_-]{11}$", v):
            return v
        for val in node.values():
            res = _find_first_watch_vid(val)
            if res:
                return res
    elif isinstance(node, list):
        for it in node:
            res = _find_first_watch_vid(it)
            if res:
                return res
    return ""

def _ytm_post_json(endpoint, payload, timeout=4.0):
    body = _J.dumps(payload).encode("utf-8")
    req = _U.Request(
        f"{_YTM_ORIGIN}/youtubei/v1/{endpoint}?prettyPrint=false",
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "Origin": _YTM_ORIGIN,
            "Referer": _YTM_ORIGIN + "/"
        }
    )
    with _U.urlopen(req, timeout=timeout, context=_CTX) as r:
        return _J.loads(r.read().decode("utf-8", "ignore"))

def _find_ytm_album_browse_id(vid):
    ctx_obj = {"client": {"clientName": "WEB_REMIX", "clientVersion": "1.20241101.01.00", "hl": "vi", "gl": "VN"}}
    try:
        data = _ytm_post_json("next", {
            "context": ctx_obj,
            "videoId": vid,
            "playlistId": f"RDAMVM{vid}",
            "isAudioOnly": True
        }, timeout=3.8)
        found = {"bid": "", "year": "", "first_bid": "", "first_yr": ""}
        def _walk(node):
            if found["bid"]:
                return
            if isinstance(node, dict):
                pvr = node.get("playlistPanelVideoRenderer")
                if isinstance(pvr, dict):
                    p_vid = str(pvr.get("videoId") or "")
                    b_id = _find_first_mpreb(pvr)
                    yr_m = ""
                    for bk in ("longBylineText", "shortBylineText"):
                        for rn in (_dg(pvr, bk, "runs") or []):
                            if isinstance(rn, dict):
                                tx = str(rn.get("text") or "").strip()
                                if _RE.match(r"^(19|20)\d{2}$", tx):
                                    yr_m = tx
                    if b_id:
                        if p_vid == vid:
                            found["bid"] = b_id
                            found["year"] = yr_m
                            return
                        elif not found["first_bid"]:
                            found["first_bid"] = b_id
                            found["first_yr"] = yr_m
                for v in node.values():
                    _walk(v)
            elif isinstance(node, list):
                for it in node:
                    _walk(it)
        _walk(data)
        if found["bid"]:
            return found["bid"], found["year"]
        if found["first_bid"]:
            return found["first_bid"], found["first_yr"]
    except Exception:
        pass

    try:
        sd = _YL.get(vid) or _ensure_vid_meta(vid) or {}
        tit = _RE.sub(r"^\s*\[(HDD|YTM|YT)\]\s*", "", str(sd.get("title") or ""), flags=_RE.I).strip()
        art = str(sd.get("artist") or "").strip()
        q_str = f"{tit} {art}".strip()
        if q_str and q_str != vid:
            sdata = _ytm_post_json("search", {
                "context": ctx_obj,
                "query": q_str,
                "params": "EgWKAQIIAWoKEAkQChADEAUQBA%3D%3D"
            }, timeout=3.8)
            bid_s = _find_first_mpreb(sdata)
            if bid_s:
                return bid_s, ""
    except Exception:
        pass

    return "", ""

def _fetch_real_ytm_album_xml(vid, req_album_id):
    try:
        now_t = _TM.time()
        if vid in _REAL_YTM_ALBUM_CACHE and _REAL_YTM_ALBUM_CACHE[vid][1] > now_t:
            cached = _REAL_YTM_ALBUM_CACHE[vid][0]
            if cached is not None:
                return _E.fromstring(cached)

        bid, yr_hint = _find_ytm_album_browse_id(vid)
        if not bid:
            return None

        data = _ytm_post_json("browse", {
            "context": {"client": {"clientName": "WEB_REMIX", "clientVersion": "1.20241101.01.00", "hl": "vi", "gl": "VN"}},
            "browseId": bid
        }, timeout=4.2)

        meta = {"title": "", "artist": "", "year": yr_hint or "2026", "desc": "", "thumb": ""}

        # LUOT 1: Doc tron ven phan Header dia nhac truoc (Ten dia, Ca si, Nam, Mo ta, Anh bia vuong)
        def _walk_meta(node):
            if isinstance(node, dict):
                for hk in ("musicResponsiveHeaderRenderer", "musicDetailHeaderRenderer", "musicVisualHeaderRenderer"):
                    hd = node.get(hk)
                    if isinstance(hd, dict):
                        t_txt = _runs_text(_dg(hd, "title", "runs"))
                        if t_txt and not meta["title"]:
                            meta["title"] = t_txt
                        if not meta["artist"]:
                            cand = _pick_valid_artist(_dg(hd, "straplineTextOne", "runs"), "")
                            if not cand:
                                cand = _pick_valid_artist(_dg(hd, "subtitle", "runs"), "")
                            if cand:
                                meta["artist"] = cand
                        for sk in ("straplineTextOne", "subtitle"):
                            for sr in (_dg(hd, sk, "runs") or []):
                                if isinstance(sr, dict):
                                    stx = str(sr.get("text") or "").strip()
                                    if _RE.match(r"^(19|20)\d{2}$", stx):
                                        meta["year"] = stx
                        d_txt = _runs_text(_dg(hd, "description", "musicDescriptionShelfRenderer", "description", "runs"))
                        if d_txt and not meta["desc"]:
                            meta["desc"] = d_txt
                        ths = _dg(hd, "thumbnail", "musicThumbnailRenderer", "thumbnail", "thumbnails")
                        if isinstance(ths, list) and ths and isinstance(ths[-1], dict) and not meta["thumb"]:
                            meta["thumb"] = str(ths[-1].get("url") or "")

                mf = node.get("microformatDataRenderer")
                if isinstance(mf, dict):
                    if not meta["thumb"]:
                        mths = _dg(mf, "thumbnail", "thumbnails")
                        if isinstance(mths, list) and mths and isinstance(mths[-1], dict):
                            u_m = str(mths[-1].get("url") or "")
                            if "googleusercontent.com" in u_m.lower() or "ggpht.com" in u_m.lower():
                                meta["thumb"] = u_m
                    if not meta["desc"] and mf.get("description"):
                        meta["desc"] = str(mf.get("description") or "").strip()

                for v in node.values():
                    _walk_meta(v)
            elif isinstance(node, list):
                for it in node:
                    _walk_meta(it)

        _walk_meta(data)

        seed_sd = _YL.get(vid) or {}
        if not meta["artist"] or meta["artist"].lower() == "youtube music":
            s_art = str(seed_sd.get("artist") or "").strip()
            if s_art and s_art.lower() != "youtube music":
                meta["artist"] = s_art
        if not meta["thumb"] and vid in _YTM_THUMB:
            meta["thumb"] = str(_YTM_THUMB.get(vid) or "")

        alb_title = str(meta["title"] or seed_sd.get("album") or seed_sd.get("title") or "Album")
        alb_artist = str(meta["artist"] or "YouTube Music")
        yr_clean = str(meta["year"]) if _RE.match(r"^(19|20)\d{2}$", str(meta["year"] or "")) else "2026"

        # LUOT 2: Duyet danh sach bai hat khi da co du Ten dia, Ca si va Anh bia vuong chuan!
        tracks = []
        seen = set()

        def _walk_tracks(node):
            if isinstance(node, dict):
                rv = node.get("musicResponsiveListItemRenderer")
                if isinstance(rv, dict):
                    v_id = str(_dg(rv, "playlistItemData", "videoId") or "")
                    if not _RE.match(r"^[A-Za-z0-9_-]{11}$", v_id):
                        v_id = _find_first_watch_vid(rv)
                    if v_id and v_id not in seen and _RE.match(r"^[A-Za-z0-9_-]{11}$", v_id):
                        tit = _runs_text(_dg(rv, "flexColumns", 0, "musicResponsiveListItemFlexColumnRenderer", "text", "runs"))
                        r1 = _dg(rv, "flexColumns", 1, "musicResponsiveListItemFlexColumnRenderer", "text", "runs")
                        art = _pick_valid_artist(r1, alb_artist)
                        dur_s = 240
                        fr = _dg(rv, "fixedColumns", 0, "musicResponsiveListItemFixedColumnRenderer", "text", "runs")
                        if isinstance(fr, list) and fr and isinstance(fr[0], dict):
                            dur_s = _parse_dur_str(fr[0].get("text"))
                        if tit:
                            seen.add(v_id)
                            _set_ytm_album_thumb(v_id, meta["thumb"])
                            sd = _make_song(v_id, tit, art, alb_title, str(dur_s), is_vid=False, thumb_url=meta["thumb"])
                            if isinstance(sd, dict):
                                sd["artist"] = art
                                sd["album"] = alb_title
                                sd["year"] = yr_clean
                                tracks.append(sd)
                for v in node.values():
                    _walk_tracks(v)
            elif isinstance(node, list):
                for it in node:
                    _walk_tracks(it)

        _walk_tracks(data)
        if not tracks:
            return None

        alb_arid = str(tracks[0].get("artistId") or seed_sd.get("artistId") or "ar_ytm")
        total_dur = sum(int(x.get("duration") or 240) for x in tracks if str(x.get("duration", "")).isdigit())
        first_v = str(tracks[0].get("id") or vid)
        _set_ytm_album_thumb(first_v, meta["thumb"])

        if meta["desc"]:
            _REAL_ALBUM_NOTES_CACHE[str(req_album_id)] = meta["desc"]
            _REAL_ALBUM_NOTES_CACHE[vid] = meta["desc"]

        rt = _E.Element("subsonic-response", status="ok")
        al_el = _E.SubElement(
            rt, "album",
            id=str(req_album_id), parent=alb_arid, artistId=alb_arid, isDir="true",
            name=alb_title, title=alb_title, album=alb_title, artist=alb_artist,
            coverArt="yt38_trk_" + first_v, songCount=str(len(tracks)),
            duration=str(total_dur), created=f"{yr_clean}-01-01T00:00:00.000Z", year=yr_clean
        )
        for idx, tr in enumerate(tracks, 1):
            tc = {str(k): str(v) for k, v in tr.items() if v is not None}
            tc["album"] = alb_title
            tc["year"] = yr_clean
            tc["track"] = str(idx)
            _E.SubElement(al_el, "song", **tc)

        _REAL_YTM_ALBUM_CACHE[vid] = (_E.tostring(rt, encoding="utf-8"), now_t + 3600)
        return rt
    except Exception as _e:
        print(f"[K26_YTM_ALB_ERR] {_e}", flush=True)
        return None

def _fetch_real_hdd_album_xml(raw_alid, req_album_id):
    if not _HDD or not raw_alid:
        return None
    try:
        hq = [x for x in _hdd_q([("id", raw_alid)]) if x[0] != "f"]
        with _U.urlopen(_U.Request(f"{_HDD}/rest/getAlbum.view?{_ue(hq)}", headers={"User-Agent": "Resonus"}), timeout=3.0, context=_CTX) as r:
            hrt = _E.fromstring(r.read())
            if hrt.attrib.get("status") != "ok":
                return None
            alb_node = None
            songs = []
            for x in hrt.iter():
                if x.tag == "album" and alb_node is None:
                    alb_node = dict(x.attrib)
                elif x.tag in ("song", "child", "entry") and x.attrib.get("isDir") != "true" and x.attrib.get("id"):
                    songs.append(_norm_hdd_song_node(x.attrib))
            if not songs:
                return None
            first_s = songs[0]
            first_raw = _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(first_s.get("id") or ""))
            tit = str((alb_node or {}).get("name") or first_s.get("album") or "HDD Album")
            art = str((alb_node or {}).get("artist") or first_s.get("artist") or "HDD Artist")
            yr = str((alb_node or {}).get("year") or first_s.get("year") or "2026")
            if not _RE.match(r"^(19|20)\d{2}$", yr):
                yr = "2026"
            total_dur = sum(int(x.get("duration") or 240) for x in songs if str(x.get("duration", "")).isdigit())
            rt = _E.Element("subsonic-response", status="ok")
            al_el = _E.SubElement(
                rt, "album",
                id=str(req_album_id), parent=str(first_s.get("artistId") or "hdd_ar"),
                artistId=str(first_s.get("artistId") or "hdd_ar"), isDir="true",
                name=tit, title=tit, album=tit, artist=art,
                coverArt="hdd36_trk_" + first_raw, songCount=str(len(songs)),
                duration=str(total_dur), created=f"{yr}-01-01T00:00:00.000Z", year=yr
            )
            for idx, tr in enumerate(songs, 1):
                tc = {str(k): str(v) for k, v in tr.items() if v is not None}
                tc["album"] = tit
                tc["track"] = str(tc.get("track") or idx)
                _E.SubElement(al_el, "song", **tc)
            return rt
    except Exception as _e:
        print(f"[K26_HDD_ALB_ERR] {_e}", flush=True)
        return None

@app.middleware("http")
async def _k26_real_album_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/"):
        return await call_next(req)

    try:
        qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
        qd = dict(qi); fv = qd.get("f", "").lower()
        js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
        cb = qd.get("callback") if fv == "jsonp" else None
        if not _check_auth(qd):
            return await call_next(req)

        lp = _A.get_running_loop()
        uname = _clean_uname(qd.get("u"))

        if ("/getalbum" in pl and "getalbumlist" not in pl and "getalbuminfo" not in pl) or "/getmusicdirectory" in pl:
            aid = str(qd.get("id") or "").strip()
            if aid.startswith("realalb_"):
                vid = _RE.sub(r"^realalb_", "", aid)
                rt = await lp.run_in_executor(_REQ_POOL, _fetch_real_ytm_album_xml, vid, aid)
                if rt is None:
                    rt = await lp.run_in_executor(_REQ_POOL, _build_endless_yt_album, vid, aid, uname)
                if rt is not None:
                    if "/getmusicdirectory" in pl:
                        for x in rt.iter():
                            if x.tag == "album": x.tag = "directory"
                            elif x.tag == "song": x.tag = "child"
                    return _fmt(rt, js, cb)

            if aid.startswith("hdd_realal_"):
                raw_al = _RE.sub(r"^hdd_realal_", "", aid)
                rt = await lp.run_in_executor(_REQ_POOL, _fetch_real_hdd_album_xml, raw_al, aid)
                if rt is None:
                    rt = await lp.run_in_executor(_REQ_POOL, _build_endless_hdd_mix, "hdd_al_" + raw_al, uname)
                if rt is not None:
                    if "/getmusicdirectory" in pl:
                        for x in rt.iter():
                            if x.tag == "album": x.tag = "directory"
                            elif x.tag == "song": x.tag = "child"
                    return _fmt(rt, js, cb)

        if "getalbuminfo" in pl:
            aid = str(qd.get("id") or "").strip()
            vid_k = _RE.sub(r"^(realalb_|al_|yt\d*_)+", "", aid)
            notes = _REAL_ALBUM_NOTES_CACHE.get(aid) or _REAL_ALBUM_NOTES_CACHE.get(vid_k) or ""
            if notes:
                rt = _E.Element("subsonic-response", status="ok")
                ai = _E.SubElement(rt, "albumInfo")
                _E.SubElement(ai, "notes").text = notes
                return _fmt(rt, js, cb)
    except Exception as _e:
        print(f"[K26_MW_ERR] {_e}", flush=True)

    return await call_next(req)

_SCACHE.clear()


# --- K27: V1.8.22 ONE-TIME FULL COVER ART CACHE PURGE ---
try:
    import glob as _GLOB
    _p_flag = "/data/.v1822_art_purged" if _OS.path.isdir("/data") else "/tmp/.v1822_art_purged"
    if not _OS.path.isfile(_p_flag):
        _del_n = 0
        for _d in _GLOB.glob("/data/art_cache*") + _GLOB.glob("/tmp/art_cache*"):
            if _OS.path.isdir(_d):
                for _fn in _OS.listdir(_d):
                    _fp = _OS.path.join(_d, _fn)
                    if _OS.path.isfile(_fp):
                        try:
                            _OS.remove(_fp)
                            _del_n += 1
                        except Exception:
                            pass
        _ART_RAM.clear()
        _SCACHE.clear()
        try:
            open(_p_flag, "w").write("1")
        except Exception:
            pass
        print(f"[K27] Da xoa sach {_del_n} file cover cache cu tren may chu!", flush=True)
except Exception as _pe:
    print(f"[K27_ERR] {_pe}", flush=True)

# --- K28: V1.8.58 FIX CONTENT-LENGTH DROP + SEARCH PRIORITY + TURBO COVER ART ---
import io as _K29IO, hashlib as _K29HL
from collections import OrderedDict as _K29OD
from concurrent.futures import ThreadPoolExecutor as _K29TPE

try:
    from PIL import Image as _K29Img, ImageDraw as _K29Draw
    _K29_LANCZOS = getattr(getattr(_K29Img, "Resampling", _K29Img), "LANCZOS", _K29Img.BICUBIC)
    _K29_HAS_PIL = True
except Exception:
    _K29_HAS_PIL = False

_K28_DOTS = "\U0001f7e2\U0001f534"
_K28_HDD_RE = _RE.compile(r"^\s*\[HDD\]\s*", _RE.I)
_K28_YT_RE = _RE.compile(r"^\s*\[YT\]\s*", _RE.I)
_K28_YTM_RE = _RE.compile(r"^\s*\[YTM\]\s*", _RE.I)
_K28_STRIP_RE = _RE.compile(r"^\s*(?:(?:\[(?:HDD|YTM|YT)\]|[" + _K28_DOTS + r"])\s*)+", _RE.I)
_K28_XML_STRIP_RE = _RE.compile(rb'((?:title|name|album)=")\s*\[(?:HDD|YTM|YT)\]\s*', _RE.I)
_K28_JSONP_STRIP_RE = _RE.compile(rb'("(?:title|name|album)"\s*:\s*")\s*\[(?:HDD|YTM|YT)\]\s*', _RE.I)

_K29_MAP_FILE = "/data/k29_src_map.json" if _OS.path.isdir("/data") else "/tmp/k29_src_map.json"
_K29_DISK_DIR = "/data/k29_art_v35" if _OS.path.isdir("/data") else "/tmp/k29_art_v35"
try:
    _OS.makedirs(_K29_DISK_DIR, exist_ok=True)
except Exception:
    pass

_K29_ART_POOL = _K29TPE(max_workers=3, thread_name_prefix="k29art")
_K29_FETCH_SEM = [None]
_K29_SRC_MAP = {}
_K29_ICON_CACHE = {}
_K29_FAST_RAM = _K29OD()
_K29_RAM_MAX = 600
_K29_LOCKS = {}
_K29_DISK_WRITES = [0]

def _k29_get_sem():
    if _K29_FETCH_SEM[0] is None:
        _K29_FETCH_SEM[0] = _A.Semaphore(4)
    return _K29_FETCH_SEM[0]

try:
    if _OS.path.isfile(_K29_MAP_FILE):
        _ld = _J.loads(open(_K29_MAP_FILE, "r", encoding="utf-8").read())
        if isinstance(_ld, dict):
            _K29_SRC_MAP.update({str(k): str(v) for k, v in _ld.items() if v in ("hdd", "yt", "ytm")})
except Exception:
    pass

def _k29_save_map():
    try:
        if len(_K29_SRC_MAP) > 4000:
            for _ok in list(_K29_SRC_MAP.keys())[:1000]:
                _K29_SRC_MAP.pop(_ok, None)
        tmp_f = _K29_MAP_FILE + ".tmp"
        with open(tmp_f, "w", encoding="utf-8") as _f:
            _J.dump(dict(_K29_SRC_MAP), _f)
        _OS.replace(tmp_f, _K29_MAP_FILE)
    except Exception:
        pass

def _k29_record_src(cov, sid, kind, dirty_flag):
    if kind not in ("hdd", "yt", "ytm"):
        return
    for _raw in (cov, sid):
        _s = str(_raw or "").strip()
        if not _s:
            continue
        if _K29_SRC_MAP.get(_s) != kind:
            _K29_SRC_MAP[_s] = kind
            dirty_flag[0] = True
        _m = _RE.search(r"([A-Za-z0-9_-]{11})$", _s)
        if _m:
            _v = _m.group(1)
            if _K29_SRC_MAP.get(_v) != kind:
                _K29_SRC_MAP[_v] = kind
                dirty_flag[0] = True

def _k28_fmt_title(v):
    if not isinstance(v, str) or not v:
        return v
    nv = _K28_STRIP_RE.sub("", v).strip()
    return nv or v

def _k28_detect_dict_kind(d):
    for _k in ("title", "name", "album"):
        _v = d.get(_k)
        if isinstance(_v, str) and "[" in _v:
            if _K28_HDD_RE.match(_v):
                return "hdd"
            if _K28_YT_RE.match(_v):
                return "yt"
            if _K28_YTM_RE.match(_v):
                return "ytm"
    _id_l = str(d.get("id") or "").lower()
    _cv_l = str(d.get("coverArt") or "").lower()
    if _id_l.startswith("hdd") or _cv_l.startswith("hdd"):
        return "hdd"
    return ""

def _k28_clean_json(node, dirty_flag):
    changed = False
    if isinstance(node, dict):
        _nid = str(node.get("id") or "").lower()
        _is_art = ("albumCount" in node) or _nid.startswith(("ar_", "hdd_ar", "artist_"))
        _kind = "" if _is_art else _k28_detect_dict_kind(node)
        if _kind:
            _k29_record_src(node.get("coverArt"), node.get("id"), _kind, dirty_flag)
        for _k in ("title", "name", "album"):
            _v = node.get(_k)
            if isinstance(_v, str) and _v:
                _nv = _k28_fmt_title(_v)
                if _nv != _v:
                    node[_k] = _nv
                    changed = True
        for _val in node.values():
            if isinstance(_val, (dict, list)):
                if _k28_clean_json(_val, dirty_flag):
                    changed = True
    elif isinstance(node, list):
        for _it in node:
            if isinstance(_it, (dict, list)):
                if _k28_clean_json(_it, dirty_flag):
                    changed = True
    return changed

def _k28_scan_xml_sources(body_bytes, dirty_flag):
    try:
        _txt = body_bytes.decode("utf-8", "ignore")
        for _tag in _RE.findall(r"<(?:song|album|child|entry|directory|playlist)\b[^>]+>", _txt):
            _m_cov = _RE.search(r'coverArt="([^"]+)"', _tag)
            _m_id = _RE.search(r'\bid="([^"]+)"', _tag)
            _m_t = _RE.search(r'(?:title|name)="([^"]+)"', _tag)
            if not (_m_cov or _m_id):
                continue
            _cov = _m_cov.group(1) if _m_cov else ""
            _sid = _m_id.group(1) if _m_id else ""
            _tit = _m_t.group(1) if _m_t else ""
            _kd = ""
            if _K28_HDD_RE.match(_tit) or _cov.lower().startswith("hdd") or _sid.lower().startswith("hdd"):
                _kd = "hdd"
            elif _K28_YT_RE.match(_tit):
                _kd = "yt"
            elif _K28_YTM_RE.match(_tit):
                _kd = "ytm"
            if _kd:
                _k29_record_src(_cov, _sid, _kd, dirty_flag)
    except Exception:
        pass

def _k29_make_badge(kind, sz):
    ck = (kind, sz)
    if ck in _K29_ICON_CACHE:
        return _K29_ICON_CACHE[ck]
    from PIL import Image, ImageDraw
    S = 4
    W = H = max(16, int(sz)) * S
    k = str(kind or "").strip().lower()
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)

    if k == "yt":
        # Hinh tron do + nut Play chu nhat bo goc trang + tam giac do
        dr.ellipse((0, 0, W - 1, H - 1), fill=(255, 0, 0, 255))
        rw, rh = int(W * 0.62), int(H * 0.44)
        rx0, ry0 = (W - rw) // 2, (H - rh) // 2
        dr.rounded_rectangle(
            (rx0, ry0, rx0 + rw, ry0 + rh),
            radius=max(2, int(rh * 0.28)),
            fill=(255, 255, 255, 255),
        )
        cx, cy = W // 2, H // 2
        tw, th = int(W * 0.16), int(H * 0.18)
        dr.polygon(
            [(cx - int(tw * 0.35), cy - th // 2),
             (cx - int(tw * 0.35), cy + th // 2),
             (cx + int(tw * 0.72), cy)],
            fill=(255, 0, 0, 255),
        )
    elif k == "ytm":
        # Hinh tron do + vong tron trang + tam giac Play trang
        dr.ellipse((0, 0, W - 1, H - 1), fill=(255, 0, 0, 255))
        r_out = int(W * 0.31)
        sw = max(2, int(W * 0.062))
        cx, cy = W // 2, H // 2
        dr.ellipse(
            (cx - r_out, cy - r_out, cx + r_out, cy + r_out),
            outline=(255, 255, 255, 255),
            width=sw,
        )
        tw, th = int(W * 0.21), int(H * 0.24)
        dr.polygon(
            [(cx - int(tw * 0.34), cy - th // 2),
             (cx - int(tw * 0.34), cy + th // 2),
             (cx + int(tw * 0.72), cy)],
            fill=(255, 255, 255, 255),
        )
    else:
        # Hinh tron xanh ngoc + do bong cheo + than o cung trang + chu HDD
        teal = (26, 188, 156, 255)
        sh_col = (16, 148, 122, 255)
        white = (255, 255, 255, 255)
        dr.ellipse((0, 0, W - 1, H - 1), fill=teal)

        bx0, by0 = int(W * 0.27), int(H * 0.17)
        bx1, by1 = int(W * 0.73), int(H * 0.83)
        br = max(2, int(W * 0.045))

        # Do bong cheo 45 do cat gon trong vong tron
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sd.polygon(
            [(bx1 - br // 2, by0 + br // 2),
             (bx1 + W, by0 + W),
             (bx0 + W, by1 + W),
             (bx0 + br // 2, by1 - br // 2)],
            fill=sh_col,
        )
        cmask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(cmask).ellipse((0, 0, W - 1, H - 1), fill=255)
        from PIL import ImageChops
        sh.putalpha(ImageChops.multiply(sh.getchannel("A"), cmask))
        im.alpha_composite(sh)
        dr = ImageDraw.Draw(im)

        # Than o cung trang
        dr.rounded_rectangle((bx0, by0, bx1, by1), radius=br, fill=white)

        # Dia tron xanh + bong nhe + truc trang o giua
        cx, cy = W // 2, int(H * 0.39)
        pr = int(W * 0.182)
        dr.ellipse((cx - pr, cy - pr, cx + pr, cy + pr), fill=teal)
        sr = max(2, int(W * 0.048))
        dr.ellipse((cx - sr, cy - sr, cx + sr, cy + sr), fill=white)

        # 6 cham oc vit nho
        orad = max(1, int(W * 0.015))
        for ox in (bx0 + int(W * 0.032), bx1 - int(W * 0.032)):
            for oy in (by0 + int(H * 0.035), int(H * 0.50), by1 - int(H * 0.035)):
                dr.ellipse((ox - orad, oy - orad, ox + orad, oy + orad), fill=teal)

        # Khung nhan xanh duoi + chu HDD ve bang hinh hoc (khong phu thuoc font)
        lx0, ly0 = int(W * 0.315), int(H * 0.615)
        lx1, ly1 = int(W * 0.685), int(H * 0.775)
        dr.rounded_rectangle((lx0, ly0, lx1, ly1), radius=max(2, int(W * 0.028)), fill=teal)

        ty0, ty1 = int(H * 0.646), int(H * 0.744)
        th = ty1 - ty0
        st = max(2, int(W * 0.023))
        lw = int(W * 0.088)
        lg = int(W * 0.024)
        tx = (W - (3 * lw + 2 * lg)) // 2

        # Chu H
        dr.rectangle((tx, ty0, tx + st, ty1), fill=white)
        dr.rectangle((tx + lw - st, ty0, tx + lw, ty1), fill=white)
        my = (ty0 + ty1) // 2
        dr.rectangle((tx, my - st // 2, tx + lw, my + st - st // 2), fill=white)

        # Hai chu D
        for idx_d in (1, 2):
            dx = tx + idx_d * (lw + lg)
            dr.rounded_rectangle((dx, ty0, dx + lw, ty1), radius=max(2, th // 2), fill=white)
            dr.rectangle((dx, ty0, dx + lw // 2, ty1), fill=white)
            ix0, iy0, ix1, iy1 = dx + st, ty0 + st, dx + lw - st, ty1 - st
            if ix1 > ix0 + 1 and iy1 > iy0 + 1:
                dr.rounded_rectangle((ix0, iy0, ix1, iy1), radius=max(1, (iy1 - iy0) // 2), fill=teal)
                dr.rectangle((ix0, iy0, ix0 + (ix1 - ix0) // 2, iy1), fill=teal)

    out = im.resize((int(sz), int(sz)), _K29_LANCZOS)
    if len(_K29_ICON_CACHE) > 96:
        _K29_ICON_CACHE.clear()
    _K29_ICON_CACHE[ck] = out
    return out

def _k29_detect_source(cid):
    s = str(cid or "").strip()
    sl = s.lower()
    if not s or sl.startswith(("ar_", "hdd_ar", "artist_")) or "avatar" in sl:
        return None
    if sl.startswith("hdd"):
        return "hdd"
    if s in _K29_SRC_MAP:
        return _K29_SRC_MAP[s]
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", s)
    vid = m.group(1) if m else ""
    if vid and vid in _K29_SRC_MAP:
        return _K29_SRC_MAP[vid]
    if vid:
        sd = _YL.get(vid)
        if isinstance(sd, dict):
            tl = str(sd.get("title") or "").lower()
            al = str(sd.get("album") or "").lower()
            pl = str(sd.get("path") or "").lower()
            if "[yt]" in tl or "[yt]" in al or sd.get("is_vid") is True:
                return "yt"
            if "[ytm]" in tl or "[ytm]" in al:
                return "ytm"
            if "youtube/" in pl and "youtube music" not in pl:
                return "yt"
        tu = str(_YTM_THUMB.get(vid) or "").lower()
        if "googleusercontent.com" in tu or "ggpht.com" in tu:
            return "ytm"
        return "yt"
    if sl.startswith(("yt", "al_", "realalb_")):
        return "ytm"
    return None

def _k29_ram_get(ckey):
    val = _K29_FAST_RAM.get(ckey)
    if val is not None:
        _K29_FAST_RAM.move_to_end(ckey)
    return val

def _k29_ram_put(ckey, data):
    _K29_FAST_RAM[ckey] = data
    _K29_FAST_RAM.move_to_end(ckey)
    while len(_K29_FAST_RAM) > _K29_RAM_MAX:
        _K29_FAST_RAM.popitem(last=False)

def _k29_disk_path(ckey):
    return _OS.path.join(_K29_DISK_DIR, _K29HL.md5(ckey.encode("utf-8", "ignore")).hexdigest() + ".jpg")

def _k29_disk_read(ckey):
    fp = _k29_disk_path(ckey)
    if not _OS.path.isfile(fp):
        return None
    try:
        d = open(fp, "rb").read()
        return d if len(d) > 200 else None
    except Exception:
        return None

def _k29_disk_write(ckey, data):
    try:
        fp = _k29_disk_path(ckey)
        tmp = fp + ".tmp"
        with open(tmp, "wb") as _f:
            _f.write(data)
        _OS.replace(tmp, fp)
        _K29_DISK_WRITES[0] += 1
        if _K29_DISK_WRITES[0] % 200 == 0:
            files = [
                (_OS.path.getmtime(_OS.path.join(_K29_DISK_DIR, fn)), _OS.path.join(_K29_DISK_DIR, fn))
                for fn in _OS.listdir(_K29_DISK_DIR)
                if fn.endswith(".jpg")
            ]
            if len(files) > 2500:
                files.sort()
                for _, old_fp in files[:500]:
                    try:
                        _OS.remove(old_fp)
                    except Exception:
                        pass
    except Exception:
        pass

def _k29_get_lock(ckey):
    if len(_K29_LOCKS) > 1000:
        for _k in [k for k, v in list(_K29_LOCKS.items()) if not v.locked()][:500]:
            _K29_LOCKS.pop(_k, None)
    lk = _K29_LOCKS.get(ckey)
    if lk is None:
        lk = _A.Lock()
        _K29_LOCKS[ckey] = lk
    return lk

def _k29_art_headers(etag=None):
    h = dict(globals().get("_CORS") or {})
    h["Cache-Control"] = "public, max-age=2592000, immutable"
    if etag:
        h["ETag"] = etag
    return h

def _k29_process_cover(img_bytes, kind, bucket):
    if not _K29_HAS_PIL or not img_bytes:
        return img_bytes
    try:
        im = _K29Img.open(_K29IO.BytesIO(img_bytes))
        w, h = im.size
        if min(w, h) < 32:
            return img_bytes
        if max(w, h) > bucket:
            im.thumbnail((bucket, bucket), _K29_LANCZOS)
            w, h = im.size
        if False and kind and min(w, h) >= 48:
            im = im.convert("RGBA")
            sz = max(16, int(min(w, h) * 0.15))
            pad = max(5, int(min(w, h) * 0.035))
            badge = _k29_make_badge(kind, sz)
            bw, bh = badge.size
            im.alpha_composite(badge, (max(0, w - bw - pad), pad))
            im = im.convert("RGB")
        elif im.mode != "RGB":
            im = im.convert("RGB")
        buf = _K29IO.BytesIO()
        im.save(buf, format="JPEG", quality=84, optimize=False)
        return buf.getvalue()
    except Exception:
        return img_bytes

# --- K30: V1.8.39 LANGUAGE WHITELIST (EN/FR/ZH/VI) + MULTI-LANG RADIO LOCK ---
import time as _K30T
import gc as _K31GC
import html as _K31H
import urllib.request as _K31UR
import urllib.parse as _K31UP

_K30_BAD_SCRIPT_RE = _RE.compile(
    r"[\u0370-\u03ff\u0400-\u052f\u0530-\u058f\u0590-\u06ff"
    r"\u0900-\u0eff\u10a0-\u10ff\u1100-\u11ff\u3040-\u30ff"
    r"\u3130-\u318f\uac00-\ud7af]"
)
_K30_ALLOWED_LATIN = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "\u00c0\u00c1\u00c2\u00c3\u00c4\u00c6\u00c7\u00c8\u00c9\u00ca\u00cb"
    "\u00cc\u00cd\u00ce\u00cf\u00d0\u00d2\u00d3\u00d4\u00d5\u00d6\u00d9"
    "\u00da\u00db\u00dc\u00dd\u00e0\u00e1\u00e2\u00e3\u00e4\u00e6\u00e7"
    "\u00e8\u00e9\u00ea\u00eb\u00ec\u00ed\u00ee\u00ef\u00f0\u00f2\u00f3"
    "\u00f4\u00f5\u00f6\u00f9\u00fa\u00fb\u00fc\u00fd\u00ff\u0102\u0103"
    "\u0110\u0111\u0128\u0129\u0152\u0153\u0168\u0169\u0178\u01a0\u01a1"
    "\u01af\u01b0"
)
_K30_BAD_WORDS_RE = _RE.compile(
    r"(?i)(?:^|\b)(?:canci[o\u00f3]n|coraz[o\u00f3]n|nosotros|siempre|quiero|estoy|"
    r"porque|cuando|noche|te\s+amo|mi\s+vida|esto\s+no\s+es|ich\s+bin|nicht|und\s+du)(?:\b|$)"
)
_K30_VN_EX_RE = _RE.compile(r"[\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01a0\u01a1\u01af\u01b0\u1ea0-\u1ef9\u00c3\u00e3\u00d5\u00f5\u00dd\u00fd]")
_K30_VN_HINT_RE = _RE.compile(
    r"(?i)(?:th[u\u00f9]y|ng[o\u1ecd]c|qu[y\u1ef3]nh|h[u\u01b0][o\u01a1]ng|nguy[e\u1ec5]n|tr[i\u1ecb]nh|ph[u\u01b0][o\u01a1]ng|"
    r"tu[a\u1ea5]n|d[u\u0169]ng|kh[a\u00e1]nh|quy[e\u00ea]n|ki[e\u1ec1]u|tr[u\u01b0][o\u1edd]ng|"
    r"b[a\u1eb1]ng|m[a\u1ea1]nh|l[e\u1ec7]|v[o\u00f5]|v[u\u0169]|\u00f9y|\u00fay|\u00f9i|\u00fai|\u00f2a|\u00f3a)"
)
_K30_ZH_RE = _RE.compile(r"[\u4e00-\u9fff]")
_K30_FR_CHAR_RE = _RE.compile(r"[\u00e7\u00c7\u0153\u0152\u00e6\u00c6\u00e9\u00e8\u00ea\u00eb\u00e0\u00e2\u00ee\u00ef\u00f4\u00f9\u00fb\u00fc\u00c9\u00c8\u00ca\u00c0]")
_K30_FR_WORD_RE = _RE.compile(
    r"(?i)(?:^|\b)(?:l'|d'|j'|qu'|je\s+|mon\s+|ton\s+|amour|pluie|c(?:oe|\u0153)ur|toujours|jamais|"
    r"nuit|avec|pour|dans|sans|chanson|petite|belle|merci|bonjour|voil[a\u00e0]|encore|parle|t'aime)(?:\b|$)"
)
_K30_ARTIST_CACHE = {}

def _k30_is_vn_text(s): return bool(s and (_K30_VN_EX_RE.search(s) or _K30_VN_HINT_RE.search(s)))
def _k30_is_zh_text(s): return bool(s and _K30_ZH_RE.search(s))
def _k30_is_fr_text(s): return bool(s and (not _k30_is_vn_text(s)) and (_K30_FR_CHAR_RE.search(s) or _K30_FR_WORD_RE.search(s)))

def _k30_detect_lang(artist, title):
    if _k30_is_vn_text(artist) or _k30_is_vn_text(title): return "vi"
    comb = f"{artist or ''} {title or ''}"
    if _k30_is_zh_text(comb): return "zh"
    if _k30_is_fr_text(comb): return "fr"
    return ""

def _k30_matches_lang(lang, artist, title):
    comb = f"{artist or ''} {title or ''}"
    return _k30_is_vn_text(comb) if lang == "vi" else (_k30_is_zh_text(comb) if lang == "zh" else (_k30_is_fr_text(comb) if lang == "fr" else False))

def _k30_is_allowed_track(title, artist, tid="", cov=""):
    if str(tid or "").lower().startswith("hdd") or str(cov or "").lower().startswith("hdd"): return True
    s = f"{title or ''} {artist or ''}".strip()
    if not s: return True
    if _K30_BAD_SCRIPT_RE.search(s) or _K30_BAD_WORDS_RE.search(s): return False
    for ch in s:
        o = ord(ch)
        if 0x0080 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF:
            if 0x1EA0 <= o <= 0x1EF9: continue
            if ch not in _K30_ALLOWED_LATIN and ch.isalpha(): return False
    return True

def _k30_parse_dur(val):
    if isinstance(val, (int, float)): return int(val)
    s = str(val or "").strip()
    if ":" not in s: return 210
    try:
        p = [int(x) for x in s.split(":")]
        return p[0] * 60 + p[1] if len(p) == 2 else (p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else 210)
    except Exception: return 210

def _k30_fetch_artist_songs(artist_name, seed_lang="vi"):
    ck = f"{seed_lang}|{artist_name.strip().lower()}"
    now = _K30T.time()
    cached = _K30_ARTIST_CACHE.get(ck)
    if cached and (now - cached[0]) < 21600: return cached[1]
    res = []
    try:
        q_sfx = "chanson" if seed_lang == "fr" else ("audio" if seed_lang == "vi" else "song")
        cmd = ["yt-dlp", "--flat-playlist", "--dump-single-json", "--no-warnings", "--no-check-certificate", f"ytsearch12:{artist_name} {q_sfx}"]
        raw_out = _SP.check_output(cmd, timeout=5).decode("utf-8", "ignore")
        entries = (_J.loads(raw_out) if raw_out.strip().startswith("{") else {}).get("entries") or []
        al = artist_name.strip().lower()
        for it in entries:
            if not isinstance(it, dict): continue
            vid, tit = str(it.get("id") or "").strip(), str(it.get("title") or "").strip()
            if len(vid) != 11 or not tit: continue
            art_str = str(it.get("channel") or it.get("uploader") or artist_name).strip()
            if al not in art_str.lower() and al not in tit.lower() and not _k30_matches_lang(seed_lang, art_str, tit): continue
            if not _k30_is_allowed_track(tit, art_str): continue
            dur = _k30_parse_dur(it.get("duration"))
            if dur > 600: continue
            thumbs = it.get("thumbnails") or []
            turl = str(thumbs[-1].get("url") or "") if thumbs and isinstance(thumbs[-1], dict) else ""
            res.append({"vid": vid, "title": tit, "artist": artist_name, "album": "", "duration": dur, "thumb": turl})
            if len(res) >= 8: break
    except Exception: res = []
    if len(_K30_ARTIST_CACHE) > 200: _K30_ARTIST_CACHE.clear()
    _K30_ARTIST_CACHE[ck] = (now, res)
    return res

def _k30_extract_vid(s):
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", str(s or "").strip())
    return m.group(1) if m else ""

def _k30_id_prefix(sample_id):
    s = str(sample_id or "").strip()
    m = _RE.search(r"([A-Za-z0-9_-]{11})$", s)
    return s[:m.start()] if m else "yt:"

async def _k30_filter_json_tracks(data, path_l):
    if not any(k in path_l for k in ("/getalbum", "/getmusicdirectory", "/getsimilarsongs")): return False
    if "getalbumlist" in path_l or "getalbuminfo" in path_l: return False
    sr = data.get("subsonic-response") if isinstance(data, dict) else None
    if not isinstance(sr, dict): return False
    changed = False
    for parent_k, list_k in (("album", "song"), ("directory", "child"), ("similarSongs", "song"), ("similarSongs2", "song")):
        par = sr.get(parent_k)
        if not isinstance(par, dict): continue
        arr = par.get(list_k)
        if not isinstance(arr, list) or len(arr) <= 2: continue
        kept = [tr for idx, tr in enumerate(arr) if (not isinstance(tr, dict)) or idx == 0 or _k30_is_allowed_track(tr.get("title") or tr.get("name"), tr.get("artist"), tr.get("id"), tr.get("coverArt"))]
        if 1 <= len(kept) < len(arr): changed = True
        seed = kept[0] if kept and isinstance(kept[0], dict) else None
        if seed:
            seed_id = str(seed.get("id") or "")
            seed_art = str(seed.get("artist") or "").strip()
            seed_tit = str(seed.get("title") or seed.get("name") or "").strip()
            distinct_arts = {str(x.get("artist") or "").strip().lower() for x in kept if isinstance(x, dict) and x.get("artist")}
            is_hdd = seed_id.lower().startswith("hdd") or str(seed.get("coverArt") or "").lower().startswith("hdd")
            seed_lang = _k30_detect_lang(seed_art, seed_tit)
            if (not is_hdd) and len(distinct_arts) >= 3 and seed_lang in ("vi", "fr", "zh"):
                sa_l = seed_art.lower()
                rest = [x for x in kept[1:] if isinstance(x, dict)]
                same_art = [x for x in rest if sa_l and sa_l in str(x.get("artist") or "").lower()]
                same_lang = [x for x in rest if x not in same_art and _k30_matches_lang(seed_lang, x.get("artist"), x.get("title") or x.get("name"))]
                other_ok = [x for x in rest if x not in same_art and x not in same_lang]
                seen_vids = {_k30_extract_vid(x.get("id")) for x in kept if isinstance(x, dict)}
                seen_tits = {str(x.get("title") or "").strip().lower() for x in kept if isinstance(x, dict)}
                injected = []
                if sa_l and len(same_art) < 5:
                    try:
                        lp = _A.get_running_loop()
                        extra = await _A.wait_for(lp.run_in_executor(_K29_ART_POOL, _k30_fetch_artist_songs, seed_art, seed_lang), timeout=5.5)
                    except Exception: extra = []
                    id_pfx, cov_pfx = _k30_id_prefix(seed_id), _k30_id_prefix(seed.get("coverArt") or seed_id)
                    yl_dict, ytm_th = globals().get("_YL"), globals().get("_YTM_THUMB")
                    for ex in extra:
                        vid, tl_k = ex["vid"], ex["title"].lower()
                        if vid in seen_vids or tl_k in seen_tits: continue
                        seen_vids.add(vid); seen_tits.add(tl_k)
                        nt = dict(seed)
                        nt.update({"id": id_pfx + vid, "coverArt": cov_pfx + vid, "title": ex["title"], "artist": ex["artist"], "duration": ex["duration"]})
                        if ex["album"]: nt["album"] = ex["album"]
                        if isinstance(yl_dict, dict) and vid not in yl_dict:
                            yl_dict[vid] = {"title": ex["title"], "artist": ex["artist"], "album": ex["album"] or seed.get("album") or "", "duration": ex["duration"]}
                        if isinstance(ytm_th, dict) and ex["thumb"] and vid not in ytm_th: ytm_th[vid] = ex["thumb"]
                        _K29_SRC_MAP[nt["coverArt"]] = "ytm"; _K29_SRC_MAP[vid] = "ytm"
                        injected.append(nt)
                        if len(same_art) + len(injected) >= 8: break
                new_kept = [seed] + same_art + injected + same_lang + other_ok
                if new_kept != kept: kept = new_kept; changed = True
        if changed:
            par[list_k] = kept
            if "songCount" in par: par["songCount"] = len(kept)
    return changed

def _k30_filter_xml_tracks(body_bytes, path_l):
    if not any(k in path_l for k in ("/getalbum", "/getmusicdirectory", "/getsimilarsongs")): return body_bytes
    if "getalbumlist" in path_l or "getalbuminfo" in path_l: return body_bytes
    try:
        rt = _E.fromstring(body_bytes)
        changed = False
        for par in rt.iter():
            if par.tag.split("}")[-1] not in ("album", "directory", "similarSongs", "similarSongs2"): continue
            kids = list(par)
            if len(kids) <= 2: continue
            removed = 0
            for idx, ch in enumerate(kids):
                if idx == 0 or ch.tag.split("}")[-1] not in ("song", "child"): continue
                if not _k30_is_allowed_track(ch.attrib.get("title") or ch.attrib.get("name"), ch.attrib.get("artist"), ch.attrib.get("id"), ch.attrib.get("coverArt")):
                    par.remove(ch); removed += 1
            if removed:
                changed = True
                if "songCount" in par.attrib: par.attrib["songCount"] = str(len(list(par)))
        if changed: return _E.tostring(rt, encoding="utf-8")
    except Exception: pass
    return body_bytes

# --- K31: V1.8.39 SYNCED LYRICS (LRCLIB) + AUTO-GC + /STATUS ---
_K31_START_TS = _K30T.time()
_K31_META_MAP = {}
_K31_LYRICS_CACHE = {}
_K31_GC_STATS = {"last_ts": 0, "freed_mb": 0.0, "runs": 0, "deleted_files": 0}
_K31_CLEAN_TITLE_RE = _RE.compile(r"(?i)\s*(?:[\(\[](?:official\s*(?:music\s*)?video|mv|audio|lyrics?|hd|4k|live|hq|remastered|ytm|hdd|yt|feat\.?[^\)\]]*)[\)\]]|\|\s*.*$)")
_K31_LRC_TS_RE = _RE.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]")

def _k31_harvest_meta(data):
    try:
        stack = [data]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                sid, tit, art = cur.get("id"), cur.get("title"), cur.get("artist")
                if sid and tit and art:
                    if len(_K31_META_MAP) > 6000:
                        for _k in list(_K31_META_MAP.keys())[:1500]: _K31_META_MAP.pop(_k, None)
                    try: dv = int(cur.get("duration") or 0)
                    except Exception: dv = 0
                    _K31_META_MAP[str(sid)] = (str(tit).strip(), str(art).strip(), dv)
                for v in cur.values():
                    if isinstance(v, (dict, list)): stack.append(v)
            elif isinstance(cur, list):
                for v in cur:
                    if isinstance(v, (dict, list)): stack.append(v)
    except Exception: pass

def _k31_clean_query(s):
    s = _RE.sub(r"^\[(?:YTM|HDD|YT)\]\s*", "", str(s or "").strip(), flags=_RE.I)
    return _RE.sub(r"\s+", " ", _K31_CLEAN_TITLE_RE.sub("", s)).strip()

def _k31_parse_lrc(lrc_text):
    lines = []
    for raw in str(lrc_text or "").splitlines():
        stamps = list(_K31_LRC_TS_RE.finditer(raw))
        if not stamps: continue
        txt_val = _K31_LRC_TS_RE.sub("", raw).strip()
        for m in stamps:
            frac = m.group(3) or "0"
            ms = int(frac) * 100 if len(frac) == 1 else (int(frac) * 10 if len(frac) == 2 else int(frac[:3]))
            lines.append({"start": (int(m.group(1)) * 60 + int(m.group(2))) * 1000 + ms, "value": txt_val})
    lines.sort(key=lambda x: x["start"])
    return lines

def _k31_fetch_lrclib(title, artist, duration=0):
    ct, ca = _k31_clean_query(title), _k31_clean_query(artist.split(",")[0] if artist else "")
    if not ct: return None
    ck, now = f"{ct.lower()}|{ca.lower()}", _K30T.time()
    cached = _K31_LYRICS_CACHE.get(ck)
    if cached and (now - cached[0]) < (604800 if cached[1] else 21600): return cached[1]
    hdrs = {"User-Agent": "MirasonicUltimate/1.8.39 (HomeAssistant)"}
    res_obj = None
    def _get_json(url):
        with _K31UR.urlopen(_K31UR.Request(url, headers=hdrs), timeout=4.5) as resp:
            return _J.loads(resp.read().decode("utf-8", "ignore")) if resp.status == 200 else None
    try:
        if ca:
            d = _get_json(f"https://lrclib.net/api/get?{_K31UP.urlencode({'track_name': ct, 'artist_name': ca})}")
            if isinstance(d, dict) and (d.get("syncedLyrics") or d.get("plainLyrics")): res_obj = d
    except Exception: pass
    if not res_obj:
        try:
            arr = _get_json(f"https://lrclib.net/api/search?{_K31UP.urlencode({'q': f'{ct} {ca}'.strip()})}")
            if isinstance(arr, list) and arr:
                best = None
                for it in arr[:8]:
                    if isinstance(it, dict) and it.get("syncedLyrics"):
                        if duration > 0 and it.get("duration") and abs(float(it["duration"]) - duration) <= 12: best = it; break
                        if best is None: best = it
                res_obj = best or next((it for it in arr[:5] if isinstance(it, dict) and it.get("plainLyrics")), None)
        except Exception: pass
    parsed = None
    if isinstance(res_obj, dict):
        slrc, plrc = str(res_obj.get("syncedLyrics") or "").strip(), str(res_obj.get("plainLyrics") or "").strip()
        if slrc:
            ll = _k31_parse_lrc(slrc)
            if ll: parsed = {"synced": True, "lines": ll, "plain": plrc or "\n".join(x["value"] for x in ll if x["value"]), "artist": str(res_obj.get("artistName") or artist or ""), "title": str(res_obj.get("trackName") or title or "")}
        if not parsed and plrc:
            parsed = {"synced": False, "lines": [{"value": ln} for ln in plrc.splitlines()], "plain": plrc, "artist": str(res_obj.get("artistName") or artist or ""), "title": str(res_obj.get("trackName") or title or "")}
    if len(_K31_LYRICS_CACHE) > 1000:
        for _k in list(_K31_LYRICS_CACHE.keys())[:250]: _K31_LYRICS_CACHE.pop(_k, None)
    _K31_LYRICS_CACHE[ck] = (now, parsed)
    return parsed

async def _k31_handle_lyrics(scope, receive, send, path_l):
    qd = dict(_pq(scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    if "_check_auth" in globals() and not _check_auth(qd): return False
    fmt, cb = str(qd.get("f") or "xml").strip().lower(), str(qd.get("callback") or "").strip()
    is_json = fmt in ("json", "jsonp")
    title, artist, duration = str(qd.get("title") or "").strip(), str(qd.get("artist") or "").strip(), 0
    if "/getlyricsbysongid" in path_l:
        sid = str(qd.get("id") or "").strip()
        meta = _K31_META_MAP.get(sid)
        if meta: title, artist, duration = meta
        else:
            vid, yl = _k30_extract_vid(sid), globals().get("_YL")
            if vid and isinstance(yl, dict) and vid in yl:
                it = yl[vid] or {}
                title, artist = str(it.get("title") or ""), str(it.get("artist") or "")
                try: duration = int(it.get("duration") or 0)
                except Exception: duration = 0
    lyr = None
    if title:
        try:
            lyr = await _A.wait_for(_A.get_running_loop().run_in_executor(_K29_ART_POOL, _k31_fetch_lrclib, title, artist, duration), timeout=5.5)
        except Exception: lyr = None
    cors_h = {"Access-Control-Allow-Origin": "*", "Cache-Control": "public, max-age=3600"}
    if "/getlyricsbysongid" in path_l:
        slist = [{"displayArtist": lyr["artist"] or artist, "displayTitle": lyr["title"] or title, "lang": "und", "synced": bool(lyr["synced"]), "line": lyr["lines"]}] if lyr else []
        if is_json:
            txt_out = _J.dumps({"subsonic-response": {"status": "ok", "version": "1.16.1", "type": "mirasonic", "openSubsonic": True, "lyricsList": {"structuredLyrics": slist}}}, ensure_ascii=False)
            mt = "application/javascript; charset=utf-8" if (fmt == "jsonp" and cb) else "application/json; charset=utf-8"
            if fmt == "jsonp" and cb: txt_out = f"{cb}({txt_out});"
            await _R(content=txt_out.encode("utf-8"), status_code=200, media_type=mt, headers=cors_h)(scope, receive, send); return True
        parts = ['<?xml version="1.0" encoding="UTF-8"?><subsonic-response xmlns="http://subsonic.org/restapi" status="ok" version="1.16.1" type="mirasonic" openSubsonic="true"><lyricsList>']
        for sl in slist:
            parts.append(f'<structuredLyrics displayArtist="{_K31H.escape(sl["displayArtist"], quote=True)}" displayTitle="{_K31H.escape(sl["displayTitle"], quote=True)}" lang="und" synced="{"true" if sl["synced"] else "false"}">')
            for ln in sl["line"]:
                lv = _K31H.escape(str(ln.get("value") or ""))
                parts.append(f'<line start="{int(ln["start"])}">{lv}</line>' if "start" in ln else f"<line>{lv}</line>")
            parts.append("</structuredLyrics>")
        parts.append("</lyricsList></subsonic-response>")
        await _R(content="".join(parts).encode("utf-8"), status_code=200, media_type="application/xml; charset=utf-8", headers=cors_h)(scope, receive, send); return True
    plain_txt = lyr["plain"] if lyr else ""
    if is_json:
        txt_out = _J.dumps({"subsonic-response": {"status": "ok", "version": "1.16.1", "lyrics": {"artist": lyr["artist"] if lyr else artist, "title": lyr["title"] if lyr else title, "value": plain_txt}}}, ensure_ascii=False)
        mt = "application/javascript; charset=utf-8" if (fmt == "jsonp" and cb) else "application/json; charset=utf-8"
        if fmt == "jsonp" and cb: txt_out = f"{cb}({txt_out});"
        await _R(content=txt_out.encode("utf-8"), status_code=200, media_type=mt, headers=cors_h)(scope, receive, send); return True
    xml_out = f'<?xml version="1.0" encoding="UTF-8"?><subsonic-response xmlns="http://subsonic.org/restapi" status="ok" version="1.16.1"><lyrics artist="{_K31H.escape(lyr["artist"] if lyr else artist, quote=True)}" title="{_K31H.escape(lyr["title"] if lyr else title, quote=True)}">{_K31H.escape(plain_txt)}</lyrics></subsonic-response>'
    await _R(content=xml_out.encode("utf-8"), status_code=200, media_type="application/xml; charset=utf-8", headers=cors_h)(scope, receive, send); return True

def _k31_dir_stats(dpath):
    cnt, total = 0, 0
    if not dpath or not _OS.path.isdir(dpath): return 0, 0
    try:
        for fn in _OS.listdir(dpath):
            fp = _OS.path.join(dpath, fn)
            if _OS.path.isfile(fp): cnt += 1; total += _OS.path.getsize(fp)
    except Exception: pass
    return cnt, total

def _k31_ram_mb():
    try:
        for ln in open("/proc/self/status").read().splitlines():
            if ln.startswith("VmRSS:"): return round(int(ln.split()[1]) / 1024.0, 1)
    except Exception: pass
    return 0.0

def _k31_run_gc(force_all=False, max_aud_mb=2048):
    now, freed, del_cnt = _K30T.time(), 0, 0
    active_paths = {v["p"] for jn in ("_M4A_256_JOBS", "_MP3_JOBS") for v in list((globals().get(jn) or {}).values()) if isinstance(v, dict) and not v.get("d") and v.get("p")}
    aud_dir = globals().get("_AUD_DIR")
    if aud_dir and _OS.path.isdir(aud_dir):
        files, total_b = [], 0
        for fn in _OS.listdir(aud_dir):
            fp = _OS.path.join(aud_dir, fn)
            try:
                if _OS.path.isfile(fp):
                    st = _OS.stat(fp); files.append((st.st_mtime, st.st_size, fp)); total_b += st.st_size
            except Exception: pass
        files.sort(key=lambda x: x[0])
        cap_b, target_b, min_age = int(max_aud_mb * 1048576), int(max_aud_mb * 786432), (30 if force_all else 300)
        for mt, sz, fp in files:
            if fp in active_paths or (now - mt) < min_age: continue
            if force_all or total_b > cap_b:
                try: _OS.remove(fp); total_b -= sz; freed += sz; del_cnt += 1
                except Exception: pass
                if (not force_all) and total_b <= target_b: break
    yt_u = globals().get("_YT_DIRECT_URL")
    if isinstance(yt_u, dict):
        for k, v in list(yt_u.items()):
            if force_all or (isinstance(v, (tuple, list)) and len(v) > 1 and v[1] < now): yt_u.pop(k, None)
    for jn in ("_M4A_256_JOBS", "_MP3_JOBS"):
        jd = globals().get(jn)
        if isinstance(jd, dict) and (force_all or len(jd) > 100):
            for k, v in list(jd.items()):
                if isinstance(v, dict) and v.get("d"): jd.pop(k, None)
    for k, v in list(_K30_ARTIST_CACHE.items()):
        if force_all or (now - v[0]) >= 21600: _K30_ARTIST_CACHE.pop(k, None)
    if force_all:
        try: _K29_FAST_RAM.clear()
        except Exception: pass
        try: _SCACHE.clear()
        except Exception: pass
    _K31GC.collect()
    _K31_GC_STATS.update({"last_ts": now, "freed_mb": round(freed / 1048576.0, 1), "deleted_files": del_cnt, "runs": _K31_GC_STATS["runs"] + 1})
    return _K31_GC_STATS

def _k31_gc_loop():
    _K30T.sleep(120)
    while True:
        try: _k31_run_gc(False, 2048)
        except Exception: pass
        _K30T.sleep(21600)

# --- K32: V1.8.41 MULTI-USER GOOGLE COOKIES + SMART FALLBACK + HEALTH CHECK ---
import contextvars as _K32CV
from fastapi import Request as _K32RQ

_K32_CUR_USER = _K32CV.ContextVar("k32_u", default="")
_K32_CK_DIR = "/data/cookies"
_K32_ST_FILE = "/data/cookies/_status.json"
_K32_STATE = {}

try:
    _OS.makedirs(_K32_CK_DIR, exist_ok=True)
    if _OS.path.isfile(_K32_ST_FILE):
        _K32_STATE.update(_J.loads(open(_K32_ST_FILE).read()))
except Exception:
    pass

def _k32_norm_u(u):
    return _RE.sub(r"[^a-zA-Z0-9._-]", "", str(u or "").strip().lower())

def _k32_cur_user():
    return _k32_norm_u(_K32_CUR_USER.get())

def _k32_ck_path(u):
    su = _k32_norm_u(u)
    if not su:
        return ""
    p = _OS.path.join(_K32_CK_DIR, f"{su}.txt")
    return p if (_OS.path.isfile(p) and _OS.path.getsize(p) > 30) else ""

def _k32_save_state():
    try:
        _OS.makedirs(_K32_CK_DIR, exist_ok=True)
        open(_K32_ST_FILE, "w").write(_J.dumps(_K32_STATE, ensure_ascii=False))
    except Exception:
        pass

def _k32_parse_exp_days(path):
    try:
        now = int(_K30T.time())
        exps = []
        keys = {"SAPISID", "__Secure-3PAPISID", "SID", "__Secure-3PSID", "LOGIN_INFO"}
        for ln in open(path, "r", errors="ignore"):
            if not ln.strip() or ln.startswith("#"):
                continue
            pts = ln.rstrip("\r\n").split("\t")
            if len(pts) >= 7 and pts[5] in keys and pts[4].isdigit():
                v = int(pts[4])
                if v > 0:
                    exps.append(v)
        if not exps:
            return None
        return int((min(exps) - now) / 86400)
    except Exception:
        return None

def _k32_set_st(u, st, msg):
    su = _k32_norm_u(u)
    if not su:
        return
    p = _k32_ck_path(su)
    _K32_STATE[su] = {
        "st": st, "msg": msg, "ts": int(_K30T.time()),
        "days": _k32_parse_exp_days(p) if p else None,
    }
    _k32_save_state()

def _k32_should_use_ck(u):
    su = _k32_norm_u(u)
    if not _k32_ck_path(su):
        return False
    info = _K32_STATE.get(su) or {}
    if info.get("st") == "expired" and (_K30T.time() - info.get("ts", 0)) < 1800:
        return False
    return True

def _k32_test_cookie(u):
    su = _k32_norm_u(u)
    p = _k32_ck_path(su)
    if not p:
        _K32_STATE.pop(su, None)
        _k32_save_state()
        return ("none", "Chua nap cookie (dang chay Anonymous)")
    raw_ck = open(p, "r", errors="ignore").read()
    if not any(k in raw_ck for k in ("SAPISID", "__Secure-3PAPISID", "LOGIN_INFO")):
        _k32_set_st(su, "expired", "File cookies.txt thieu khoa dang nhap Google (SAPISID/LOGIN_INFO)")
        return ("expired", "File thieu khoa dang nhap Google")
    try:
        cmd = [
            "yt-dlp", "--cookies", p, "--no-playlist", "--no-warnings",
            "--no-check-certificate", "--force-ipv4", "--js-runtimes", "deno", "--extractor-args", "youtube:player_client=web_music,web", "-F",
            "https://music.youtube.com/watch?v=dQw4w9WgXcQ",
        ]
        pr = _SP.run(cmd, capture_output=True, text=True, timeout=18)
        out, err = pr.stdout or "", (pr.stderr or "").lower()
        if pr.returncode != 0 or "sign in to confirm" in err or "no longer valid" in err:
            _k32_set_st(su, "expired", "Cookie het han hoac bi tu choi (tu lui Anonymous)")
            return ("expired", "Cookie het han hoac bi tu choi")
        if _RE.search(r"(?m)^\s*(?:141|774)\b", out):
            _k32_set_st(su, "premium", "Hoat dong tot (Mo khoa Premium 256kbps)")
            return ("premium", "Hoat dong tot (Premium 256kbps)")
        _k32_set_st(su, "ok", "Hoat dong tot (Tai khoan thuong 160kbps)")
        return ("ok", "Hoat dong tot (Tai khoan thuong 160kbps)")
    except Exception:
        return ("warn", "Loi mang khi kiem tra, thu lai sau")

def _k32_list_users():
    out = []
    if _OS.path.isdir(_K32_CK_DIR):
        for fn in sorted(_OS.listdir(_K32_CK_DIR)):
            if fn.endswith(".txt"):
                su = fn[:-4]
                info = _K32_STATE.get(su) or {"st": "unknown", "msg": "Chua kiem tra", "ts": 0, "days": _k32_parse_exp_days(_OS.path.join(_K32_CK_DIR, fn))}
                out.append((su, info))
    return out


_K32_YT_PFX = 'yt:'
_K32_PL_CACHE = {}
_K32_TR_CACHE = {}

def _k32_ytdlp_base(cp=""):
    cmd = ["yt-dlp", "--no-warnings", "--no-check-certificate", "--force-ipv4", "--js-runtimes", "deno"]
    if cp:
        cmd.extend(["--cookies", cp])
    return cmd

def _k32_norm_entries(entries, su, pl_name):
    out = []
    yl_dict = globals().get("_YL")
    ytm_th = globals().get("_YTM_THUMB")
    for it in (entries or []):
        if not isinstance(it, dict):
            continue
        vid = str(it.get("id") or "").strip()
        tit = str(it.get("title") or "").strip()
        if len(vid) != 11 or not tit or tit in ("[Private video]", "[Deleted video]"):
            continue
        raw_ch = str(it.get("channel") or it.get("uploader") or it.get("artist") or "YouTube Music").strip()
        is_topic = bool(_RE.search(r"\s*-\s*Topic$", raw_ch))
        art = _RE.sub(r"\s*-\s*Topic$", "", raw_ch)
        dur = _k30_parse_dur(it.get("duration"))
        thumbs = it.get("thumbnails") or []
        turl = str(thumbs[-1].get("url") or "") if thumbs and isinstance(thumbs[-1], dict) else ""
        tl = turl.lower()
        is_gg = ("googleusercontent.com" in tl or "ggpht.com" in tl)
        is_ytm = is_gg or is_topic
        if is_gg:
            turl = _RE.sub(r"=w\d+-h\d+[^&\s]*|=s\d+[^&\s]*", "=w600-h600-l90-rj", turl)
        sid = _K32_YT_PFX + vid
        if isinstance(yl_dict, dict):
            yl_dict[vid] = {"title": tit, "artist": art, "album": pl_name, "duration": dur}
        if isinstance(ytm_th, dict):
            if is_gg and turl:
                ytm_th[vid] = turl
            elif "ytimg.com" in str(ytm_th.get(vid) or "").lower():
                ytm_th.pop(vid, None)
        _src_k = "ytm" if is_ytm else "yt"
        _K29_SRC_MAP[sid] = _src_k
        _K29_SRC_MAP[vid] = _src_k
        _K31_META_MAP[sid] = (tit, art, dur)
        out.append({
            "id": sid, "parent": "ytpl_root", "isDir": False, "title": tit,
            "album": pl_name, "artist": art, "duration": dur, "coverArt": sid,
            "suffix": "m4a", "contentType": "audio/mp4", "bitRate": 256, "type": "music",
        })
    return out

def _k32_fetch_ytm_tracks(u, pl_id, force=False):
    su = _k32_norm_u(u)
    cp = _k32_ck_path(su)
    if not cp or not _k32_should_use_ck(su):
        return None
    ck, now = f"{su}|{pl_id}", _K30T.time()
    cached = _K32_TR_CACHE.get(ck)
    if (not force) and cached and (now - cached[0]) < 900:
        return cached[1]
    try:
        cmd = _k32_ytdlp_base(cp) + ["--flat-playlist", "--dump-single-json", "--playlist-end", "120", f"https://music.youtube.com/playlist?list={pl_id}"]
        raw = _SP.check_output(cmd, timeout=22).decode("utf-8", "ignore")
        jd = _J.loads(raw) if raw.strip().startswith("{") else {}
        pl_title = str(jd.get("title") or ("Liked Music" if pl_id == "LM" else pl_id)).strip()
        tracks = _k32_norm_entries(jd.get("entries"), su, pl_title)
        obj = {"id": f"ytpl_{pl_id}", "name": pl_title, "owner": su, "tracks": tracks}
        _K32_TR_CACHE[ck] = (now, obj)
        return obj
    except Exception:
        return cached[1] if cached else None

def _k32_fetch_ytm_playlists(u, force=False):
    su = _k32_norm_u(u)
    cp = _k32_ck_path(su)
    if not cp or not _k32_should_use_ck(su):
        return []
    now = _K30T.time()
    cached = _K32_PL_CACHE.get(su)
    if (not force) and cached and (now - cached[0]) < 900:
        return cached[1]
    pls = [{"id": "ytpl_LM", "name": "[YTM] Liked Music", "owner": su, "public": False, "songCount": 50, "duration": 10000, "created": "2026-01-01T00:00:00Z", "changed": "2026-01-01T00:00:00Z"}]
    seen = {"LM"}
    try:
        cmd = _k32_ytdlp_base(cp) + ["--flat-playlist", "--dump-single-json", "--playlist-end", "40", "https://www.youtube.com/feed/playlists"]
        raw = _SP.check_output(cmd, timeout=18).decode("utf-8", "ignore")
        jd = _J.loads(raw) if raw.strip().startswith("{") else {}
        for it in (jd.get("entries") or []):
            if not isinstance(it, dict):
                continue
            pid = str(it.get("id") or "").strip()
            tit = str(it.get("title") or "").strip()
            if not pid or pid in seen or not tit or pid in ("WL", "LL"):
                continue
            seen.add(pid)
            cnt = int(it.get("playlist_count") or 20)
            pls.append({
                "id": f"ytpl_{pid}", "name": f"[YTM] {tit}", "owner": su,
                "public": False, "songCount": cnt, "duration": cnt * 210,
                "created": "2026-01-01T00:00:00Z", "changed": "2026-01-01T00:00:00Z",
            })
    except Exception:
        pass
    _K32_PL_CACHE[su] = (now, pls)
    return pls


async def _k32_handle_ytm_playlist(scope, receive, send):
    qd = dict(_pq(scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    pid = str(qd.get("id") or "").strip()
    if not pid.startswith("ytpl_"):
        return False
    if "_check_auth" in globals() and not _check_auth(qd):
        return False
    su = _k32_norm_u(qd.get("u") or _k32_cur_user())
    raw_id = pid[5:]
    try:
        obj = await _A.wait_for(_A.get_running_loop().run_in_executor(_K29_ART_POOL, _k32_fetch_ytm_tracks, su, raw_id, False), timeout=24)
    except Exception:
        obj = None
    tracks = obj["tracks"] if obj else []
    pl_name = obj["name"] if obj else raw_id
    tot_dur = sum(int(t.get("duration") or 0) for t in tracks)
    fmt, cb = str(qd.get("f") or "xml").strip().lower(), str(qd.get("callback") or "").strip()
    cors_h = {"Access-Control-Allow-Origin": "*", "Cache-Control": "no-cache"}
    if fmt in ("json", "jsonp"):
        pl_obj = {
            "id": pid, "name": f"[YTM] {pl_name}", "owner": su, "public": False,
            "songCount": len(tracks), "duration": tot_dur,
            "created": "2026-01-01T00:00:00Z", "changed": "2026-01-01T00:00:00Z", "entry": tracks,
        }
        out = _J.dumps({"subsonic-response": {"status": "ok", "version": "1.16.1", "type": "mirasonic", "openSubsonic": True, "playlist": pl_obj}}, ensure_ascii=False)
        mt = "application/javascript; charset=utf-8" if (fmt == "jsonp" and cb) else "application/json; charset=utf-8"
        if fmt == "jsonp" and cb:
            out = f"{cb}({out});"
        await _R(content=out.encode("utf-8"), status_code=200, media_type=mt, headers=cors_h)(scope, receive, send)
        return True
    parts = [
        f'<?xml version="1.0" encoding="UTF-8"?><subsonic-response xmlns="http://subsonic.org/restapi" status="ok" version="1.16.1">'
        f'<playlist id="{_K31H.escape(pid, quote=True)}" name="[YTM] {_K31H.escape(pl_name, quote=True)}" owner="{_K31H.escape(su, quote=True)}" public="false" songCount="{len(tracks)}" duration="{tot_dur}">'
    ]
    for t in tracks:
        parts.append(
            f'<entry id="{_K31H.escape(t["id"], quote=True)}" isDir="false" title="{_K31H.escape(t["title"], quote=True)}" '
            f'album="{_K31H.escape(t["album"], quote=True)}" artist="{_K31H.escape(t["artist"], quote=True)}" '
            f'duration="{t["duration"]}" coverArt="{_K31H.escape(t["coverArt"], quote=True)}" suffix="m4a" contentType="audio/mp4" bitRate="256" type="music"/>'
        )
    parts.append("</playlist></subsonic-response>")
    await _R(content="".join(parts).encode("utf-8"), status_code=200, media_type="application/xml; charset=utf-8", headers=cors_h)(scope, receive, send)
    return True

async def _k32_merge_ytm_json(data, path_l):
    su = _k32_cur_user()
    if not su or not _k32_should_use_ck(su):
        return False
    sr = data.get("subsonic-response") if isinstance(data, dict) else None
    if not isinstance(sr, dict):
        return False
    if "/getplaylists" in path_l:
        try:
            ypls = await _A.wait_for(_A.get_running_loop().run_in_executor(_K29_ART_POOL, _k32_fetch_ytm_playlists, su, False), timeout=12)
        except Exception:
            ypls = []
        if not ypls:
            return False
        pls_box = sr.setdefault("playlists", {})
        cur = pls_box.setdefault("playlist", [])
        if isinstance(cur, list):
            seen = {str(x.get("id") or "") for x in cur if isinstance(x, dict)}
            added = [p for p in ypls if p["id"] not in seen]
            if added:
                pls_box["playlist"] = added + cur
                return True
    elif "/getstarred" in path_l:
        ck = f"{su}|LM"
        cached = _K32_TR_CACHE.get(ck)
        if cached and cached[1] and cached[1].get("tracks"):
            key = "starred2" if "starred2" in sr else ("starred" if "starred" in sr else None)
            if key and isinstance(sr.get(key), dict):
                cur = sr[key].setdefault("song", [])
                if isinstance(cur, list):
                    seen = {str(x.get("id") or "") for x in cur if isinstance(x, dict)}
                    added = [t for t in cached[1]["tracks"][:50] if t["id"] not in seen]
                    if added:
                        sr[key]["song"] = cur + added
                        return True
    return False

import inspect as _K28INS

class _K28ASGIMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        _u_cur = dict(_pq(scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True)).get("u") or ""
        _tok = _K32_CUR_USER.set(_k32_norm_u(_u_cur))
        try:
            return await self._handle_http(scope, receive, send)
        finally:
            _K32_CUR_USER.reset(_tok)

    async def _handle_http(self, scope, receive, send):
        p = _RE.sub(r"/+", "/", scope.get("path") or "").lower()
        if not p.startswith("/rest/"):
            return await self.app(scope, receive, send)
        if any(x in p for x in ("/stream", "/download", "/getavatar", "/hls", "/ping", "/getlicense", "/getuser", "/scrobble")):
            return await self.app(scope, receive, send)

        method = (scope.get("method") or "GET").upper()

        if "/getplaylist" in p and "/getplaylists" not in p:
            if await _k32_handle_ytm_playlist(scope, receive, send):
                return

        if "/getlyrics" in p:
            if await _k31_handle_lyrics(scope, receive, send, p):
                return

        # 1. Tang toc anh bia (getCoverArt): L1 RAM -> L2 Disk -> Single-flight
        if "/getcoverart" in p:
            qi = list(_pq(scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
            qd = dict(qi)
            if "_check_auth" in globals() and not _check_auth(qd):
                return await self.app(scope, receive, send)

            cid = str(qd.get("id") or "").strip()
            if not cid:
                return await self.app(scope, receive, send)

            kind = _k29_detect_source(cid)
            try:
                _sz_raw = int(str(qd.get("size") or "0").strip())
            except Exception:
                _sz_raw = 0
            bucket = 256 if (0 < _sz_raw <= 280) else 500
            ckey = f"{cid}|{kind or 'raw'}|{bucket}"
            etag = '"' + _K29HL.md5(ckey.encode("utf-8", "ignore")).hexdigest()[:16] + '"'

            req_hdrs = {k.decode("latin1").lower(): v.decode("latin1") for k, v in (scope.get("headers") or [])}
            inm = (req_hdrs.get("if-none-match") or "").strip()
            if inm and (inm == etag or etag in inm):
                if ckey in _K29_FAST_RAM or _OS.path.isfile(_k29_disk_path(ckey)):
                    return await _R(status_code=304, headers=_k29_art_headers(etag))(scope, receive, send)

            hit = _k29_ram_get(ckey)
            if hit:
                return await _R(content=b"" if method == "HEAD" else hit, status_code=200, media_type="image/jpeg", headers=_k29_art_headers(etag))(scope, receive, send)

            lp = _A.get_running_loop()
            d_hit = await lp.run_in_executor(_K29_ART_POOL, _k29_disk_read, ckey)
            if d_hit:
                _k29_ram_put(ckey, d_hit)
                return await _R(content=b"" if method == "HEAD" else d_hit, status_code=200, media_type="image/jpeg", headers=_k29_art_headers(etag))(scope, receive, send)

            if method == "HEAD":
                return await _R(content=b"", status_code=200, media_type="image/jpeg", headers=_k29_art_headers(etag))(scope, receive, send)

            lk = _k29_get_lock(ckey)
            async with lk:
                hit2 = _k29_ram_get(ckey)
                if hit2:
                    return await _R(content=hit2, status_code=200, media_type="image/jpeg", headers=_k29_art_headers(etag))(scope, receive, send)

                start_info = [None]
                chunks = []
                passthrough = [False]

                async def _art_send(msg):
                    mt = msg.get("type")
                    if mt == "http.response.start":
                        st = msg.get("status", 200)
                        rh = {k.decode("latin1").lower(): v.decode("latin1") for k, v in (msg.get("headers") or [])}
                        ct = rh.get("content-type", "").lower()
                        if st != 200 or (ct and "image" not in ct):
                            passthrough[0] = True
                            await send(msg)
                        else:
                            start_info[0] = ct
                    elif mt == "http.response.body":
                        if passthrough[0]:
                            await send(msg)
                        else:
                            b = msg.get("body") or b""
                            if b:
                                chunks.append(b)
                    else:
                        await send(msg)

                async with _k29_get_sem():
                    await self.app(scope, receive, _art_send)

                if passthrough[0] or start_info[0] is None:
                    return

                body = b"".join(chunks)
                ct = start_info[0] or "image/jpeg"
                if not body or len(body) < 100:
                    return await _R(content=body or b"", status_code=200, media_type=ct, headers=_k29_art_headers())(scope, receive, send)

                out_b = await lp.run_in_executor(_K29_ART_POOL, _k29_process_cover, body, kind, bucket)
                if out_b and len(out_b) >= 100:
                    _k29_ram_put(ckey, out_b)
                    lp.run_in_executor(_K29_ART_POOL, _k29_disk_write, ckey, out_b)
                    return await _R(content=out_b, status_code=200, media_type="image/jpeg", headers=_k29_art_headers(etag))(scope, receive, send)
                return await _R(content=body, status_code=200, media_type=ct, headers=_k29_art_headers())(scope, receive, send)

        if method == "HEAD":
            return await self.app(scope, receive, send)

        # 2. Xu ly JSON/XML (xoa tien to, ghi nhan nguon logo, loc ngon ngu & khoa gu K30)
        start_info = [None]
        chunks = []
        passthrough = [False]

        async def _api_send(msg):
            mt = msg.get("type")
            if mt == "http.response.start":
                st = msg.get("status", 200)
                rh = {k.decode("latin1").lower(): v.decode("latin1") for k, v in (msg.get("headers") or [])}
                ct = rh.get("content-type", "").lower()
                if st != 200 or (ct and not any(t in ct for t in ("json", "xml", "javascript", "text"))):
                    passthrough[0] = True
                    await send(msg)
                else:
                    start_info[0] = (st, msg.get("headers") or [], ct)
            elif mt == "http.response.body":
                if passthrough[0]:
                    await send(msg)
                else:
                    b = msg.get("body") or b""
                    if b:
                        chunks.append(b)
            else:
                await send(msg)

        await self.app(scope, receive, _api_send)
        if passthrough[0] or start_info[0] is None:
            return

        st, raw_hdrs, ct = start_info[0]
        body = b"".join(chunks)
        out_b = body
        dirty_flag = [False]
        if body:
            try:
                bs = body.lstrip()
                if bs.startswith(b"{"):
                    data = _J.loads(body.decode("utf-8", "ignore"))
                    c1 = _k28_clean_json(data, dirty_flag)
                    _k31_harvest_meta(data)
                    if await _k32_merge_ytm_json(data, p):
                        c1 = True
                    c2 = False
                    if "_k30_filter_json_tracks" in globals():
                        c2 = _k30_filter_json_tracks(data, p)
                        if _K28INS.isawaitable(c2):
                            c2 = await c2
                    if c1 or c2:
                        out_b = _J.dumps(data, ensure_ascii=False).encode("utf-8")
                elif bs.startswith(b"<"):
                    _k28_scan_xml_sources(body, dirty_flag)
                    tmp_xml = _K28_XML_STRIP_RE.sub(rb"\1", body)
                    out_b = _k30_filter_xml_tracks(tmp_xml, p) if "_k30_filter_xml_tracks" in globals() else tmp_xml
                else:
                    lb = body.lower()
                    if b"[ytm]" in lb or b"[hdd]" in lb or b"[yt]" in lb:
                        out_b = _K28_JSONP_STRIP_RE.sub(rb"\1", body)
            except Exception:
                out_b = body

        if dirty_flag[0]:
            try:
                _A.get_running_loop().run_in_executor(_K29_ART_POOL, _k29_save_map)
            except Exception:
                pass

        new_hdrs = [
            (k, v) for k, v in raw_hdrs
            if k.decode("latin1").lower() not in ("content-length", "transfer-encoding", "content-encoding")
        ]
        new_hdrs.append((b"content-length", str(len(out_b)).encode("latin1")))
        await send({"type": "http.response.start", "status": st, "headers": new_hdrs})
        await send({"type": "http.response.body", "body": out_b, "more_body": False})

app.add_middleware(_K28ASGIMiddleware)

@app.get("/status")
async def _k31_status_page(cleaned: str = "", msg: str = "", err: str = ""):
    ram_mb = _k31_ram_mb()
    aud_cnt, aud_b = _k31_dir_stats(globals().get("_AUD_DIR"))
    art_cnt, art_b = _k31_dir_stats(globals().get("_K29_ART_DIR") or "/data/k29_art_v35")
    up_s = int(_K30T.time() - _K31_START_TS)
    up_str = f"{up_s // 86400}d {(up_s % 86400) // 3600}h {(up_s % 3600) // 60}m"
    act_jobs = sum(1 for jn in ("_M4A_256_JOBS", "_MP3_JOBS") for v in (globals().get(jn) or {}).values() if isinstance(v, dict) and not v.get("d"))
    last_gc = "Chua chay" if not _K31_GC_STATS["last_ts"] else f"{int((_K30T.time() - _K31_GC_STATS['last_ts']) // 60)} phut truoc (don {_K31_GC_STATS['deleted_files']} file, {_K31_GC_STATS['freed_mb']} MB)"
    banner = ""
    if cleaned:
        banner = '<div class="ok">Da don sach nhac tam & giai phong RAM!</div>'
    elif msg:
        cls = "err" if err else "ok"
        banner = f'<div class="{cls}">{_K31H.escape(msg)}</div>'

    rows = []
    for su, info in _k32_list_users():
        st = info.get("st", "unknown")
        bcls = "bg-g" if st == "premium" else ("bg-b" if st == "ok" else ("bg-r" if st == "expired" else "bg-y"))
        blbl = "Premium 256k" if st == "premium" else ("Thuong 160k" if st == "ok" else ("Het han (Anon)" if st == "expired" else "Chua test"))
        dval = info.get("days")
        dtxt = "" if dval is None else (f" | Han: {'Da qua han' if dval < 0 else f'~{dval} ngay'}")
        rows.append(
            f'<div class="urow"><div><b>{_K31H.escape(su)}</b> <span class="bdg {bcls}">{blbl}</span>'
            f'<div class="sm">{_K31H.escape(info.get("msg",""))} {dtxt}</div></div>'
            f'<form method="post" action="/status/cookie/test" style="margin:0"><input type="hidden" name="u" value="{_K31H.escape(su,quote=True)}">'
            f'<button class="sbtn" type="submit">Kiem tra</button></form><form method="post" action="/status/cookie/sync" style="margin:0"><input type="hidden" name="u" value="{_K31H.escape(su,quote=True)}"><button class="sbtn" style="background:#194d33;margin-left:4px" type="submit">Sync YTM</button></form></div>'
        )
    u_html = "".join(rows) if rows else '<div class="sm">Chua co user nao nap cookie (tat ca dang chay Anonymous).</div>'

    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mirasonic v1.8.58</title>
<style>body{{background:#121216;color:#f1f1f4;font-family:system-ui,sans-serif;margin:0;padding:16px}}.wrap{{max-width:540px;margin:0 auto}}h1{{font-size:20px;margin:0 0 4px;color:#ff4d6d}}h2{{font-size:15px;margin:0 0 8px;color:#fff}}.sub{{font-size:13px;color:#9a9aa6;margin-bottom:14px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px}}.card{{background:#1c1c22;border:1px solid #2c2c35;border-radius:12px;padding:12px;margin-bottom:12px}}.lbl{{font-size:12px;color:#9a9aa6}}.val{{font-size:19px;font-weight:700;margin-top:4px}}.sm{{font-size:12px;color:#b8b8c4;margin-top:2px}}.ok{{background:#163826;border:1px solid #28a745;color:#9ef0b8;padding:10px;border-radius:10px;margin-bottom:12px;font-size:13px}}.err{{background:#3b181e;border:1px solid #dc3545;color:#ffadb5;padding:10px;border-radius:10px;margin-bottom:12px;font-size:13px}}.btn{{width:100%;padding:12px;border:none;border-radius:10px;background:#ff4d6d;color:#fff;font-size:14px;font-weight:600;cursor:pointer}}.btn2{{background:#32323d;margin-top:8px}}.sbtn{{padding:6px 10px;border:none;border-radius:8px;background:#2f2f3b;color:#fff;font-size:12px;cursor:pointer}}.urow{{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:8px 0;border-bottom:1px solid #2a2a33}}.bdg{{font-size:11px;padding:2px 6px;border-radius:6px;margin-left:4px}}.bg-g{{background:#194d33;color:#8ef5be}}.bg-b{{background:#183a5c;color:#93c5fd}}.bg-r{{background:#5c1922;color:#fca5a5}}.bg-y{{background:#4a3c12;color:#fde68a}}input,textarea{{width:100%;box-sizing:border-box;background:#121216;color:#fff;border:1px solid #353542;border-radius:8px;padding:9px;margin-bottom:8px;font-size:13px}}</style></head>
<body><div class="wrap"><h1>Mirasonic Ultimate</h1><div class="sub">v1.8.58 | Uptime: {up_str}</div>{banner}
<div class="grid">
<div class="card" style="margin:0"><div class="lbl">RAM dang dung</div><div class="val">{ram_mb} MB</div><div class="sm">Dem anh RAM: {len(_K29_FAST_RAM)}</div></div>
<div class="card" style="margin:0"><div class="lbl">Nhac tam (HDD)</div><div class="val">{aud_b/1048576:.1f} MB</div><div class="sm">{aud_cnt} file (tran 2GB)</div></div>
<div class="card" style="margin:0"><div class="lbl">Dem anh bia</div><div class="val">{art_b/1048576:.1f} MB</div><div class="sm">{art_cnt} file (tran 2500)</div></div>
<div class="card" style="margin:0"><div class="lbl">Lyrics & Luong</div><div class="val">{len(_K31_LYRICS_CACHE)} LRC</div><div class="sm">Transcode: {act_jobs} | Meta: {len(_K31_META_MAP)}</div></div>
</div>
<div class="card"><h2>Tai khoan Google (YouTube Music)</h2>{u_html}
<form method="post" action="/status/cookie" style="margin-top:12px">
<input name="u" placeholder="Ten dang nhap Mirasonic (vd: khoa)" required>
<input name="p" type="password" placeholder="Mat khau Mirasonic" required>
<input type="file" accept=".txt" onchange="var f=this.files[0];if(f){{var r=new FileReader();r.onload=function(){{document.getElementById('ck_box').value=r.result;}};r.readAsText(f);}}">
<textarea id="ck_box" name="cookies" rows="3" placeholder="Chon file cookies.txt o tren hoac dan noi dung vao day (de trong neu muon Dang xuat)"></textarea>
<button class="btn" type="submit" name="act" value="save">Luu & Kiem tra Cookie Google</button>
<button class="btn btn2" type="submit" name="act" value="del">Dang xuat Google (Ve Anonymous)</button>
</form></div>
<div class="card"><div class="lbl">Auto-GC (moi 6 tieng)</div><div class="sm" style="margin-top:4px;color:#e5e5ee">Lan gan nhat: {last_gc}</div></div>
<form method="post" action="/status/clean"><button class="btn" type="submit">Don rac ngay (Nhac tam + RAM)</button></form></div></body></html>"""
    return _R(content=page.encode("utf-8"), status_code=200, media_type="text/html; charset=utf-8")

@app.post("/status/clean")
async def _k31_status_clean():
    await _A.get_running_loop().run_in_executor(_K29_ART_POOL, _k31_run_gc, True, 2048)
    return _R(status_code=303, headers={"Location": "/status?cleaned=1"})

@app.post("/status/cookie")
async def _k32_cookie_action(req: _K32RQ):
    raw = (await req.body()).decode("utf-8", "ignore")
    fm = {k: v[0] for k, v in _K31UP.parse_qs(raw, keep_blank_values=True).items()}
    u_raw, p_raw, act = (fm.get("u") or "").strip(), (fm.get("p") or "").strip(), (fm.get("act") or "save").strip()
    su = _k32_norm_u(u_raw)
    if not su or ("_check_auth" in globals() and not _check_auth({"u": u_raw, "p": p_raw})):
        return _R(status_code=303, headers={"Location": "/status?err=1&msg=" + _K31UP.quote("Sai ten dang nhap hoac mat khau Mirasonic!")})
    ck_f = _OS.path.join(_K32_CK_DIR, f"{su}.txt")
    if act == "del":
        try:
            if _OS.path.isfile(ck_f): _OS.remove(ck_f)
        except Exception: pass
        _K32_STATE.pop(su, None); _k32_save_state()
        return _R(status_code=303, headers={"Location": "/status?msg=" + _K31UP.quote(f"Da dang xuat Google cho {su} (quay ve Anonymous)!")})
    ck_txt = (fm.get("cookies") or "").strip()
    if len(ck_txt) < 40 or ("youtube.com" not in ck_txt and "google.com" not in ck_txt):
        return _R(status_code=303, headers={"Location": "/status?err=1&msg=" + _K31UP.quote("Noi dung cookies.txt khong hop le (thieu du lieu YouTube/Google)!")})
    _OS.makedirs(_K32_CK_DIR, exist_ok=True)
    open(ck_f, "w", encoding="utf-8").write(ck_txt + "\n")
    st, smsg = await _A.get_running_loop().run_in_executor(_K29_ART_POOL, _k32_test_cookie, su)
    ef = "&err=1" if st == "expired" else ""
    return _R(status_code=303, headers={"Location": f"/status?msg={_K31UP.quote(f'[{su}] {smsg}')}{ef}"})

@app.post("/status/cookie/test")
async def _k32_cookie_test_ep(req: _K32RQ):
    raw = (await req.body()).decode("utf-8", "ignore")
    su = _k32_norm_u((_K31UP.parse_qs(raw).get("u") or [""])[0])
    st, smsg = await _A.get_running_loop().run_in_executor(_K29_ART_POOL, _k32_test_cookie, su)
    ef = "&err=1" if st == "expired" else ""
    return _R(status_code=303, headers={"Location": f"/status?msg={_K31UP.quote(f'[{su}] {smsg}')}{ef}"})

@app.post("/status/cookie/sync")
async def _k32_cookie_sync_ep(req: _K32RQ):
    raw = (await req.body()).decode("utf-8", "ignore")
    su = _k32_norm_u((_K31UP.parse_qs(raw).get("u") or [""])[0])
    lp = _A.get_running_loop()
    pls = await lp.run_in_executor(_K29_ART_POOL, _k32_fetch_ytm_playlists, su, True)
    lm = await lp.run_in_executor(_K29_ART_POOL, _k32_fetch_ytm_tracks, su, "LM", True)
    lcnt = len(lm["tracks"]) if lm else 0
    return _R(status_code=303, headers={"Location": f"/status?msg={_K31UP.quote(f'[{su}] Da dong bo {len(pls)} playlist YTM & {lcnt} bai Liked Music!')}"})

try:
    _k32_rst = "/data/.k32_art_reset_1845"
    if not _OS.path.exists(_k32_rst):
        _k32_ad = globals().get("_K29_ART_DIR") or "/data/k29_art_v35"
        if _OS.path.isdir(_k32_ad):
            for _fn in _OS.listdir(_k32_ad):
                try: _OS.remove(_OS.path.join(_k32_ad, _fn))
                except Exception: pass
        open(_k32_rst, "w").write("1")
except Exception:
    pass

_TH.Thread(target=_k31_gc_loop, daemon=True).start()

# --- K34: ADMIN-ONLY HDD SONG DELETE ---
@app.middleware("http")
async def _k34_admin_delete_hdd_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/") or "/deletehddsong" not in pl:
        return await call_next(req)
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi); fv = qd.get("f", "").lower()
    js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    if not _check_auth(qd) or _clean_uname(qd.get("u")) != "admin":
        rt = _E.Element("subsonic-response", status="failed")
        _E.SubElement(rt, "error", code="50", message="Chi tai khoan admin moi co quyen xoa nhac tren HDD!")
        return _fmt(rt, js, cb)

    sid = str(qd.get("id") or "").strip()
    rel_path = str(qd.get("path") or "").strip().lstrip("/")
    lp = _A.get_running_loop()

    if not rel_path and sid:
        meta = await lp.run_in_executor(_REQ_POOL, _fetch_single_hdd_meta, sid)
        if meta:
            rel_path = str(meta.get("path") or "").strip().lstrip("/")

    def _do_delete(rp):
        if not rp:
            return False, "Khong xac dinh duoc duong dan tep tren HDD"
        roots = ["/media/500GB", "/media/music", "/media"]
        target = None
        for rdir in roots:
            if not _OS.path.isdir(rdir):
                continue
            cand = _OS.path.realpath(_OS.path.join(rdir, rp))
            if cand.startswith("/media/") and _OS.path.isfile(cand):
                target = cand
                break
        if not target:
            fname = _OS.path.basename(rp)
            for rdir in roots:
                if not _OS.path.isdir(rdir):
                    continue
                for dp, _, fns in _OS.walk(rdir):
                    if fname in fns:
                        cand = _OS.path.realpath(_OS.path.join(dp, fname))
                        if cand.startswith("/media/") and cand.endswith(rp.replace("\\", "/")):
                            target = cand
                            break
                if target:
                    break
        if not target:
            return False, f"Khong tim thay tep trong /media: {rp}"
        _OS.remove(target)
        raw_s = _RE.sub(r"^(hdd\d*_|hdd_)+", "", sid)
        if raw_s:
            _H_IDX[:] = [x for x in _H_IDX if _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(x[1].get("id", ""))) != raw_s]
            _FULL_HDD_SONGS[:] = [x for x in _FULL_HDD_SONGS if _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(x.get("id", ""))) != raw_s]
        _hdd_xml("/rest/startScan.view", [])
        return True, f"Da xoa vinh vien: {_OS.path.basename(target)}"

    try:
        ok, msg = await lp.run_in_executor(_REQ_POOL, _do_delete, rel_path)
    except Exception as _e:
        ok, msg = False, f"Loi xoa file (kiem tra quyen media:rw trong config.yaml): {_e}"

    rt = _E.Element("subsonic-response", status="ok" if ok else "failed")
    if ok:
        rt.attrib["message"] = msg
    else:
        _E.SubElement(rt, "error", code="0", message=msg)
    return _fmt(rt, js, cb)

# --- K34: ADMIN-ONLY HDD SONG DELETE ---
@app.middleware("http")
async def _k34_admin_delete_hdd_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/") or "/deletehddsong" not in pl:
        return await call_next(req)
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi); fv = qd.get("f", "").lower()
    js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    if not _check_auth(qd) or _clean_uname(qd.get("u")) != "admin":
        rt = _E.Element("subsonic-response", status="failed")
        _E.SubElement(rt, "error", code="50", message="Chi tai khoan admin moi co quyen xoa nhac tren HDD!")
        return _fmt(rt, js, cb)

    sid = str(qd.get("id") or "").strip()
    raw_s = _RE.sub(r"^(hdd\d*_|hdd_)+", "", sid)
    client_path = str(qd.get("path") or "").strip().lstrip("/")
    if client_path.startswith("song:"):
        client_path = ""
    lp = _A.get_running_loop()

    def _do_delete():
        if not _OS.path.isdir("/media"):
            return False, "Thu muc /media chua duoc gan vao Add-on (them map: media:rw trong config.yaml)"
        nav_path, nav_title, nav_suf, nav_size = "", "", "", 0
        if raw_s:
            x = _hdd_xml("/rest/getSong.view", [("id", raw_s)])
            if x is not None:
                el = x.find(".//{*}song")
                if el is None:
                    el = x.find(".//song")
                if el is not None:
                    nav_path = str(el.attrib.get("path") or "").strip().lstrip("/")
                    nav_title = str(el.attrib.get("title") or "").strip().lower()
                    nav_suf = str(el.attrib.get("suffix") or "").strip().lower().lstrip(".")
                    try:
                        nav_size = int(el.attrib.get("size") or 0)
                    except Exception:
                        nav_size = 0
        rp = nav_path if (nav_path and not nav_path.startswith("song:")) else client_path
        rp_norm = rp.replace("\\", "/").lstrip("/")
        fname = _OS.path.basename(rp_norm) if rp_norm else ""

        target = None
        if rp_norm:
            for root_c in ("/media", "/media/500GB", "/media/music"):
                cand = _OS.path.realpath(_OS.path.join(root_c, rp_norm))
                if cand.startswith("/media/") and _OS.path.isfile(cand):
                    target = cand
                    break

        if not target:
            by_size, by_name = [], []
            for dp, _, fns in _OS.walk("/media"):
                for f in fns:
                    cand = _OS.path.realpath(_OS.path.join(dp, f))
                    if not cand.startswith("/media/"):
                        continue
                    c_norm = cand.replace("\\", "/")
                    if rp_norm and c_norm.endswith("/" + rp_norm):
                        target = cand
                        break
                    fl = f.lower()
                    if fname and f == fname:
                        by_name.append(cand)
                    if nav_size > 0 and (not nav_suf or fl.endswith("." + nav_suf)):
                        try:
                            if _OS.path.getsize(cand) == nav_size:
                                by_size.append(cand)
                        except Exception:
                            pass
                if target:
                    break
            if not target:
                if len(by_size) == 1:
                    target = by_size[0]
                elif by_size and nav_title:
                    m = [c for c in by_size if nav_title[:16] in _OS.path.basename(c).lower()]
                    if len(m) == 1:
                        target = m[0]
                elif len(by_name) == 1:
                    target = by_name[0]

        if not target:
            top = ", ".join(_OS.listdir("/media")[:6]) or "TRONG"
            return False, f"Khong tim thay tep ({fname or nav_title or raw_s}) trong /media [{top}]"

        _OS.remove(target)
        if raw_s:
            _H_IDX[:] = [x for x in _H_IDX if _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(x[1].get("id", ""))) != raw_s]
            _FULL_HDD_SONGS[:] = [x for x in _FULL_HDD_SONGS if _RE.sub(r"^(hdd\d*_|hdd_)+", "", str(x.get("id", ""))) != raw_s]
        _hdd_xml("/rest/startScan.view", [])
        return True, f"Da xoa vinh vien: {_OS.path.basename(target)}"

    try:
        ok, msg = await lp.run_in_executor(_REQ_POOL, _do_delete)
    except Exception as _e:
        ok, msg = False, f"Loi xoa file: {_e}"

    rt = _E.Element("subsonic-response", status="ok" if ok else "failed")
    if ok:
        rt.attrib["message"] = msg
    else:
        _E.SubElement(rt, "error", code="0", message=msg)
    return _fmt(rt, js, cb)

# --- K35: AUTO-FETCH & SAVE MISSING HDD COVER ART ---
import urllib.request as _k35_ur, urllib.parse as _k35_up, json as _k35_js
from starlette.responses import Response as _K35Resp

_K35_ART_DIR = "/data/k29_hdd_auto_art" if _OS.path.isdir("/data") else "/tmp/k29_hdd_auto_art"
try:
    _OS.makedirs(_K35_ART_DIR, exist_ok=True)
except Exception:
    pass

def _k35_clean_part(raw: str) -> str:
    s = (raw or "").strip()
    s = _RE.sub(r"^\s*\[HDD\]\s*", " ", s, flags=_RE.I)
    s = _RE.sub(r"\bside\s*[a-d]\d*\s*[-–:]?\s*", " ", s, flags=_RE.I)
    s = _RE.sub(r"\b(cd|disc|disk|vol|volume)\s*\d+\b", " ", s, flags=_RE.I)
    s = _RE.sub(r"\b(feat\.?|ft\.?|featuring)\b.*$", " ", s, flags=_RE.I)
    s = _RE.sub(r"\([^)]*(live|remix|version|single|edit|remaster|flac|ape|wav|hq|hd|vinyl|feat|ft)[^)]*\)", " ", s, flags=_RE.I)
    s = _RE.sub(r"\[[^\]]*\]", " ", s)
    s = _RE.sub(r"[,;&•/|]+", " ", s)
    s = _RE.sub(r"[-_]+", " ", s)
    return _RE.sub(r"\s+", " ", s).strip()[:70]

def _k35_http_get(url: str, timeout: int = 8) -> bytes:
    req = _k35_ur.Request(url, headers={"User-Agent": "Mirasonic-AutoArt/1.0"})
    with _k35_ur.urlopen(req, timeout=timeout) as r:
        return r.read()

def _k35_find_art_url(queries) -> str:
    for q in queries:
        if len(q) < 3:
            continue
        try:
            u = "https://itunes.apple.com/search?term=" + _k35_up.quote(q) + "&media=music&limit=1"
            res = _k35_js.loads(_k35_http_get(u, 6).decode("utf-8", "ignore")).get("results") or []
            if res:
                a100 = res[0].get("artworkUrl100") or ""
                if a100:
                    return a100.replace("100x100bb", "600x600bb").replace("100x100", "600x600")
        except Exception:
            pass
        try:
            u = "https://api.deezer.com/search?q=" + _k35_up.quote(q) + "&limit=1"
            res = _k35_js.loads(_k35_http_get(u, 6).decode("utf-8", "ignore")).get("data") or []
            if res:
                alb = res[0].get("album") or {}
                for k in ("cover_big", "cover_xl", "cover_medium"):
                    if alb.get(k):
                        return alb[k]
        except Exception:
            pass
    return ""

def _k35_save_to_hdd_folder(rel_path: str, img_bytes: bytes):
    if not rel_path or not _OS.path.isdir("/media"):
        return
    rp = rel_path.replace("\\", "/").lstrip("/")
    target_file = None
    for rdir in ("/media", "/media/500GB", "/media/music"):
        cand = _OS.path.realpath(_OS.path.join(rdir, rp))
        if cand.startswith("/media/") and _OS.path.isfile(cand):
            target_file = cand
            break
    if not target_file:
        return
    folder = _OS.path.dirname(target_file)
    # Chỉ lưu cover.jpg nếu nằm trong thư mục album con (không ghi ra thư mục gốc /media hay /media/500GB)
    if folder.rstrip("/") in ("/media", "/media/500GB", "/media/music"):
        return
    for existing in ("cover.jpg", "folder.jpg", "cover.png", "front.jpg", "Cover.jpg", "Folder.jpg"):
        if _OS.path.exists(_OS.path.join(folder, existing)):
            return
    try:
        with open(_OS.path.join(folder, "cover.jpg"), "wb") as f:
            f.write(img_bytes)
    except Exception:
        pass

def _k35_fetch_and_cache(cid: str):
    safe_id = _RE.sub(r"[^a-zA-Z0-9._-]", "_", cid)
    cache_p = _OS.path.join(_K35_ART_DIR, safe_id + ".jpg")
    neg_p = _OS.path.join(_K35_ART_DIR, safe_id + ".none")
    if _OS.path.isfile(cache_p):
        try:
            return open(cache_p, "rb").read()
        except Exception:
            pass
    if _OS.path.isfile(neg_p):
        return None

    raw_id = _RE.sub(r"^(hdd\d*_|hdd_)+", "", cid)
    artist, title, album, rel_path = "", "", "", ""
    for ep, tag, cand_id in (
        ("/rest/getSong.view", "song", raw_id),
        ("/rest/getSong.view", "song", raw_id[3:] if raw_id.startswith("mf-") else ""),
        ("/rest/getAlbum.view", "album", raw_id),
        ("/rest/getAlbum.view", "album", raw_id[3:] if raw_id.startswith("al-") else ""),
    ):
        if not cand_id:
            continue
        x = _hdd_xml(ep, [("id", cand_id)])
        if x is not None:
            el = x.find(f".//{{*}}{tag}")
            if el is None:
                el = x.find(f".//{tag}")
            if el is not None:
                artist = str(el.attrib.get("artist") or "")
                title = str(el.attrib.get("title") or el.attrib.get("name") or "")
                album = str(el.attrib.get("album") or "")
                rel_path = str(el.attrib.get("path") or "")
                if not rel_path and tag == "album":
                    s_el = el.find(".//{*}song") or el.find(".//song")
                    if s_el is not None:
                        rel_path = str(s_el.attrib.get("path") or "")
                break

    if not title and not album:
        return None

    pri_artist = _RE.split(r"[,;&]|\bfeat\.?|\bft\.?|\bfeaturing\b", artist, flags=_RE.I)[0]
    a = _k35_clean_part(pri_artist)
    t = _k35_clean_part(title)
    al = _k35_clean_part(album)
    queries = []
    if a and t:
        queries.append(f"{a} {t}")
    if a and al and al.lower() != t.lower():
        queries.append(f"{a} {al}")
    if t:
        queries.append(t)

    art_url = _k35_find_art_url(queries)
    if not art_url:
        try:
            open(neg_p, "wb").write(b"0")
        except Exception:
            pass
        return None

    try:
        img_bytes = _k35_http_get(art_url, 10)
        if len(img_bytes) < 1200:
            return None
        with open(cache_p, "wb") as f:
            f.write(img_bytes)
        _k35_save_to_hdd_folder(rel_path, img_bytes)
        return img_bytes
    except Exception:
        return None

@app.middleware("http")
async def _k35_auto_hdd_cover_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/") or "/getcoverart" not in pl:
        return await call_next(req)
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi)
    cid = str(qd.get("id") or "").strip()
    if not cid or cid.lower().startswith("yt"):
        return await call_next(req)

    safe_id = _RE.sub(r"[^a-zA-Z0-9._-]", "_", cid)
    cache_p = _OS.path.join(_K35_ART_DIR, safe_id + ".jpg")
    if _OS.path.isfile(cache_p):
        try:
            return _K35Resp(content=open(cache_p, "rb").read(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
        except Exception:
            pass

    resp = await call_next(req)
    ct = (resp.headers.get("content-type") or "").lower()
    cl_hdr = resp.headers.get("content-length")
    if resp.status_code == 200 and ct.startswith("image/") and (not cl_hdr or int(cl_hdr) >= 1200):
        return resp

    lp = _A.get_running_loop()
    img_bytes = await lp.run_in_executor(_REQ_POOL, _k35_fetch_and_cache, cid)
    if img_bytes:
        return _K35Resp(content=img_bytes, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
    return resp

# --- K35: AUTO-FETCH & EMBED MISSING HDD COVER ART ---
import urllib.request as _k35_ur, urllib.parse as _k35_up, json as _k35_js, subprocess as _k35_sp, shutil as _k35_sh, tempfile as _k35_tf
from starlette.responses import Response as _K35Resp

_K35_ART_DIR = "/data/k29_hdd_auto_art" if _OS.path.isdir("/data") else "/tmp/k29_hdd_auto_art"
try:
    _OS.makedirs(_K35_ART_DIR, exist_ok=True)
except Exception:
    pass

def _k35_clean_part(raw: str) -> str:
    s = (raw or "").strip()
    s = _RE.sub(r"^\s*\[HDD\]\s*", " ", s, flags=_RE.I)
    s = _RE.sub(r"\bside\s*[a-d]\d*\s*[-–:]?\s*", " ", s, flags=_RE.I)
    s = _RE.sub(r"\b(cd|disc|disk|vol|volume)\s*\d+\b", " ", s, flags=_RE.I)
    s = _RE.sub(r"\b(feat\.?|ft\.?|featuring)\b.*$", " ", s, flags=_RE.I)
    s = _RE.sub(r"\([^)]*(live|remix|version|single|edit|remaster|flac|ape|wav|hq|hd|vinyl|feat|ft)[^)]*\)", " ", s, flags=_RE.I)
    s = _RE.sub(r"\[[^\]]*\]", " ", s)
    s = _RE.sub(r"[,;&•/|]+", " ", s)
    s = _RE.sub(r"[-_]+", " ", s)
    return _RE.sub(r"\s+", " ", s).strip()[:70]

def _k35_http_get(url: str, timeout: int = 8) -> bytes:
    req = _k35_ur.Request(url, headers={"User-Agent": "Mirasonic-AutoArt/1.1"})
    with _k35_ur.urlopen(req, timeout=timeout) as r:
        return r.read()

def _k35_find_art_url(queries) -> str:
    for q in queries:
        if len(q) < 3:
            continue
        try:
            u = "https://itunes.apple.com/search?term=" + _k35_up.quote(q) + "&media=music&limit=1"
            res = _k35_js.loads(_k35_http_get(u, 6).decode("utf-8", "ignore")).get("results") or []
            if res:
                a100 = res[0].get("artworkUrl100") or ""
                if a100:
                    return a100.replace("100x100bb", "600x600bb").replace("100x100", "600x600")
        except Exception:
            pass
        try:
            u = "https://api.deezer.com/search?q=" + _k35_up.quote(q) + "&limit=1"
            res = _k35_js.loads(_k35_http_get(u, 6).decode("utf-8", "ignore")).get("data") or []
            if res:
                alb = res[0].get("album") or {}
                for k in ("cover_big", "cover_xl", "cover_medium"):
                    if alb.get(k):
                        return alb[k]
        except Exception:
            pass
    return ""

def _k35_find_hdd_file(rel_path: str, nav_size: int = 0) -> str:
    if not _OS.path.isdir("/media"):
        return ""
    rp = (rel_path or "").replace("\\", "/").lstrip("/")
    if rp:
        for rdir in ("/media", "/media/500GB", "/media/music"):
            cand = _OS.path.realpath(_OS.path.join(rdir, rp))
            if cand.startswith("/media/") and _OS.path.isfile(cand):
                return cand
    fname = _OS.path.basename(rp) if rp else ""
    by_size, by_name = [], []
    for dp, _, fns in _OS.walk("/media"):
        for f in fns:
            cand = _OS.path.realpath(_OS.path.join(dp, f))
            if not cand.startswith("/media/"):
                continue
            if rp and cand.replace("\\", "/").endswith("/" + rp):
                return cand
            if fname and f == fname:
                by_name.append(cand)
            if nav_size > 0:
                try:
                    if _OS.path.getsize(cand) == nav_size:
                        by_size.append(cand)
                except Exception:
                    pass
    if len(by_size) == 1:
        return by_size[0]
    if len(by_name) == 1:
        return by_name[0]
    return ""

def _k35_embed_to_hdd(rel_path: str, nav_size: int, img_bytes: bytes):
    target = _k35_find_hdd_file(rel_path, nav_size)
    if not target:
        print(f"[K35] Khong tim thay tep trong /media de nhung anh: {rel_path}", flush=True)
        return
    ext = _OS.path.splitext(target)[1].lower()
    ffmpeg_bin = _k35_sh.which("ffmpeg")
    if ext in (".flac", ".mp3", ".m4a") and ffmpeg_bin:
        tmp_img = tmp_out = ""
        try:
            orig_sz = _OS.path.getsize(target)
            fd_i, tmp_img = _k35_tf.mkstemp(suffix=".jpg", dir="/tmp")
            with _OS.fdopen(fd_i, "wb") as f:
                f.write(img_bytes)
            tmp_out = target + ".k35tmp" + ext
            cmd = [ffmpeg_bin, "-y", "-v", "error", "-i", target, "-i", tmp_img,
                   "-map", "0:a", "-map", "1:0", "-map_metadata", "0", "-c", "copy",
                   "-disposition:v:0", "attached_pic"]
            if ext == ".mp3":
                cmd += ["-id3v2_version", "3"]
            cmd.append(tmp_out)
            r = _k35_sp.run(cmd, timeout=30, capture_output=True)
            if r.returncode == 0 and _OS.path.isfile(tmp_out) and _OS.path.getsize(tmp_out) >= int(orig_sz * 0.9):
                _OS.replace(tmp_out, target)
                print(f"[K35] Da nhung anh bia truc tiep vao HDD: {target}", flush=True)
                _hdd_xml("/rest/startScan.view", [])
                return
            else:
                print(f"[K35] ffmpeg loi ({r.returncode}): {r.stderr.decode('utf-8', 'ignore')[:200]}", flush=True)
        except Exception as _e:
            print(f"[K35] Loi nhung anh vao {target}: {_e}", flush=True)
        finally:
            for fp in (tmp_img, tmp_out):
                if fp and _OS.path.exists(fp):
                    try:
                        _OS.remove(fp)
                    except Exception:
                        pass
    folder = _OS.path.dirname(target)
    if folder.rstrip("/") not in ("/media", "/media/500GB", "/media/music"):
        if not any(_OS.path.exists(_OS.path.join(folder, x)) for x in ("cover.jpg", "folder.jpg", "cover.png", "front.jpg")):
            try:
                with open(_OS.path.join(folder, "cover.jpg"), "wb") as f:
                    f.write(img_bytes)
                print(f"[K35] Da luu cover.jpg vao thu muc: {folder}", flush=True)
            except Exception as _e:
                print(f"[K35] Loi luu cover.jpg: {_e}", flush=True)

def _k35_fetch_and_cache(cid: str):
    safe_id = _RE.sub(r"[^a-zA-Z0-9._-]", "_", cid)
    cache_p = _OS.path.join(_K35_ART_DIR, safe_id + ".jpg")
    neg_p = _OS.path.join(_K35_ART_DIR, safe_id + ".none")
    if _OS.path.isfile(cache_p):
        try:
            return open(cache_p, "rb").read()
        except Exception:
            pass
    if _OS.path.isfile(neg_p):
        return None

    raw_id = _RE.sub(r"^(hdd\d*_|hdd_)+", "", cid)
    artist, title, album, rel_path, nav_size = "", "", "", "", 0
    for ep, tag, cand_id in (
        ("/rest/getSong.view", "song", raw_id),
        ("/rest/getSong.view", "song", raw_id[3:] if raw_id.startswith("mf-") else ""),
        ("/rest/getAlbum.view", "album", raw_id),
        ("/rest/getAlbum.view", "album", raw_id[3:] if raw_id.startswith("al-") else ""),
    ):
        if not cand_id:
            continue
        x = _hdd_xml(ep, [("id", cand_id)])
        if x is not None:
            el = x.find(f".//{{*}}{tag}")
            if el is None:
                el = x.find(f".//{tag}")
            if el is not None:
                artist = str(el.attrib.get("artist") or "")
                title = str(el.attrib.get("title") or el.attrib.get("name") or "")
                album = str(el.attrib.get("album") or "")
                rel_path = str(el.attrib.get("path") or "")
                try:
                    nav_size = int(el.attrib.get("size") or 0)
                except Exception:
                    nav_size = 0
                if not rel_path and tag == "album":
                    s_el = el.find(".//{*}song") or el.find(".//song")
                    if s_el is not None:
                        rel_path = str(s_el.attrib.get("path") or "")
                break

    if not title and not album:
        print(f"[K35] Khong lay duoc metadata tu Navidrome cho cid={cid}", flush=True)
        return None

    pri_artist = _RE.split(r"[,;&]|\bfeat\.?|\bft\.?|\bfeaturing\b", artist, flags=_RE.I)[0]
    a = _k35_clean_part(pri_artist)
    t = _k35_clean_part(title)
    al = _k35_clean_part(album)
    queries = []
    if a and t:
        queries.append(f"{a} {t}")
    if a and al and al.lower() != t.lower():
        queries.append(f"{a} {al}")
    if t:
        queries.append(t)

    art_url = _k35_find_art_url(queries)
    if not art_url:
        print(f"[K35] Khong tim thay anh online cho: {queries}", flush=True)
        try:
            open(neg_p, "wb").write(b"0")
        except Exception:
            pass
        return None

    try:
        img_bytes = _k35_http_get(art_url, 10)
        if len(img_bytes) < 1200:
            return None
        with open(cache_p, "wb") as f:
            f.write(img_bytes)
        print(f"[K35] Da tai anh ({len(img_bytes)}B) cho '{a} - {t}'", flush=True)
        _k35_embed_to_hdd(rel_path, nav_size, img_bytes)
        return img_bytes
    except Exception as _e:
        print(f"[K35] Loi tai anh {art_url}: {_e}", flush=True)
        return None

@app.middleware("http")
async def _k35_auto_hdd_cover_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/") or "/getcoverart" not in pl:
        return await call_next(req)
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi)
    cid = str(qd.get("id") or "").strip()
    if not cid or cid.lower().startswith("yt"):
        return await call_next(req)

    safe_id = _RE.sub(r"[^a-zA-Z0-9._-]", "_", cid)
    cache_p = _OS.path.join(_K35_ART_DIR, safe_id + ".jpg")
    if _OS.path.isfile(cache_p):
        try:
            return _K35Resp(content=open(cache_p, "rb").read(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
        except Exception:
            pass

    resp = await call_next(req)
    ct = (resp.headers.get("content-type") or "").lower()
    body = b""
    async for chunk in resp.body_iterator:
        body += chunk

    is_valid = resp.status_code == 200 and ct.startswith("image/") and len(body) >= 1500
    # Phat hien anh mac dinh/don sac cua Navidrome neu kich thuoc nho hoac 1 mau
    if is_valid and len(body) < 18000:
        try:
            from PIL import Image as _K35Im
            import io as _k35_io
            im = _K35Im.open(_k35_io.BytesIO(body)).convert("RGB").resize((16, 16))
            px = list(im.getdata())
            if len(set(px)) <= 6:
                is_valid = False
        except Exception:
            pass

    if is_valid:
        return _K35Resp(content=body, status_code=resp.status_code, media_type=ct or "image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    lp = _A.get_running_loop()
    img_bytes = await lp.run_in_executor(_REQ_POOL, _k35_fetch_and_cache, cid)
    if img_bytes:
        return _K35Resp(content=img_bytes, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
    return _K35Resp(content=body, status_code=resp.status_code, media_type=ct or "application/octet-stream")

# --- K36: PER-USER SETTINGS CLOUD SYNC ---
_K36_DIR = "/data/k36_user_prefs" if _OS.path.isdir("/data") else "/tmp/k36_user_prefs"
try:
    _OS.makedirs(_K36_DIR, exist_ok=True)
except Exception:
    pass

@app.middleware("http")
async def _k36_user_prefs_mw(req, call_next):
    p = _RE.sub(r"/+", "/", req.url.path); pl = p.lower()
    if not pl.startswith("/rest/") or ("/saveuserprefs" not in pl and "/getuserprefs" not in pl):
        return await call_next(req)
    qi = list(_pq(req.scope.get("query_string", b"").decode("utf-8", "ignore"), keep_blank_values=True))
    qd = dict(qi); fv = qd.get("f", "").lower()
    js = fv in ("json", "jsonp") or "application/json" in req.headers.get("accept", "").lower()
    cb = qd.get("callback") if fv == "jsonp" else None
    if not _check_auth(qd):
        rt = _E.Element("subsonic-response", status="failed")
        _E.SubElement(rt, "error", code="40", message="Sai tai khoan hoac mat khau!")
        return _fmt(rt, js, cb)
    uname = _RE.sub(r"[^a-zA-Z0-9._-]", "_", _clean_uname(qd.get("u")) or "default")
    fpath = _OS.path.join(_K36_DIR, f"{uname}.json")
    if "/saveuserprefs" in pl:
        raw_data = str(qd.get("data") or "").strip()
        if not raw_data:
            body_b = await req.body()
            body_s = body_b.decode("utf-8", "ignore")
            if body_s.startswith("{"):
                raw_data = body_s
            else:
                form_d = dict(_pq(body_s, keep_blank_values=True))
                raw_data = str(form_d.get("data") or "").strip()
        if not raw_data.startswith("{") or len(raw_data) > 65536:
            rt = _E.Element("subsonic-response", status="failed")
            _E.SubElement(rt, "error", code="10", message="Du lieu cau hinh khong hop le!")
            return _fmt(rt, js, cb)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(raw_data)
        rt = _E.Element("subsonic-response", status="ok")
        return _fmt(rt, js, cb)
    else:
        rt = _E.Element("subsonic-response", status="ok")
        if _OS.path.isfile(fpath):
            try:
                rt.attrib["data"] = open(fpath, "r", encoding="utf-8").read()
            except Exception:
                pass
        return _fmt(rt, js, cb)
