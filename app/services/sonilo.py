"""
Sonilo (https://sonilo.com) video-to-music / video-to-sfx integration —
optional, opt-in.

Two independent modes, both calling the Sonilo API with the assembled
(no-BGM) video:
  * Background music: `/v1/video-to-music` generates a music track matched
    to the visuals and editing pace of the video (see `generate_bgm`).
  * Sound effects: `/v1/video-to-sfx` generates a sound-effects track matched
    to the picture, mixed in at a low volume next to the voiceover and BGM
    (see `generate_sfx`).

The integration is fully opt-in and non-breaking:
  * OFF by default. Each mode only runs when the user explicitly selects it
    in the WebUI AND a Sonilo API key is configured (`sonilo_api_key` in
    config.toml, or the `SONILO_API_KEY` environment variable as a fallback).
  * The existing "random" / "custom" BGM code paths are untouched. This module
    only produces audio files; volume, fade-out, loop and mixing all reuse the
    existing audio pipeline in app/services/video.py.
  * Every failure (timeout, HTTP error, broken stream, failed task, oversized
    video) degrades to "continue without this track" and never fails the
    video task.
  * User notice: in these modes the assembled (no-BGM) video is uploaded to
    the Sonilo API to generate the track. Generated music is licensed and safe
    for commercial use per Sonilo's terms (terms apply).
    生成的音乐已获授权、可商用（以条款为准）。
    Generated sound effects are royalty-free (terms apply).
    生成的音效为免版税素材（以条款为准）。

The music API returns an NDJSON event stream: `audio_chunk` (base64 audio
fragments, grouped by stream_index), `title`, `complete` (success terminal
event) and `error` (failure terminal event). Progress events and unparseable
lines are ignored. The generated audio is AAC in an .m4a container.

The SFX API is asynchronous: `POST /v1/video-to-sfx` accepts the upload and
returns a `task_id`; `GET /v1/tasks/{task_id}` is polled until the task is
`succeeded` or `failed`, then the audio artifact is downloaded from the
presigned URL in the task body. `/v1/tasks` is SFX-only: a 404 means a bad
or non-SFX task id (permanent); other poll errors are transient and retried
until the overall timeout.

Config (config.toml, [app] section):
    sonilo_api_key = "..."             # required to enable
    # sonilo_base_url = "https://api.sonilo.com"
    # sonilo_timeout_seconds = 600
    # sonilo_bgm_prompt = ""           # optional style hint for the music
    # sonilo_sfx_prompt = ""           # optional description of the effects
"""

import base64
import binascii
import json
import os
import shutil
import subprocess
import time
from typing import Iterable

import requests
from loguru import logger

from app.config import config

DEFAULT_BASE_URL = "https://api.sonilo.com"
VIDEO_TO_MUSIC_PATH = "/v1/video-to-music"
VIDEO_TO_SFX_PATH = "/v1/video-to-sfx"
TASKS_PATH = "/v1/tasks"
# 后端生成接口的读超时约为 600 秒。生成一旦开始就会计费，客户端过早超时只会
# 浪费一次已经付费的请求，所以默认读超时与后端保持一致，并允许用户覆盖。
DEFAULT_TIMEOUT_SECONDS = 600
_CONNECT_TIMEOUT_SECONDS = 15
# 接口目前拒绝超过 6 分钟的视频；上传前先在本地校验时长，避免白传一次成片。
MAX_VIDEO_DURATION_SECONDS = 360
# 音效接口的时长上限更严格：超过 3 分钟的视频会被后端拒绝。
SFX_MAX_VIDEO_DURATION_SECONDS = 180
# 音效任务的轮询间隔与单次状态查询的读超时。
_POLL_INTERVAL_SECONDS = 5
_POLL_READ_TIMEOUT_SECONDS = 30
# 测试挂钩：单测里替换成 no-op，避免真实等待轮询间隔。
_sleep = time.sleep


class SoniloError(Exception):
    """Sonilo BGM generation failed."""


def get_api_key() -> str:
    """Return the configured Sonilo API key (config.toml first, then env)."""
    api_key = config.app.get("sonilo_api_key", "") or os.getenv("SONILO_API_KEY", "")
    return str(api_key).strip()


def is_enabled() -> bool:
    """True only when a Sonilo API key is configured."""
    return bool(get_api_key())


def generate_bgm(video_path: str, save_path: str, video_duration: float = 0) -> str:
    """
    Upload the assembled (no-BGM) video to Sonilo and save the generated
    background music to `save_path` (.m4a).

    Returns the saved audio file path, or "" on any failure so the caller
    falls back to "no background music". This function never raises — a BGM
    problem must never fail the video task.
    """
    if not is_enabled():
        logger.warning(
            "sonilo bgm skipped: no api key configured, continue without bgm"
        )
        return ""

    if not video_path or not os.path.isfile(video_path):
        logger.warning(f"sonilo bgm skipped: video file not found: {video_path}")
        return ""

    if video_duration and video_duration > MAX_VIDEO_DURATION_SECONDS:
        logger.warning(
            f"sonilo bgm skipped: video duration {video_duration:.1f}s exceeds "
            f"the {MAX_VIDEO_DURATION_SECONDS}s api limit, continue without bgm"
        )
        return ""

    try:
        audio = _request_video_to_music(video_path)
    except Exception as e:
        # 任何失败（超时、HTTP 错误、流中断）都降级为“无背景音乐”，
        # 绝不让配乐问题中断成片任务。
        logger.error(f"sonilo bgm generation failed, continue without bgm: {str(e)}")
        return ""

    try:
        with open(save_path, "wb") as f:
            f.write(audio)
    except OSError as e:
        logger.error(f"failed to save sonilo bgm file, continue without bgm: {str(e)}")
        return ""

    logger.success(f"sonilo bgm generated: {save_path}")
    return save_path


def _error_detail(body: str) -> str:
    try:
        parsed = json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return body
    if isinstance(parsed, dict):
        detail = parsed.get("detail") or parsed.get("error") or parsed.get("message")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
    return body


def _http_error_message(status_code: int, body: str) -> str:
    detail = _error_detail(body)
    if status_code == 401:
        return "invalid sonilo api key, please check the configured key"
    if status_code == 402:
        return detail or "insufficient sonilo account balance"
    if status_code == 413:
        return f"video file too large: {detail}"
    if status_code == 429:
        return f"sonilo rate limit reached: {detail}"
    return f"sonilo api error ({status_code}): {detail}"


def _request_video_to_music(video_path: str) -> bytes:
    base_url = str(config.app.get("sonilo_base_url", "") or DEFAULT_BASE_URL).rstrip(
        "/"
    )
    try:
        timeout_seconds = float(
            config.app.get("sonilo_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
        )
    except (TypeError, ValueError):
        timeout_seconds = DEFAULT_TIMEOUT_SECONDS

    prompt = str(config.app.get("sonilo_bgm_prompt", "") or "").strip()
    data = {"prompt": prompt} if prompt else None
    headers = {"Authorization": f"Bearer {get_api_key()}"}

    logger.info(
        f"generating bgm with sonilo, video: {video_path}, "
        f"read timeout: {timeout_seconds:.0f}s"
    )

    try:
        with open(video_path, "rb") as video_file:
            files = {
                "video": (os.path.basename(video_path), video_file, "video/mp4"),
            }
            # 生成接口非幂等（生成即计费），失败不做自动重试，直接降级。
            with requests.post(
                f"{base_url}{VIDEO_TO_MUSIC_PATH}",
                headers=headers,
                data=data,
                files=files,
                stream=True,
                timeout=(_CONNECT_TIMEOUT_SECONDS, timeout_seconds),
            ) as response:
                if response.status_code >= 400:
                    body = response.content.decode("utf-8", errors="replace")
                    raise SoniloError(
                        _http_error_message(response.status_code, body)
                    )
                return _consume_ndjson_stream(
                    response.iter_lines(decode_unicode=True)
                )
    except requests.exceptions.Timeout as exc:
        raise SoniloError(
            f"sonilo request timed out ({timeout_seconds:.0f}s)"
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise SoniloError(f"sonilo request failed: {str(exc)}") from exc


def _consume_ndjson_stream(lines: Iterable[str]) -> bytes:
    """
    Consume the NDJSON event stream, group base64 audio chunks by
    stream_index and return the first audio track.
    """
    streams = {}
    completed = False
    for line in lines:
        if not line or not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        event_type = event.get("type")
        if event_type == "audio_chunk":
            chunk = event.get("data")
            if not isinstance(chunk, str):
                continue
            try:
                index = int(event.get("stream_index", 0))
            except (TypeError, ValueError):
                continue
            if index < 0:
                continue
            try:
                decoded = base64.b64decode(chunk, validate=True)
            except (binascii.Error, ValueError):
                continue
            streams.setdefault(index, bytearray()).extend(decoded)
        elif event_type == "complete":
            completed = True
        elif event_type == "error":
            message = event.get("message") or event.get("code") or "stream error"
            raise SoniloError(f"sonilo generation failed: {message}")
        # title / stage_start 等进度事件一律忽略。

    if not completed:
        raise SoniloError("sonilo stream ended unexpectedly (no complete event)")
    if not streams:
        raise SoniloError("sonilo stream completed but returned no audio data")
    first_index = sorted(streams)[0]
    return bytes(streams[first_index])


# ---------------------------------------------------------------------------
# Sound effects (/v1/video-to-sfx, asynchronous task pipeline)
# ---------------------------------------------------------------------------


def generate_sfx(video_path: str, save_path: str, video_duration: float = 0) -> str:
    """
    Upload the assembled (no-BGM) video to Sonilo and save the generated
    sound-effects track to `save_path` (.m4a).

    Returns the saved audio file path, or "" on any failure so the caller
    continues without sound effects. Same contract as `generate_bgm`: this
    function never raises — an SFX problem must never fail the video task.
    """
    if not is_enabled():
        logger.warning(
            "sonilo sfx skipped: no api key configured, continue without sfx"
        )
        return ""

    if not video_path or not os.path.isfile(video_path):
        logger.warning(f"sonilo sfx skipped: video file not found: {video_path}")
        return ""

    # 调用方已知时长时直接使用；未知时用 ffprobe 兜底探测（尽力而为，探测
    # 不到就交给后端做最终校验），避免白传一次注定被拒绝的成片。
    duration = video_duration or _probe_video_duration(video_path)
    if duration and duration > SFX_MAX_VIDEO_DURATION_SECONDS:
        logger.warning(
            f"sonilo sfx skipped: video duration {duration:.1f}s exceeds "
            f"the {SFX_MAX_VIDEO_DURATION_SECONDS}s api limit, "
            "continue without sfx"
        )
        return ""

    try:
        audio = _request_video_to_sfx(video_path)
    except Exception as e:
        # 任何失败（超时、HTTP 错误、任务失败、下载失败）都降级为“无音效”，
        # 绝不让音效问题中断成片任务。
        logger.error(f"sonilo sfx generation failed, continue without sfx: {str(e)}")
        return ""

    try:
        with open(save_path, "wb") as f:
            f.write(audio)
    except OSError as e:
        logger.error(f"failed to save sonilo sfx file, continue without sfx: {str(e)}")
        return ""

    logger.success(f"sonilo sfx generated: {save_path}")
    return save_path


def _probe_video_duration(video_path: str) -> float:
    """
    Best-effort local ffprobe duration check. Returns 0.0 when ffprobe is
    unavailable, times out or the output cannot be parsed, so the caller
    falls through and lets the backend make the final call.
    """
    if shutil.which("ffprobe") is None:
        return 0.0
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                video_path,
            ],
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0.0
    if result.returncode != 0:
        return 0.0
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return 0.0


def _request_video_to_sfx(video_path: str) -> bytes:
    base_url = str(config.app.get("sonilo_base_url", "") or DEFAULT_BASE_URL).rstrip(
        "/"
    )
    try:
        timeout_seconds = float(
            config.app.get("sonilo_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
        )
    except (TypeError, ValueError):
        timeout_seconds = DEFAULT_TIMEOUT_SECONDS

    prompt = str(config.app.get("sonilo_sfx_prompt", "") or "").strip()
    data = {"prompt": prompt} if prompt else None
    headers = {"Authorization": f"Bearer {get_api_key()}"}

    logger.info(
        f"generating sfx with sonilo, video: {video_path}, "
        f"task timeout: {timeout_seconds:.0f}s"
    )

    try:
        with open(video_path, "rb") as video_file:
            files = {
                "video": (os.path.basename(video_path), video_file, "video/mp4"),
            }
            # 提交即建任务并计费，接口非幂等，失败不做自动重试，直接降级。
            response = requests.post(
                f"{base_url}{VIDEO_TO_SFX_PATH}",
                headers=headers,
                data=data,
                files=files,
                timeout=(_CONNECT_TIMEOUT_SECONDS, timeout_seconds),
            )
    except requests.exceptions.Timeout as exc:
        raise SoniloError(
            f"sonilo sfx request timed out ({timeout_seconds:.0f}s)"
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise SoniloError(f"sonilo sfx request failed: {str(exc)}") from exc

    if response.status_code >= 400:
        body = response.content.decode("utf-8", errors="replace")
        raise SoniloError(_http_error_message(response.status_code, body))

    task_id = _parse_task_id(response)
    logger.info(f"sonilo sfx task submitted: {task_id}")

    body = _poll_sfx_task(base_url, headers, task_id, timeout_seconds)
    if body.get("status") == "failed":
        raise SoniloError(
            f"sonilo sfx task {task_id} failed: {_task_error_message(body)}"
        )

    audio = body.get("audio")
    if not isinstance(audio, dict) or not audio.get("url"):
        raise SoniloError(
            f"sonilo sfx task {task_id} succeeded but returned no audio artifact"
        )
    return _download_sfx_audio(str(audio["url"]), timeout_seconds)


def _parse_task_id(response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    task_id = body.get("task_id") if isinstance(body, dict) else None
    if not task_id:
        raise SoniloError(
            "sonilo accepted the sfx request but returned no task_id"
        )
    return str(task_id)


def _task_error_message(body: dict) -> str:
    error = body.get("error")
    if isinstance(error, dict):
        message = error.get("message") or error.get("code")
        if isinstance(message, str) and message.strip():
            return message.strip()
    if isinstance(error, str) and error.strip():
        return error.strip()
    return "generation failed"


def _poll_sfx_task(
    base_url: str, headers: dict, task_id: str, timeout_seconds: float
) -> dict:
    """
    Poll `GET /v1/tasks/{task_id}` until the task is terminal
    (succeeded/failed) or `timeout_seconds` elapses.

    `/v1/tasks` is SFX-only: a 404 means a bad or non-SFX task id and can
    never recover, so it fails immediately. Every other error (HTTP or
    network) is transient — the task keeps running on the backend — so
    polling continues until the deadline.
    """
    deadline = time.monotonic() + timeout_seconds
    url = f"{base_url}{TASKS_PATH}/{task_id}"
    while True:
        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=(_CONNECT_TIMEOUT_SECONDS, _POLL_READ_TIMEOUT_SECONDS),
            )
            if response.status_code == 404:
                # 任务 id 无效（或不是音效任务），重试没有意义，立即失败。
                raise SoniloError(
                    f"sonilo sfx task not found: {task_id} "
                    "(invalid or non-sfx task id)"
                )
            if response.status_code >= 400:
                raise requests.exceptions.HTTPError(
                    f"status {response.status_code}"
                )
            body = response.json()
            if isinstance(body, dict):
                if body.get("status") in ("succeeded", "failed"):
                    return body
            else:
                logger.debug(
                    f"sonilo sfx task {task_id}: unexpected response body, "
                    "will retry"
                )
        except SoniloError:
            raise
        except (requests.exceptions.RequestException, ValueError) as exc:
            # 状态查询失败不代表任务失败：任务仍在后端继续执行，
            # 在总超时之内继续轮询即可。
            logger.debug(
                f"sonilo sfx task {task_id}: poll attempt failed ({str(exc)}), "
                "will retry"
            )

        if time.monotonic() >= deadline:
            raise SoniloError(
                f"sonilo sfx task {task_id} did not finish within "
                f"{timeout_seconds:.0f}s"
            )
        _sleep(_POLL_INTERVAL_SECONDS)


def _download_sfx_audio(url: str, timeout_seconds: float) -> bytes:
    # 结果地址是预签名 URL，自带鉴权：绝不能把 API Key 发给存储域名。
    try:
        response = requests.get(
            url, timeout=(_CONNECT_TIMEOUT_SECONDS, timeout_seconds)
        )
    except requests.exceptions.RequestException as exc:
        raise SoniloError(f"sonilo sfx download failed: {str(exc)}") from exc
    if response.status_code >= 400:
        raise SoniloError(
            f"sonilo sfx download failed (status {response.status_code})"
        )
    if not response.content:
        raise SoniloError("sonilo sfx download returned no audio data")
    return response.content
