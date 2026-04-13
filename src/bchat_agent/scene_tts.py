"""
将「二人对谈」剧本文本按角色切块，经豆包 V3 单向流式 TTS 合成后拼接为单条音频。

角色与音色（仅两人）：
- **刘飞** → DOUBAO_TTS_SPEAKER_HOST（如 zh_male_liufei_uranus_bigtts）
- **豆包** → DOUBAO_TTS_SPEAKER_GUEST_A（如 zh_female_mizai_uranus_bigtts）

兼容旧稿行首标签（仅用于解析与播讲，新稿请只用刘飞/豆包）：
- 主持人 → 刘飞；嘉宾A → 豆包；嘉宾B → 刘飞

环境变量：
- DOUBAO_TTS_APP_ID、DOUBAO_TTS_ACCESS_KEY、DOUBAO_TTS_RESOURCE_ID（默认 seed-tts-2.0）
- DOUBAO_TTS_SPEAKER_HOST、DOUBAO_TTS_SPEAKER_GUEST_A（必填其一可用 MODERATOR 回退到刘飞音色）
- 响度（仅两人）：`DOUBAO_TTS_LOUDNESS_HOST`＝刘飞，`DOUBAO_TTS_LOUDNESS_GUEST_A`＝豆包。
  若仍设 `LOUDNESS_MODERATOR`，仅在未设 `LOUDNESS_HOST` 时作为刘飞响度的兼容回退。
- 情感（仅部分音色支持，以火山文档为准）：`DOUBAO_TTS_EMOTION` 对**两人**生效；也可用
  `DOUBAO_TTS_EMOTION_HOST` / `DOUBAO_TTS_EMOTION_GUEST_A` 分别覆盖。可选 `DOUBAO_TTS_EMOTION_SCALE`（浮点）。
- DOUBAO_TTS_LOG_PARAMS=1：每段打印 role、speaker、loudness_rate、emotion 到 stderr
"""

from __future__ import annotations

import os
import re
import sys
import uuid
from pathlib import Path

from .audio_concat import prepend_ffmpeg_dir_to_path
from .doubao_ws_tts_v3 import synthesize_text_sync

# 行首：可选列表符、可选 *、角色（允许「嘉宾 A」空格）、可选 *、中英冒号
_ROLE_HEAD = re.compile(
    r"^\s*(?:[-*]\s+)?\*{0,2}\s*(主持人|嘉宾\s*A|嘉宾\s*B|刘飞|豆包)\s*\*{0,2}\s*[：:]\s*(.*)$"
)


def _normalize_role_key(raw: str) -> str | None:
    """统一为对白里的两个名字：刘飞、豆包（旧标签做音色映射）。"""
    s = re.sub(r"\s+", "", (raw or "").strip())
    if s == "主持人":
        return "刘飞"
    if s == "嘉宾A":
        return "豆包"
    if s == "嘉宾B":
        return "刘飞"
    if s in ("刘飞", "豆包"):
        return s
    return None


def _script_head_preview(script: str, max_lines: int = 14) -> str:
    lines = (script or "").strip().splitlines()[:max_lines]
    return "\n".join(lines) if lines else "（空）"


def _env_int_clamped(name: str, default: int, lo: int, hi: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        v = int(raw)
    except ValueError:
        return default
    return max(lo, min(hi, v))


def _env_int_first(names: tuple[str, ...], lo: int, hi: int) -> int:
    """依次读环境变量，第一个有值的整数生效，否则 0。"""
    for name in names:
        raw = (os.getenv(name) or "").strip()
        if not raw:
            continue
        try:
            return max(lo, min(hi, int(raw)))
        except ValueError:
            continue
    return 0


def _log_params_enabled() -> bool:
    v = (os.getenv("DOUBAO_TTS_LOG_PARAMS") or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def clean_line_for_tts(text: str) -> str:
    """去掉 ** 标记等，避免按字读出星号（2.0 音色下 disable_markdown_filter 限制较多，直接清洗更安全）。"""
    s = text.strip()
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = s.replace("**", "")
    return s.strip()


def parse_script_turns(script: str) -> list[tuple[str, str]]:
    """
    解析剧本为 (角色, 台词) 列表。
    兼容 **刘飞**： / **豆包**：；以及旧稿 **主持人** / **嘉宾A** / **嘉宾B**（见模块说明的映射）。
    """
    turns: list[tuple[str, str]] = []
    current: str | None = None
    buf: list[str] = []

    for line in script.splitlines():
        stripped = line.strip()
        if re.match(r"^##\s*场景\s*\d+", stripped):
            continue
        m = _ROLE_HEAD.match(stripped)
        if m:
            role = _normalize_role_key(m.group(1))
            if role is None:
                if current is not None:
                    buf.append(line)
                continue
            rest = (m.group(2) or "").strip()
            if current is not None and buf:
                body = "\n".join(buf).strip()
                if body:
                    turns.append((current, body))
            current = role
            buf = [rest] if rest else []
        elif current is not None:
            buf.append(line)

    if current is not None and buf:
        body = "\n".join(buf).strip()
        if body:
            turns.append((current, body))

    return turns


def speaker_for_role(role: str, speaker_liufei: str, speaker_doubao: str) -> str:
    if role == "刘飞":
        return speaker_liufei
    if role == "豆包":
        return speaker_doubao
    raise ValueError(f"未知角色: {role}")


def synth_scene_audio(
    script: str,
    *,
    out_path: str | Path,
    app_id: str | None = None,
    access_key: str | None = None,
    resource_id: str | None = None,
    speaker_moderator: str | None = None,
    speaker_guest_a: str | None = None,
    speaker_guest_b: str | None = None,
    speaker_host: str | None = None,
    audio_format: str = "mp3",
    sample_rate: int = 24000,
    speech_rate_host: int = 0,
    speech_rate_guest_a: int = 0,
    speech_rate_moderator: int | None = None,
    speech_rate_guest_b: int | None = None,
    loudness_moderator: int | None = None,
    loudness_guest_b: int | None = None,
    loudness_guest_a: int | None = None,
    loudness_host: int | None = None,
) -> Path:
    """
    按场次剧本逐段合成，顺序拼接写入 out_path（适合 mp3 直接拼接；若遇播放问题可再封装容器）。
    """
    prepend_ffmpeg_dir_to_path()
    app_id = app_id or os.getenv("DOUBAO_TTS_APP_ID", "")
    access_key = access_key or os.getenv("DOUBAO_TTS_ACCESS_KEY", "")
    resource_id = resource_id or os.getenv("DOUBAO_TTS_RESOURCE_ID", "seed-tts-2.0")
    # 刘飞 = HOST（可用旧参数 speaker_host / speaker_moderator 覆盖）；豆包 = GUEST_A
    slf = (
        (speaker_host or "").strip()
        or (speaker_moderator or "").strip()
        or os.getenv("DOUBAO_TTS_SPEAKER_HOST", "").strip()
        or os.getenv("DOUBAO_TTS_SPEAKER_MODERATOR", "").strip()
    )
    sdb = (speaker_guest_a or os.getenv("DOUBAO_TTS_SPEAKER_GUEST_A", "")).strip()

    if not app_id or not access_key:
        raise RuntimeError("请设置 DOUBAO_TTS_APP_ID 与 DOUBAO_TTS_ACCESS_KEY（控制台获取）。")
    if not slf or not sdb:
        raise RuntimeError(
            "二人对谈 TTS：请设置 DOUBAO_TTS_SPEAKER_HOST（刘飞）与 DOUBAO_TTS_SPEAKER_GUEST_A（豆包）。"
        )

    sr_liufei = (
        speech_rate_host
        if speech_rate_host is not None
        else (speech_rate_moderator if speech_rate_moderator is not None else 0)
    )
    sr_doubao = speech_rate_guest_a if speech_rate_guest_a is not None else 0

    lm = (
        loudness_host
        if loudness_host is not None
        else (
            loudness_moderator
            if loudness_moderator is not None
            else _env_int_first(("DOUBAO_TTS_LOUDNESS_HOST", "DOUBAO_TTS_LOUDNESS_MODERATOR"), -50, 100)
        )
    )
    lga = (
        loudness_guest_a
        if loudness_guest_a is not None
        else _env_int_clamped("DOUBAO_TTS_LOUDNESS_GUEST_A", 0, -50, 100)
    )

    emotion_liufei = (os.getenv("DOUBAO_TTS_EMOTION_HOST") or "").strip() or (
        os.getenv("DOUBAO_TTS_EMOTION") or ""
    ).strip() or None
    emotion_doubao = (os.getenv("DOUBAO_TTS_EMOTION_GUEST_A") or "").strip() or (
        os.getenv("DOUBAO_TTS_EMOTION") or ""
    ).strip() or None
    emotion_scale_val: float | None = None
    _es = (os.getenv("DOUBAO_TTS_EMOTION_SCALE") or "").strip()
    if _es:
        try:
            emotion_scale_val = float(_es)
        except ValueError:
            emotion_scale_val = None

    turns = parse_script_turns(script)
    if not turns:
        raise ValueError(
            "剧本中未解析到任何 **刘飞** / **豆包** 台词段落（或旧标签 主持人/嘉宾A/嘉宾B）。"
            "请使用行首标签，例如 **刘飞**： / **豆包**：，后接对白。"
            f"\n--- 正文开头预览 ---\n{_script_head_preview(script)}\n---"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    uid_base = str(uuid.uuid4())
    blob = bytearray()

    for i, (role, raw_text) in enumerate(turns):
        text = clean_line_for_tts(raw_text)
        if not text:
            continue
        spk = speaker_for_role(role, slf, sdb)
        if role == "刘飞":
            sr, lr = sr_liufei, lm
            emo = emotion_liufei
        else:
            sr, lr = sr_doubao, lga
            emo = emotion_doubao
        if _log_params_enabled():
            print(
                f"[bchat TTS] turn={i} role={role} speaker={spk} "
                f"loudness_rate={lr} emotion={emo!r} emotion_scale={emotion_scale_val!r}",
                file=sys.stderr,
            )
        chunk = synthesize_text_sync(
            text=text,
            speaker=spk,
            app_id=app_id,
            access_key=access_key,
            resource_id=resource_id,
            uid=f"{uid_base}-{i}",
            audio_format=audio_format,
            sample_rate=sample_rate,
            speech_rate=sr,
            loudness_rate=lr,
            emotion=emo,
            emotion_scale=emotion_scale_val,
        )
        blob.extend(chunk)

    out_path.write_bytes(bytes(blob))
    return out_path
