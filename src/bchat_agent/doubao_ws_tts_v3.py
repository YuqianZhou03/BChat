"""
豆包「语音合成大模型」WebSocket 单向流式 V3。

协议与字段以火山文档为准：
https://www.volcengine.com/docs/6561/1719100
端点：wss://openspeech.bytedance.com/api/v3/tts/unidirectional/stream

鉴权 Header：X-Api-App-Id、X-Api-Access-Key、X-Api-Resource-Id（如 seed-tts-2.0）。
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
import struct
import uuid
from typing import Any

import websockets
from websockets.exceptions import InvalidStatus

WS_URL = "wss://openspeech.bytedance.com/api/v3/tts/unidirectional/stream"

# 下行事件（文档 2.3）
EVENT_SESSION_FINISHED = 152
EVENT_TTS_SENTENCE_START = 350
EVENT_TTS_SENTENCE_END = 351
EVENT_TTS_RESPONSE = 352
# 关闭连接
EVENT_FINISH_CONNECTION = 2
EVENT_CONNECTION_FINISHED = 52

# Message type (高 4 bit)
MSG_FULL_CLIENT_REQUEST = 0x1
MSG_FULL_SERVER_RESPONSE = 0x9
MSG_AUDIO_ONLY_RESPONSE = 0xB
MSG_ERROR_INFORMATION = 0xF

# Message type specific flags：含 event 编号
FLAG_WITH_EVENT = 0x4

SERIALIZATION_JSON = 0x1
SERIALIZATION_RAW = 0x0
COMPRESSION_NONE = 0x0
COMPRESSION_GZIP = 0x1


def _normalize_cred(value: str) -> str:
    """去掉首尾空白与 UTF-8 BOM，避免 .env 复制带入不可见字符导致 401。"""
    s = (value or "").strip()
    if s.startswith("\ufeff"):
        s = s.lstrip("\ufeff")
    return s


def _build_send_text_frame(payload: dict[str, Any]) -> bytes:
    """SendText：Full client request，无 event 编号（文档 2.4）。"""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    header = bytes(
        [
            0x11,  # v1 + 4-byte header
            (MSG_FULL_CLIENT_REQUEST << 4) | 0x0,  # no event
            (SERIALIZATION_JSON << 4) | COMPRESSION_NONE,
            0x00,
        ]
    )
    return header + struct.pack(">I", len(body)) + body


def _build_finish_connection_frame() -> bytes:
    """FinishConnection，event=2（文档 2.4）。"""
    header = bytes(
        [
            0x11,
            (MSG_FULL_CLIENT_REQUEST << 4) | FLAG_WITH_EVENT,
            (SERIALIZATION_JSON << 4) | COMPRESSION_NONE,
            0x00,
        ]
    )
    meta = b"{}"
    return (
        header
        + struct.pack(">I", EVENT_FINISH_CONNECTION)
        + struct.pack(">I", len(meta))
        + meta
    )


def _parse_server_frame(data: bytes) -> dict[str, Any]:
    """解析服务端二进制帧（含 event + session_id + payload）。"""
    if len(data) < 4:
        raise ValueError("帧过短")
    msg_type = (data[1] >> 4) & 0xF
    flags = data[1] & 0xF
    serialization = (data[2] >> 4) & 0xF
    compression = data[2] & 0xF

    if msg_type == MSG_ERROR_INFORMATION:
        code = struct.unpack_from(">I", data, 4)[0] if len(data) >= 8 else -1
        body = data[8:] if len(data) > 8 else b""
        try:
            err_obj = json.loads(body.decode("utf-8")) if body else {}
        except json.JSONDecodeError:
            err_obj = {"raw": body.decode("utf-8", errors="replace")}
        raise RuntimeError(f"TTS 错误: code={code}, detail={err_obj}")

    pos = 4
    if flags & FLAG_WITH_EVENT:
        if len(data) < pos + 4:
            raise ValueError("缺少 event")
        event = struct.unpack_from(">I", data, pos)[0]
        pos += 4
    else:
        event = None

    if msg_type in (MSG_FULL_SERVER_RESPONSE, MSG_AUDIO_ONLY_RESPONSE):
        if len(data) < pos + 4:
            raise ValueError("缺少 session_id 长度")
        sid_len = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        if len(data) < pos + sid_len + 4:
            raise ValueError("session_id 或 payload 长度不完整")
        session_id = data[pos : pos + sid_len].decode("utf-8")
        pos += sid_len
        plen = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        if len(data) < pos + plen:
            raise ValueError("payload 截断")
        payload = data[pos : pos + plen]
        if compression == COMPRESSION_GZIP:
            payload = gzip.decompress(payload)
        return {
            "msg_type": msg_type,
            "event": event,
            "session_id": session_id,
            "serialization": serialization,
            "payload": payload,
        }

    raise NotImplementedError(f"未处理的 message type: {msg_type}, flags={flags}")


def _audio_bytes_from_tts_response(serialization: int, payload: bytes) -> bytes:
    """从 TTSResponse 的 payload 取出音频二进制。"""
    if serialization == SERIALIZATION_RAW:
        return payload
    if serialization == SERIALIZATION_JSON:
        try:
            obj = json.loads(payload.decode("utf-8"))
        except json.JSONDecodeError:
            return payload
        if isinstance(obj, dict):
            for key in ("audio", "data", "content", "audio_data"):
                v = obj.get(key)
                if isinstance(v, str):
                    try:
                        return base64.b64decode(v)
                    except Exception:
                        continue
                if isinstance(v, (bytes, bytearray)):
                    return bytes(v)
        return payload
    return payload


async def synthesize_text(
    *,
    text: str,
    speaker: str,
    app_id: str,
    access_key: str,
    resource_id: str,
    uid: str | None = None,
    audio_format: str = "mp3",
    sample_rate: int = 24000,
    speech_rate: int = 0,
    loudness_rate: int = 0,
    emotion: str | None = None,
    emotion_scale: float | None = None,
    recv_timeout_s: float = 120.0,
) -> bytes:
    """
    单次合成：新建一条 WebSocket 连接，发送全文，收齐流式音频后关闭连接。

    文档说明单向流式在「文本转 TTS 阶段」不需要客户端发送上行 event 帧，仅需 SendText。

    emotion / emotion_scale：写入 audio_params（若提供）；是否生效取决于 speaker 与控制台文档。
    """
    app_id = _normalize_cred(app_id)
    access_key = _normalize_cred(access_key)
    resource_id = _normalize_cred(resource_id)
    if not app_id or not access_key:
        raise ValueError("app_id / access_key 为空")

    uid = uid or str(uuid.uuid4())
    # 文档表为 X-Api-App-Id；网关 CORS 白名单为 X-Api-App-Key，实际建连需二者之一或并存，这里双发避免 grant 查不到
    headers = [
        ("X-Api-App-Id", app_id),
        ("X-Api-App-Key", app_id),
        ("X-Api-Access-Key", access_key),
        ("X-Api-Resource-Id", resource_id),
        ("X-Api-Request-Id", str(uuid.uuid4())),
    ]

    audio_params: dict[str, Any] = {
        "format": audio_format,
        "sample_rate": sample_rate,
        "speech_rate": speech_rate,
        "loudness_rate": loudness_rate,
    }
    em = (emotion or "").strip()
    if em:
        audio_params["emotion"] = em
    if emotion_scale is not None:
        audio_params["emotion_scale"] = emotion_scale

    req: dict[str, Any] = {
        "user": {"uid": uid},
        "req_params": {
            "text": text,
            "speaker": speaker,
            "audio_params": audio_params,
        },
    }

    audio_chunks: list[bytes] = []

    _ws401_hint = (
        "WebSocket 握手被拒绝（HTTP 401）。若服务端提示 load grant / grant not found：\n"
        "• 必须在「豆包语音」控制台同一应用下复制 App ID 与 Access Token（勿用 Secret Key）；\n"
        "• Token 过期或重置后需更新 .env；子账号需有该应用权限；\n"
        "• 确认已开通语音合成大模型计费/试用，且 DOUBAO_TTS_RESOURCE_ID=seed-tts-2.0（2.0 音色）。\n"
        "• .env 勿加引号，保存 UTF-8。\n"
    )

    try:
        async with websockets.connect(
            WS_URL,
            additional_headers=headers,
            max_size=None,
        ) as ws:
            await ws.send(_build_send_text_frame(req))

            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=recv_timeout_s)
                if isinstance(raw, str):
                    continue
                parsed = _parse_server_frame(raw)
                ev = parsed.get("event")
                ser = parsed["serialization"]
                payload = parsed["payload"]

                if ev == EVENT_TTS_RESPONSE:
                    audio_chunks.append(_audio_bytes_from_tts_response(ser, payload))
                elif ev == EVENT_SESSION_FINISHED:
                    meta = json.loads(payload.decode("utf-8"))
                    code = meta.get("status_code")
                    if code not in (20000000, None) and code != 0:
                        raise RuntimeError(f"SessionFinished 异常: {meta}")
                    break

            await ws.send(_build_finish_connection_frame())
            for _ in range(64):
                raw = await asyncio.wait_for(ws.recv(), timeout=recv_timeout_s)
                if isinstance(raw, str):
                    continue
                try:
                    fin_p = _parse_server_frame(raw)
                except (NotImplementedError, ValueError):
                    continue
                if fin_p.get("event") == EVENT_CONNECTION_FINISHED:
                    break
    except InvalidStatus as e:
        extra = ""
        logid = ""
        resp = getattr(e, "response", None)
        if resp is not None:
            hdrs = getattr(resp, "headers", None)
            if hdrs is not None:
                logid = hdrs.get("X-Tt-Logid") or hdrs.get("x-tt-logid") or ""
            raw_body = getattr(resp, "body", None)
            if raw_body:
                try:
                    err_json = json.loads(bytes(raw_body).decode("utf-8"))
                    if isinstance(err_json, dict) and err_json.get("error"):
                        extra = f"服务端 error 字段: {err_json.get('error')}\n"
                except (json.JSONDecodeError, UnicodeDecodeError):
                    extra = f"响应体: {bytes(raw_body)[:200]!r}\n"
        status = getattr(resp, "status_code", "?") if resp is not None else "?"
        tail = f"HTTP {status}" + (f", X-Tt-Logid={logid}" if logid else "")
        raise RuntimeError(_ws401_hint + extra + tail) from e

    out = b"".join(audio_chunks)
    if not out:
        raise RuntimeError("未收到任何音频帧：请检查 speaker、Resource-Id 与鉴权是否正确。")
    return out


def synthesize_text_sync(**kwargs: Any) -> bytes:
    return asyncio.run(synthesize_text(**kwargs))
