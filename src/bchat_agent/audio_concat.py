"""
多段 MP3 拼接为一条整轨。

优先使用 ffmpeg concat demuxer（无损、接缝稳）；若本机无 ffmpeg，则回退为字节级直连拼接
（同编码参数时多数播放器可播，偶有接缝杂音；安装 ffmpeg 后可消除）。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def prepend_ffmpeg_dir_to_path() -> None:
    """若设置了 BCHAT_FFMPEG_DIR，将其置于 PATH 最前，便于找到 ffmpeg/ffprobe。"""
    d = (os.getenv("BCHAT_FFMPEG_DIR") or "").strip().strip('"')
    if d and os.path.isdir(d):
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


def resolve_ffmpeg_executable() -> str | None:
    """解析 ffmpeg 可执行文件路径。"""
    for key in ("BCHAT_FFMPEG", "FFMPEG_BINARY"):
        v = (os.getenv(key) or "").strip().strip('"')
        if v:
            p = Path(v)
            if p.is_file():
                return str(p.resolve())
    d = (os.getenv("BCHAT_FFMPEG_DIR") or "").strip().strip('"')
    if d:
        exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        cand = Path(d) / exe
        if cand.is_file():
            return str(cand.resolve())
    w = shutil.which("ffmpeg")
    return str(Path(w).resolve()) if w else None


def concat_mp3_tracks(scene_paths: list[Path], out_path: Path) -> tuple[bool, str]:
    """
    将 scene_paths 按顺序拼成 out_path。
    返回 (是否成功, 说明或错误信息)。
    """
    paths = [p for p in scene_paths if p.is_file()]
    if not paths:
        return False, "无有效 MP3 输入文件"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if len(paths) == 1:
        shutil.copyfile(paths[0], out_path)
        return True, "单段：已复制为整轨"

    prepend_ffmpeg_dir_to_path()
    ffmpeg = resolve_ffmpeg_executable()
    list_path = out_path.parent / "_bchat_concat_list.txt"

    if ffmpeg:
        try:
            lines: list[str] = []
            for p in paths:
                posix = p.resolve().as_posix().replace("'", "'\\''")
                lines.append(f"file '{posix}'")
            list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            r = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(list_path),
                    "-c",
                    "copy",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            list_path.unlink(missing_ok=True)
            if r.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
                return True, "ffmpeg concat（-c copy）"
        except OSError:
            try:
                list_path.unlink(missing_ok=True)
            except OSError:
                pass

    # 无 ffmpeg 或 ffmpeg 失败：二进制拼接（豆包各段常为相同 MP3 参数，多数情况可播）
    try:
        with out_path.open("wb") as out:
            for p in paths:
                out.write(p.read_bytes())
        hint = ""
        if not ffmpeg:
            hint = "（未找到 ffmpeg：已用字节拼接；安装 ffmpeg 并设 BCHAT_FFMPEG_DIR 可改用无损拼接）"
        return True, f"binary-concat{hint}"
    except OSError as e:
        return False, str(e)
