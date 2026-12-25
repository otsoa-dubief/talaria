"""100% open-source local voice (STT + optional TTS) using only tools Hermes already ships.

STT backends (`local_stt`):
  * auto     — picks `parakeet` if parakeet-cli + model are installed, else `whisper` (default)
  * whisper  — whisper.cpp (MIT) + ggml-base.bin + Silero VAD, or Hermes local faster-whisper fallback
  * parakeet — parakeet-cli (NVIDIA Parakeet TDT 0.6B v3, CC-BY-4.0, 25 EU languages)

TTS backends (`local_tts`, strictly open-source — never falls back to closed OS voices):
  * off       — silent text-only replies in the capsule (default)
  * auto      — uses Piper when installed in Hermes, else stays silent (`off`)
  * piper     — Hermes speech.synthesis.local Piper VITS
  * kittentts — Hermes speech.synthesis.local KittenTTS (Apache-2.0)
"""

from __future__ import annotations

import base64
import inspect
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .i18n import lang as default_lang

STT_ENGINES = ("auto", "whisper", "parakeet")
TTS_ENGINES = ("off", "auto", "piper", "kittentts")
MAX_AUDIO_BYTES = 10 * 1024 * 1024   # 10 MB (~5 min of 16 kHz mono PCM16 WAV)
MIN_SPEECH_MS = 250                  # clips shorter than 250 ms are clicks/breaths, not commands
MAX_THREADS = 16
DEFAULT_THREADS = 8
_LANG_RE = re.compile(r"^(?:auto|haw|yue|[a-z]{2})$")
# "um" is a real word in German ("um 8 Uhr") and Portuguese ("um cafe"): strip it ONLY for English.
_FILLER_EN_RE = re.compile(r"(?i)(?:^|(?<=\s))(?:um+|uh+|erm+|hmm+)(?:[,\.\s]+|$)")
_FILLER_OTHER_RE = re.compile(r"(?i)(?:^|(?<=\s))(?:uh+|erm+|hmm+|euh+)(?:[,\.\s]+|$)")

# Known Whisper subtitle phantom hallucinations (never real short commands like "continue" or "ok").
_HALLUCINATIONS = frozenset({
    "", "thank you for watching", "thanks for watching", "thanks for listening",
    "merci d'avoir regardé",
    "sous-titres réalisés par la communauté d'amara.org",
    "sous-titres réalisés para la communauté d'amara.org",
    "sous-titrage société radio-canada", "sous-titrage st' 501",
    "subtitles by the amara.org community",
    "[blank_audio]", "(blank audio)", "[silence]", "(silence)", "[music]", "(music)",
    "[applause]", "(applause)", "[laughter]", "(laughter)",
})

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_PROCS: set[Any] = set()
_PID_DIR_RE = re.compile(r"^p(\d+)-")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        try:
            import ctypes  # noqa: PLC0415
            SYNCHRONIZE = 0x00100000
            h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
            if not h:
                return False
            ctypes.windll.kernel32.CloseHandle(h)
            return True
        except Exception:
            return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _stt_temp_root() -> Path:
    root = Path(tempfile.gettempdir()) / "talaria-stt"
    root.mkdir(parents=True, exist_ok=True)
    return root


def cancel_active() -> None:
    """Terminate any running local speech child process so temporary WAV files delete cleanly on exit."""
    with _ACTIVE_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        try:
            proc.kill()
        except Exception:
            pass


def sweep_stale_temp(root: Optional[Path] = None) -> None:
    """Remove only abandoned PID-tagged temp dirs whose owning process has exited."""
    base = root if root is not None else (Path(tempfile.gettempdir()) / "talaria-stt")
    if not base.exists():
        return
    try:
        for entry in base.iterdir():
            if not entry.is_dir():
                continue
            m = _PID_DIR_RE.match(entry.name)
            if not m:
                continue
            if not _pid_alive(int(m.group(1))):
                shutil.rmtree(entry, ignore_errors=True)
    except Exception:
        pass


def as_bool(value: Any, default: bool = True) -> bool:
    """Strict boolean parser: avoids Python's truthy bool('false') trap."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return default


def _subproc_flags() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def resolve_language(configured: str = "", fallback: str = "") -> str:
    """Pin an explicit ISO language code (never auto-detect unless the user explicitly chooses 'auto')."""
    fb_raw = (fallback or default_lang() or "en").strip().lower().replace("_", "-").split("-", 1)[0]
    fb = fb_raw if _LANG_RE.fullmatch(fb_raw) else "en"
    raw = (configured or "").strip().lower().replace("_", "-")
    if raw == "auto":
        return "auto"
    if not raw:
        return fb
    code = raw.split("-", 1)[0]
    return code if _LANG_RE.fullmatch(code) else fb


def strip_fillers(text: str, language: str = "") -> str:
    lang_code = (language or "").strip().lower().split("-", 1)[0]
    pat = _FILLER_EN_RE if lang_code == "en" else _FILLER_OTHER_RE
    cleaned = pat.sub(" ", text or "")
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,")
    return cleaned


def is_hallucination(text: str) -> bool:
    norm = re.sub(r"[\s.!?,…\"'«»\-]+$", "", (text or "").strip().casefold())
    norm = re.sub(r"^[\s.!?,…\"'«»\-]+", "", norm)
    if norm in _HALLUCINATIONS:
        return True
    return not any(ch.isalnum() for ch in norm)


def validate_wav(data: bytes) -> tuple[bool, str]:
    if not data:
        return False, "empty_audio"
    if len(data) > MAX_AUDIO_BYTES:
        return False, "audio_too_large"
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return False, "invalid_wav"
    pos, n = 12, len(data)
    fmt_info = None
    data_size = None
    while pos + 8 <= n:
        cid = data[pos:pos + 4]
        csize = struct.unpack_from("<I", data, pos + 4)[0]
        body = pos + 8
        if body + csize > n:
            return False, "invalid_wav_header"
        if cid == b"fmt " and csize >= 16:
            audio_fmt, channels, sample_rate, byte_rate, _align, bits = struct.unpack_from("<HHIIHH", data, body)
            if audio_fmt != 1 or channels < 1 or sample_rate < 8000 or bits not in (8, 16, 24, 32):
                return False, "invalid_wav_format"
            expected_br = sample_rate * channels * (bits // 8)
            if byte_rate != expected_br:
                return False, "invalid_wav_format"
            fmt_info = (channels, sample_rate, expected_br)
        elif cid == b"data":
            data_size = csize
            if fmt_info is not None:
                break
        pos = body + csize + (csize & 1)
    if fmt_info is None or data_size is None:
        return False, "invalid_wav_format"
    if (data_size * 1000.0 / fmt_info[2]) < MIN_SPEECH_MS:
        return False, "audio_too_short"
    return True, ""


def _whisper_tools_dir() -> Optional[Path]:
    try:
        import pm  # noqa: PLC0415 - provided by Hermes runtime
        installed = pm.installed_package("whispercpp-cpu", allow_outdated=True)
        if installed is not None and installed.binary:
            return Path(installed.binary).resolve().parent
    except Exception:
        pass
    which = shutil.which("whisper-cli") or shutil.which("whisper-cli.exe")
    return Path(which).resolve().parent if which else None


def _whisper_models_dir() -> Path:
    try:
        from speech.transcription.whisper_cpp import _model_dir  # noqa: PLC0415
        return Path(_model_dir())
    except Exception:
        home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
        return home / "cache" / "whisper.cpp"


def _find_binary(name: str) -> Optional[Path]:
    tools = _whisper_tools_dir()
    names = (f"{name}.exe", name) if sys.platform == "win32" else (name,)
    if tools is not None:
        for cand in names:
            p = tools / cand
            if p.exists():
                return p
    for cand in names:
        hit = shutil.which(cand)
        if hit:
            return Path(hit)
    return None


def _clamp_threads(value: Any) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_THREADS
    return max(1, min(MAX_THREADS, n))


def pick_stt_engine(
    configured: str = "auto",
    *,
    model_path: str = "",
    find_binary: Callable[[str], Optional[Path]] = _find_binary,
    models_dir: Callable[[], Path] = _whisper_models_dir,
) -> str:
    """Resolve `auto` to the best locally installed open-source STT engine (`parakeet` if ready, else `whisper`)."""
    eng = (configured or "auto").strip().lower()
    if eng != "auto":
        return eng
    p_bin = find_binary("parakeet-cli")
    if p_bin is not None:
        if model_path:
            p_model = Path(model_path).expanduser()
            # Never feed a custom Whisper model file to parakeet-cli under auto mode.
            if "parakeet" in p_model.name.lower() and p_model.exists():
                return "parakeet"
            return "whisper"
        if (models_dir() / "ggml-parakeet-tdt-0.6b-v3.bin").exists():
            return "parakeet"
    return "whisper"


def _run_cancellable(
    argv: list[str],
    timeout: int = 30,
    cancelled: Optional[Callable[[], bool]] = None,
) -> subprocess.CompletedProcess[str]:
    with _ACTIVE_LOCK:
        if cancelled and cancelled():
            raise RuntimeError("cancelled")
        proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", **_subproc_flags(),
        )
        _ACTIVE_PROCS.add(proc)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)
    except BaseException:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
        raise
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_PROCS.discard(proc)


def transcribe_wav(
    wav_bytes: bytes,
    *,
    engine: str = "auto",
    model_path: str = "",
    language: str = "",
    strip_fillers_on: bool = True,
    threads: int = DEFAULT_THREADS,
    runner: Optional[Callable[..., Any]] = None,
    ensure_models: Optional[Callable[[str], None]] = None,
    find_binary: Callable[[str], Optional[Path]] = _find_binary,
    models_dir: Callable[[], Path] = _whisper_models_dir,
    transcriber_mod: Any = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Transcribe a 16 kHz mono WAV buffer locally using 100% open-source binaries."""
    if cancelled and cancelled():
        return {"ok": False, "error": "cancelled"}
    ok, err = validate_wav(wav_bytes)
    if not ok:
        if err == "audio_too_short":
            return {"ok": True, "text": "", "dropped": err}
        return {"ok": False, "error": err}

    raw_eng = (engine or "auto").strip().lower()
    if raw_eng not in STT_ENGINES:
        return {"ok": False, "error": f"unknown_local_stt:{raw_eng}"}
    eng = pick_stt_engine(raw_eng, model_path=model_path, find_binary=find_binary, models_dir=models_dir)

    lang_code = resolve_language(language)
    t_count = _clamp_threads(threads)
    t0 = time.monotonic()

    # Resolve binaries and prepare models BEFORE writing any temporary WAV to disk.
    binary: Optional[Path]
    mpath: Optional[Path] = None
    vad_path: Optional[Path] = None
    if eng == "parakeet":
        binary = find_binary("parakeet-cli")
        if binary is None:
            return {"ok": False, "error": "parakeet-cli not found in Hermes tools."}
        mpath = Path(model_path).expanduser() if model_path else (models_dir() / "ggml-parakeet-tdt-0.6b-v3.bin")
        if not mpath.exists():
            return {"ok": False, "error": f"Parakeet model missing ({mpath})."}
    else:
        binary = find_binary("whisper-cli")
        if binary is not None:
            mdir = models_dir()
            mpath = Path(model_path).expanduser() if model_path else (mdir / "ggml-base.bin")
            vad_path = mdir / "ggml-silero-v6.2.0.bin"
            # Only download when the Whisper model itself is missing — never stall offline for optional Silero VAD.
            if not model_path and not mpath.exists():
                try:
                    if ensure_models is not None:
                        ensure_models("base")
                    else:
                        from speech.transcription.whisper_cpp import ensure_whisper_cpp_models  # noqa: PLC0415
                        ensure_whisper_cpp_models("base")
                except Exception as exc:
                    if not mpath.exists():
                        return {"ok": False, "error": f"whisper model download failed: {type(exc).__name__}: {exc}"}
            if not mpath.exists():
                return {"ok": False, "error": f"Whisper model missing ({mpath})."}

    if cancelled and cancelled():
        return {"ok": False, "error": "cancelled"}

    with tempfile.TemporaryDirectory(prefix=f"p{os.getpid()}-", dir=str(_stt_temp_root())) as td:
        tmp = Path(td)
        wav_file = tmp / "input.wav"
        out_prefix = tmp / "transcript"
        wav_file.write_bytes(wav_bytes)

        if eng == "whisper" and binary is None:
            return _transcribe_hermes_fallback(wav_file, lang_code, strip_fillers_on, t0, transcriber_mod=transcriber_mod)

        if eng == "parakeet":
            argv = [str(binary), "-m", str(mpath), "-f", str(wav_file), "-t", str(t_count),
                    "-ng", "-otxt", "-of", str(out_prefix), "-np"]
        else:
            argv = [str(binary), "-m", str(mpath), "-f", str(wav_file), "-l", lang_code,
                    "-t", str(t_count), "-bs", "1", "-bo", "1", "-ng", "-nt", "-otxt",
                    "-of", str(out_prefix)]
            if vad_path is not None and vad_path.exists():
                argv += ["--vad", "-vm", str(vad_path), "-vsd", "500"]

        if cancelled and cancelled():
            return {"ok": False, "error": "cancelled"}

        try:
            if runner is not None:
                proc = runner(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=30, check=False, **_subproc_flags())
            else:
                proc = _run_cancellable(argv, timeout=30, cancelled=cancelled)
        except Exception as exc:
            return {"ok": False, "error": f"{eng} failed: {type(exc).__name__}: {exc}"}

        if getattr(proc, "returncode", 1) != 0:
            detail = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "").strip()[:240]
            return {"ok": False, "error": f"{eng} exited {proc.returncode}: {detail}"}

        txt_file = tmp / "transcript.txt"
        raw_text = txt_file.read_text(encoding="utf-8", errors="replace").strip() if txt_file.exists() else (getattr(proc, "stdout", "") or "").strip()

    ms = round((time.monotonic() - t0) * 1000)
    text = strip_fillers(raw_text, lang_code) if strip_fillers_on else raw_text.strip()
    if is_hallucination(text):
        return {"ok": True, "text": "", "dropped": "hallucination", "ms": ms, "engine": eng}
    return {"ok": True, "text": text, "ms": ms, "engine": eng}


def _clip_reply(text: str, limit: int = 600) -> str:
    words = (text or "").strip()
    if len(words) <= limit:
        return words
    head = words[:limit]
    for sep in (". ", "! ", "? ", "\n", " "):
        cut = head.rfind(sep)
        if cut >= limit // 2:
            return head[:cut + (0 if sep in ("\n", " ") else 1)].strip()
    return head.strip()


def _transcribe_hermes_fallback(
    wav_file: Path,
    lang_code: str,
    strip_fillers_on: bool,
    t0: float,
    *,
    transcriber_mod: Any = None,
) -> dict[str, Any]:
    """Strictly local-only fallback (macOS/Linux where Hermes uses faster-whisper). Never calls cloud STT."""
    try:
        if transcriber_mod is None:
            from speech.transcription import transcriber as transcriber_mod  # noqa: PLC0415
        import importlib.util  # noqa: PLC0415
        direct_local = getattr(transcriber_mod, "_transcribe_local", None)
        local_only = getattr(transcriber_mod, "transcribe_audio_local_fallback", None)
        # Prefer Hermes's public local fallback unless faster_whisper is genuinely installed and direct supports language.
        has_fw = bool(getattr(transcriber_mod, "_FASTER_WHISPER_READY", False)) or importlib.util.find_spec("faster_whisper") is not None
        if has_fw and callable(direct_local) and "language" in inspect.signature(direct_local).parameters:
            res = direct_local(str(wav_file), "base", language=None if lang_code == "auto" else lang_code)
        elif callable(local_only):
            res = local_only(str(wav_file))
        else:
            return {"ok": False, "error": "No local open-source STT binary or faster-whisper backend available."}
    except Exception as exc:
        return {"ok": False, "error": f"Local STT fallback failed ({type(exc).__name__}: {exc})."}
    ms = round((time.monotonic() - t0) * 1000)
    if not isinstance(res, dict) or not res.get("success", True):
        return {"ok": False, "error": str((res or {}).get("error") or "transcription_failed"), "ms": ms}
    raw_text = str(res.get("transcript") or res.get("text") or "").strip()
    text = strip_fillers(raw_text, lang_code) if strip_fillers_on else raw_text
    if is_hallucination(text):
        return {"ok": True, "text": "", "dropped": "hallucination", "ms": ms, "engine": "hermes-local"}
    return {"ok": True, "text": text, "ms": ms, "engine": "hermes-local"}


def transcribe_b64(
    audio_b64: str,
    setting: Callable[[str, Any], Any],
    *,
    language: str = "",
    **overrides: Any,
) -> dict[str, Any]:
    if not audio_b64 or len(audio_b64) > (MAX_AUDIO_BYTES * 4 // 3) + 64:
        return {"ok": False, "error": "invalid_audio_payload"}
    try:
        raw = base64.b64decode(audio_b64, validate=True)
    except Exception:
        return {"ok": False, "error": "invalid_base64"}
    return transcribe_wav(
        raw,
        engine=str(setting("local_stt", "auto") or "auto"),
        model_path=str(setting("local_stt_model", "") or ""),
        language=language or str(setting("local_language", "") or ""),
        **overrides,
    )


def _hermes_tts_config() -> dict[str, Any]:
    for mod_name in ("tools.tts_tool", "speech.synthesis.tts"):
        try:
            mod = __import__(mod_name, fromlist=["_load_tts_config"])
            fn = getattr(mod, "_load_tts_config", None)
            if callable(fn):
                cfg = fn()
                if isinstance(cfg, dict):
                    return cfg
        except Exception:
            pass
    return {}


def synthesize(
    text: str,
    setting: Callable[[str, Any], Any],
    *,
    tts_mod: Any = None,
    tts_config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Optional 100% open-source TTS via Hermes speech.synthesis.local (never proprietary OS voices)."""
    engine = str(setting("local_tts", "off") or "off").strip().lower()
    words = _clip_reply(text)
    if engine == "off" or not words:
        return {"ok": True, "audio": "", "mime": ""}
    if engine not in TTS_ENGINES:
        return {"ok": False, "error": f"unknown_local_tts:{engine}"}
    try:
        if tts_mod is None:
            from speech.synthesis import local as tts_mod  # noqa: PLC0415
    except Exception as exc:
        if engine == "auto":
            return {"ok": True, "audio": "", "mime": ""}
        return {"ok": False, "error": f"Hermes local TTS unavailable: {type(exc).__name__}: {exc}"}
    with tempfile.TemporaryDirectory(prefix="talaria-tts-") as td:
        out_path = str(Path(td) / "reply.wav")
        try:
            if engine in ("auto", "piper"):
                fn = getattr(tts_mod, "_generate_piper_tts", None) or getattr(tts_mod, "_generate_piper", None)
            else:
                fn = getattr(tts_mod, "_generate_kittentts", None)
            if not callable(fn):
                if engine == "auto":
                    return {"ok": True, "audio": "", "mime": ""}
                return {"ok": False, "error": f"{engine} generator not available in this Hermes build."}
            cfg = tts_config if isinstance(tts_config, dict) else _hermes_tts_config()
            written = fn(words, out_path, cfg)
            wav = Path(written or out_path).read_bytes()
            return {"ok": True, "audio": base64.b64encode(wav).decode("ascii"), "mime": "audio/wav"}
        except Exception as exc:
            if engine == "auto":
                return {"ok": True, "audio": "", "mime": ""}
            return {"ok": False, "error": f"{engine} unavailable ({type(exc).__name__}: {exc})"}
