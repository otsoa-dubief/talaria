"""Tests for 100% open-source local voice (`talaria.local_voice`), `commands` wiring, and `brain.serve()`."""

from __future__ import annotations

import base64
import json
import os
import queue
import struct
import threading
from pathlib import Path
from types import SimpleNamespace as NS

from talaria import brain, commands, local_voice


def _make_wav(
    duration_ms: int = 500,
    sample_rate: int = 16000,
    *,
    audio_fmt: int = 1,
    channels: int = 1,
    bits: int = 16,
    byte_rate: int | None = None,
) -> bytes:
    samples = int(sample_rate * duration_ms / 1000)
    data = b"\x00\x01" * samples
    br = (sample_rate * channels * (bits // 8)) if byte_rate is None else byte_rate
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(data), b"WAVE",
        b"fmt ", 16, audio_fmt, channels, sample_rate, br, max(1, channels * (bits // 8)), bits,
        b"data", len(data),
    )
    return header + data


def test_wav_validation_boundaries_german_fillers_stale_sweep_and_auto_engine(tmp_path: Path):
    # Full validate_wav boundary matrix (channel, sample rate, bit depth, exact 250 ms & max-size boundaries)
    assert local_voice.validate_wav(b"") == (False, "empty_audio")
    assert local_voice.validate_wav(b"X" * (local_voice.MAX_AUDIO_BYTES + 1)) == (False, "audio_too_large")
    assert local_voice.validate_wav(b"NOT_A_WAV" * 10) == (False, "invalid_wav")
    assert local_voice.validate_wav(_make_wav(500)[:-10]) == (False, "invalid_wav_header")
    assert local_voice.validate_wav(_make_wav(500, audio_fmt=3)) == (False, "invalid_wav_format")
    assert local_voice.validate_wav(_make_wav(500, channels=0, byte_rate=0)) == (False, "invalid_wav_format")
    assert local_voice.validate_wav(_make_wav(500, sample_rate=4000)) == (False, "invalid_wav_format")
    assert local_voice.validate_wav(_make_wav(500, bits=12, byte_rate=24000)) == (False, "invalid_wav_format")
    assert local_voice.validate_wav(_make_wav(500, byte_rate=9999)) == (False, "invalid_wav_format")
    assert local_voice.validate_wav(_make_wav(249)) == (False, "audio_too_short")
    assert local_voice.validate_wav(_make_wav(250)) == (True, "")

    # Filler stripping preserves German "um", strips English "um" only in English
    assert local_voice.strip_fillers("euh, ouvre Notes", "fr") == "ouvre Notes"
    assert local_voice.strip_fillers("um, open Notes", "en") == "open Notes"
    assert local_voice.strip_fillers("Stell den Wecker um 8 Uhr", "de") == "Stell den Wecker um 8 Uhr"
    assert local_voice.strip_fillers("Schalte das Licht um", "de") == "Schalte das Licht um"
    assert local_voice.strip_fillers("Stell den Wecker um 8 Uhr", "auto") == "Stell den Wecker um 8 Uhr"
    assert local_voice.is_hallucination("Thank you for watching.") is True
    assert local_voice.is_hallucination("ouvre Notes") is False
    assert local_voice._clamp_threads(float("inf")) == local_voice.DEFAULT_THREADS

    # PID-tagged stale temp sweep deletes ONLY dead-PID dirs and preserves live-PID & unrelated dirs
    sweep_root = tmp_path / "stt-root"
    sweep_root.mkdir()
    live_dir = sweep_root / f"p{os.getpid()}-live"
    dead_dir = sweep_root / "p99999999-dead"
    other_dir = sweep_root / "unrelated-dir"
    for d in (live_dir, dead_dir, other_dir):
        d.mkdir()
        (d / "input.wav").write_bytes(b"x")
    local_voice.sweep_stale_temp(sweep_root)
    assert live_dir.exists() and other_dir.exists() and not dead_dir.exists()

    # Auto selection: Parakeet preferred when default model exists, but custom Whisper path STILL selects whisper!
    p_bin = tmp_path / "parakeet-cli"
    p_bin.write_bytes(b"bin")
    (tmp_path / "ggml-parakeet-tdt-0.6b-v3.bin").write_bytes(b"model")
    whisper_custom = tmp_path / "my-whisper-large.bin"
    whisper_custom.write_bytes(b"w")
    assert local_voice.pick_stt_engine("auto", find_binary=lambda _n: None, models_dir=lambda: tmp_path) == "whisper"
    assert local_voice.pick_stt_engine("auto", find_binary=lambda n: p_bin if n == "parakeet-cli" else None, models_dir=lambda: tmp_path) == "parakeet"
    assert local_voice.pick_stt_engine("auto", model_path=str(whisper_custom), find_binary=lambda n: p_bin if n == "parakeet-cli" else None, models_dir=lambda: tmp_path) == "whisper"
    assert local_voice.pick_stt_engine("whisper", find_binary=lambda n: p_bin if n == "parakeet-cli" else None, models_dir=lambda: tmp_path) == "whisper"


def test_transcribe_wav_b64_offline_vad_cancellation_and_fallback_selection(tmp_path: Path):
    # Exact base64 validation errors (empty, oversize, strict invalid char inside valid base64)
    assert local_voice.transcribe_wav(b"bad")["ok"] is False
    assert local_voice.transcribe_wav(_make_wav(100)) == {"ok": True, "text": "", "dropped": "audio_too_short"}
    assert local_voice.transcribe_b64("", lambda _k, d=None: d) == {"ok": False, "error": "invalid_audio_payload"}
    assert local_voice.transcribe_b64("A" * ((local_voice.MAX_AUDIO_BYTES * 4 // 3) + 100), lambda _k, d=None: d) == {"ok": False, "error": "invalid_audio_payload"}
    wav = _make_wav(400)
    corrupt_b64 = base64.b64encode(wav).decode("ascii")[:10] + "!" + base64.b64encode(wav).decode("ascii")[10:]
    assert local_voice.transcribe_b64(corrupt_b64, lambda _k, d=None: d) == {"ok": False, "error": "invalid_base64"}

    # Pre-cancelled transcription stops BEFORE creating any WAV or spawning any process
    assert local_voice.transcribe_wav(wav, cancelled=lambda: True) == {"ok": False, "error": "cancelled"}

    w_bin = tmp_path / "whisper-cli"
    w_bin.write_bytes(b"bin")
    (tmp_path / "ggml-base.bin").write_bytes(b"m")
    custom_model = tmp_path / "custom-whisper.bin"
    custom_model.write_bytes(b"m2")
    downloads = []
    seen_argv = []

    def _fake_run(argv, **_kw):
        seen_argv.append(argv)
        of_idx = argv.index("-of")
        Path(argv[of_idx + 1] + ".txt").write_text("euh ouvre Notes", encoding="utf-8")
        return NS(returncode=0, stdout="", stderr="")

    # Missing optional VAD MUST NOT invoke ensure_models when ggml-base.bin is already present!
    res = local_voice.transcribe_b64(
        base64.b64encode(wav).decode("ascii"),
        lambda k, d=None: {"local_stt": "auto", "local_language": "fr"}.get(k, d),
        runner=_fake_run,
        ensure_models=lambda sz: downloads.append(sz),
        find_binary=lambda n: w_bin if n == "whisper-cli" else None,
        models_dir=lambda: tmp_path,
    )
    assert res["ok"] is True and res["text"] == "ouvre Notes" and downloads == []
    assert "-l" in seen_argv[-1] and seen_argv[-1][seen_argv[-1].index("-l") + 1] == "fr"

    # Custom model path forwarded via transcribe_b64
    res_c = local_voice.transcribe_b64(
        base64.b64encode(wav).decode("ascii"),
        lambda k, d=None: {"local_stt": "whisper", "local_stt_model": str(custom_model), "local_language": "de"}.get(k, d),
        runner=_fake_run,
        find_binary=lambda n: w_bin if n == "whisper-cli" else None,
        models_dir=lambda: tmp_path,
    )
    assert res_c["ok"] is True and seen_argv[-1][seen_argv[-1].index("-m") + 1] == str(custom_model)

    # Local-only fallback: when faster-whisper is NOT ready, uses public transcribe_audio_local_fallback (never lazy-installs or calls cloud!)
    called = []

    class _FallbackNoFW:
        _FASTER_WHISPER_READY = False

        def transcribe_audio(self, _p):
            raise AssertionError("cloud transcribe_audio must never be called")

        def _transcribe_local(self, _p, _m, language=None):
            raise AssertionError("must not call _transcribe_local when faster-whisper is not installed")

        def transcribe_audio_local_fallback(self, _p):
            called.append("public-local")
            return {"success": True, "transcript": "descends"}

    res_fb = local_voice.transcribe_wav(wav, engine="whisper", language="fr", find_binary=lambda _n: None, transcriber_mod=_FallbackNoFW())
    assert res_fb["ok"] is True and res_fb["text"] == "descends" and called == ["public-local"]

    # When faster-whisper IS ready, passes language to _transcribe_local
    fw_langs = []

    class _FallbackWithFW:
        _FASTER_WHISPER_READY = True

        def _transcribe_local(self, _p, _m, language=None):
            fw_langs.append(language)
            return {"success": True, "transcript": "remonte"}

    res_fw = local_voice.transcribe_wav(wav, engine="whisper", language="fr", find_binary=lambda _n: None, transcriber_mod=_FallbackWithFW())
    assert res_fw["ok"] is True and res_fw["text"] == "remonte" and fw_langs == ["fr"]

    # TTS off / auto without piper returns silent ok
    assert local_voice.synthesize("Bonjour", lambda k, d=None: "off") == {"ok": True, "audio": "", "mime": ""}
    assert local_voice.synthesize("Bonjour", lambda k, d=None: "auto", tts_mod=object()) == {"ok": True, "audio": "", "mime": ""}


def test_commands_local_engine_heard_validation_bool_parsing_and_token_refusal():
    saved: dict = {"local_hands_free": "false"}
    setting = lambda k, d=None: saved.get(k, d)
    res = commands.choose(setting, lambda k, v: saved.__setitem__(k, v), voice="local")
    assert res["ok"] is True and saved["live_engine"] == "local"
    assert res["local_hands_free"] is False
    assert commands.engine(setting) == "local"

    assert commands.choose(setting, lambda k, v: saved.__setitem__(k, v), heard="cedar")["ok"] is False
    assert commands.choose(setting, lambda k, v: saved.__setitem__(k, v), heard="piper")["ok"] is True
    assert saved["local_tts"] == "piper"

    tok = commands.token_payload(setting)
    assert tok["ok"] is False and tok["engine"] == "local"


def test_brain_serve_deterministic_supersede_tts_off_skip_and_clean_quit(monkeypatch):
    gate = threading.Event()
    started_r1 = threading.Event()
    r3_read = threading.Event()
    transcribed_langs: list[str] = []
    synth_calls: list[str] = []

    def _fake_transcribe(_a, _s, language="", cancelled=None):
        if not started_r1.is_set():
            started_r1.set()
            gate.wait(timeout=5)
        transcribed_langs.append(language)
        return {"ok": True, "text": f"hello ({language})", "engine": "whisper"}

    def _fake_synth(text, _s):
        synth_calls.append(text)
        return {"ok": True, "audio": base64.b64encode(b"wav").decode("ascii"), "mime": "audio/wav"}

    monkeypatch.setattr(local_voice, "sweep_stale_temp", lambda *_a, **_k: None)
    monkeypatch.setattr(local_voice, "transcribe_b64", _fake_transcribe)
    monkeypatch.setattr(local_voice, "synthesize", _fake_synth)

    lines: queue.Queue = queue.Queue()
    out: queue.Queue = queue.Queue()

    def _stdin_iter():
        while True:
            item = lines.get()
            if item is None:
                return
            yield item
            if '"r3"' in item:
                # Signal ONLY after reader returns to fetch the next line (so latest_stt == 'r3' is deterministic!)
                r3_read.set()

    class _Out:
        write = staticmethod(lambda text: out.put(json.loads(text)))
        flush = staticmethod(lambda: None)

    tts_mode = ["off"]
    th = threading.Thread(
        target=brain.serve,
        args=(lambda k, d=None: {"live_engine": "local", "local_tts": tts_mode[0]}.get(k, d),),
        daemon=True,
        kwargs=dict(stdin=_stdin_iter(), stdout=_Out(), complete=lambda *a: NS(content="", tool_calls=[])),
    )
    th.start()

    def _wait(kind: str) -> dict:
        while True:
            m = out.get(timeout=5)
            if m["type"] == kind:
                return m

    try:
        ready = _wait("ready")
        assert ready["engine"] == "local"
        # Speak when local_tts=='off' spawns zero synthesis work
        lines.put(json.dumps({"type": "speak", "ref": "s0", "text": "Silent"}))
        lines.put(json.dumps({"type": "transcribe", "ref": "r1", "audio": "AA==", "lang": "fr"}))
        assert started_r1.wait(timeout=5)
        lines.put(json.dumps({"type": "transcribe", "ref": "r2", "audio": "AA==", "lang": "es"}))
        lines.put(json.dumps({"type": "transcribe", "ref": "r3", "audio": "AA==", "lang": "de"}))
        assert r3_read.wait(timeout=5)
        gate.set()

        tr1 = _wait("transcribed")
        tr3 = _wait("transcribed")
        assert tr1["ref"] == "r1" and tr3["ref"] == "r3"
        assert "es" not in transcribed_langs and synth_calls == []

        # Enable local_tts -> speak runs and returns WAV
        tts_mode[0] = "piper"
        lines.put(json.dumps({"type": "speak", "ref": "s1", "text": "Fait."}))
        sp = _wait("spoken")
        assert sp["ref"] == "s1" and sp["ok"] is True and synth_calls == ["Fait."]
    finally:
        gate.set()
        lines.put(None)
        th.join(5)
        assert not th.is_alive()
