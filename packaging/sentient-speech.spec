# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the speech program (see speech_entry.py). ``packaging/build_speech.py`` runs it and makes the
speech pack from ``packaging/dist/sentient-speech``.

It holds faster-whisper, CTranslate2, onnxruntime and Kokoro, and none of Sentient but ``sentient.speech``.
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs, copy_metadata

REPO = Path(SPECPATH).resolve().parent  # noqa: F821 - SPECPATH is injected by PyInstaller

datas: list[tuple[str, str]] = []
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = ["faster_whisper", "kokoro_onnx"]  # imported inside functions of the worker

for name in ("espeakng_loader", "phonemizer"):  # espeak-ng's library and data, found by path
    d, b, h = collect_all(name)
    datas += d
    binaries += b
    hiddenimports += h
for name in ("ctranslate2", "onnxruntime"):
    binaries += collect_dynamic_libs(name)
for name in ("faster_whisper", "kokoro_onnx", "language_tags", "segments", "csvw"):
    try:
        datas += collect_data_files(name)  # the voice detector's model, Kokoro's alphabet
    except Exception as exc:
        print(f"[spec] no data files for {name}: {exc}")
# with their licences
for name in ("faster-whisper", "ctranslate2", "onnxruntime", "kokoro-onnx", "av", "tokenizers", "numpy",
             "huggingface-hub", "espeakng-loader", "phonemizer-fork", "phonemizer"):
    try:
        datas += copy_metadata(name)
    except Exception as exc:
        print(f"[spec] no metadata for {name}: {exc}")

a = Analysis(  # noqa: F821
    [str(REPO / "packaging" / "speech_entry.py")],
    pathex=[str(REPO)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "sentient.voice", "sentient.app", "sentient.paths", "sentient.secrets", "keyring",
        "torch", "torchaudio", "transformers", "tensorflow", "hf_xet", "onnxruntime.quantization",
        "onnxruntime.transformers", "onnxruntime.tools", "onnx", "scipy", "pandas", "matplotlib", "sympy", "PIL",
        "tkinter", "_tkinter", "IPython", "pytest", "_pytest", "setuptools", "pkg_resources",
        # optional parts of the packages above that only matter online
        "aiohttp", "uvloop", "winloop", "cryptography", "OpenSSL", "pydantic", "pydantic_core", "fastapi", "starlette",
        "uvicorn", "gradio",
    ],
    noarchive=False,
    optimize=0,
)
exe = EXE(  # noqa: F821
    PYZ(a.pure),  # noqa: F821
    a.scripts,
    [("X utf8", None, "OPTION")],
    exclude_binaries=True,
    name="sentient-speech",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(REPO / "desktop" / "resources" / "icon.ico"),
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="sentient-speech")  # noqa: F821
