"""The model files the speech pack can use: a pinned address, the size and the SHA-256 of each.

Whisper models come from Hugging Face at a fixed revision, the Kokoro voice from its GitHub release. The ``base``
Whisper model is inside the speech pack (packaging/build_speech.py puts it there from this list); the others are
downloaded when the user asks for them. Anything that isn't exactly the file listed here is thrown away.
"""

from __future__ import annotations

from dataclasses import dataclass

BUNDLED_WHISPER = "base"
_HF = "https://huggingface.co/Systran/faster-whisper-{name}/resolve/{revision}/{file}"
_KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/{file}"


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    size: int
    sha256: str


_MULTI = {  # the files the models for every language share
    "tokenizer.json": (2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
    "vocabulary.txt": (459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
}
_ENGLISH = {
    "tokenizer.json": (2128466, "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
    "vocabulary.txt": (422309, "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
}
# name -> (revision, {file: (size, sha256)})
_WHISPER: dict[str, tuple[str, dict[str, tuple[int, str]]]] = {
    "tiny": ("d90ca5fe260221311c53c58e660288d3deb8d356", {
        "model.bin": (75538270, "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
        "config.json": (2249, "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8"), **_MULTI}),
    "tiny.en": ("0d3d19a32d3338f10357c0889762bd8d64bbdeba", {
        "model.bin": (75537502, "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a"),
        "config.json": (2317, "14b1b421a90349bc551b881461426b561a874049cb9e4c4864f2ca384f6a7cc5"), **_ENGLISH}),
    "base": ("ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66", {
        "model.bin": (145217532, "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"),
        "config.json": (2309, "56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a"), **_MULTI}),
    "base.en": ("3d3d5dee26484f91867d81cb899cfcf72b96be6c", {
        "model.bin": (145216508, "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef"),
        "config.json": (2227, "f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb"), **_ENGLISH}),
    "small": ("536b0662742c02347bc0e980a01041f333bce120", {
        "model.bin": (483546902, "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
        "config.json": (2370, "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828"), **_MULTI}),
    "small.en": ("d1d751a5f8271d482d14ca55d9e2deeebbae577f", {
        "model.bin": (483545366, "62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a"),
        "config.json": (2657, "666a9605530ac1f61fa8177f3702b4dacec9966749e42610839fcc32661d5fae"), **_ENGLISH}),
    "medium": ("08e178d48790749d25932bbc082711ddcfdfbc4f", {
        "model.bin": (1527906378, "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae"),
        "config.json": (2257, "3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807"), **_MULTI}),
    "medium.en": ("a29b04bd15381511a9af671baec01072039215e3", {
        "model.bin": (1527904330, "11b220779aea4c6f3ce9d2549c8a95ea869ed84066864b999531ef53e594fe5b"),
        "config.json": (2643, "4a1848ebabe7938d9797c15a2e8e4ce1d36e6fd4a43d096ae5955257c67c7962"), **_ENGLISH}),
    "large-v3": ("edaa852ec7e145841d8ffdb056a99866b5f0a478", {
        "model.bin": (3087284237, "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"),
        "config.json": (2394, "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9"),
        "preprocessor_config.json": (340, "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
        "tokenizer.json": (2480617, "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca"),
        "vocabulary.json": (1068114, "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1")}),
}  # fmt: skip
_WHISPER_ALIASES = {"large": "large-v3"}

_KOKORO_VOICES = ("voices-v1.0.bin", 28214398, "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d")
_KOKORO_MODELS = {
    "int8": ("kokoro-v1.0.int8.onnx", 92361271, "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb"),
    "fp16": ("kokoro-v1.0.fp16.onnx", 177464787, "c1610a859f3bdea01107e73e50100685af38fff88f5cd8e5c56df109ec880204"),
    "fp32": ("kokoro-v1.0.onnx", 325532387, "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5"),
}


def whisper_name(model: str) -> str | None:
    """The name of a Whisper model this list has, or None."""
    name = _WHISPER_ALIASES.get(model, model)
    return name if name in _WHISPER else None


def whisper_names() -> list[str]:
    return list(_WHISPER)


def whisper_files(name: str) -> list[ModelFile]:
    revision, files = _WHISPER[name]
    return [ModelFile(file, _HF.format(name=name, revision=revision, file=file), size, sha)
            for file, (size, sha) in files.items()]


def kokoro_files(variant: str) -> tuple[ModelFile, ModelFile]:
    """(the voice model, the file with the voices)"""
    model, voices = _KOKORO_MODELS[variant if variant in _KOKORO_MODELS else "fp32"], _KOKORO_VOICES
    return tuple(ModelFile(n, _KOKORO.format(file=n), size, sha) for n, size, sha in (model, voices))  # type: ignore[return-value]
