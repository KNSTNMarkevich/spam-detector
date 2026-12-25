"""Download the pinned multilingual MiniLM encoder and tokenizer."""
from hashlib import file_digest, sha256
from pathlib import Path

import requests

from scripts.audit_sources import ROOT


MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
ENCODER = ROOT / "models" / "minilm"
FILES = {
    "onnx/model_quint8_avx2.onnx": "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
}


def fetch(name: str, expected: str) -> None:
    target = ENCODER / Path(name).name
    if target.exists():
        with target.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected checksum: {target}")
        return
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
    with requests.get(url, timeout=(15, 120), stream=True) as response:
        response.raise_for_status()
        payload = bytearray()
        for chunk in response.iter_content(1024 * 1024):
            payload.extend(chunk)
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum: {name}")
    with target.open("xb") as stream:
        stream.write(payload)


def main() -> None:
    ENCODER.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        fetch(name, digest)
        print(f"Verified: {name}", flush=True)


if __name__ == "__main__":
    main()
