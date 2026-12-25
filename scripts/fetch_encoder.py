"""Download the pinned multilingual MiniLM encoder and tokenizer."""
import argparse
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from scripts.audit_sources import ROOT


MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
ENCODER = ROOT / "models" / "minilm"
FILES = {
    "onnx/model_quint8_avx2.onnx": "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
}
TRAINING_FILES = {
    "config.json": "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
    "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
    "tokenizer.json": FILES["tokenizer.json"],
}


def fetch(name: str, expected: str) -> None:
    target = ENCODER / Path(name).name
    if target.exists():
        with target.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected checksum: {target}")
        return
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
    digest = sha256()
    with NamedTemporaryFile(dir=ENCODER, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with requests.get(url, timeout=(15, 120), stream=True) as response:
                response.raise_for_status()
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Unexpected checksum: {name}")
            stream.close()
            temporary.rename(target)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", action="store_true", help="Download original weights")
    args = parser.parse_args()
    ENCODER.mkdir(parents=True, exist_ok=True)
    for name, digest in (TRAINING_FILES if args.training else FILES).items():
        fetch(name, digest)
        print(f"Verified: {name}", flush=True)


if __name__ == "__main__":
    main()
