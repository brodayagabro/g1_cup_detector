#!/usr/bin/env python3
"""Download official YOLO11 segmentation weights into this project, then hash them."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

URL = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt'
EXPECTED_SHA256 = '55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152'
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'models/yolo11n-seg.pt'


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if not OUTPUT.exists():
        partial = OUTPUT.with_suffix('.pt.partial')
        request = urllib.request.Request(URL, headers={'User-Agent': 'g1-cup-detection'})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open('wb') as out:
            while True:
                block = response.read(1024*1024)
                if not block:
                    break
                out.write(block)
        if not zipfile.is_zipfile(partial):
            raise ValueError(f'Download is not a PyTorch ZIP archive: {partial}')
        if hashlib.sha256(partial.read_bytes()).hexdigest() != EXPECTED_SHA256:
            raise ValueError('Downloaded weights disagree with the recorded SHA-256')
        partial.replace(OUTPUT)
    if not zipfile.is_zipfile(OUTPUT):
        raise ValueError(f'Existing weights are not a PyTorch ZIP archive: {OUTPUT}')
    metadata = dict(filename=OUTPUT.name, url=URL,
                    sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
                    bytes=OUTPUT.stat().st_size, classes=['cup', 'wine glass'])
    if metadata['sha256'] != EXPECTED_SHA256:
        raise ValueError('Existing weights disagree with the recorded SHA-256')
    OUTPUT.with_suffix('.metadata.json').write_text(
        json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
