"""Download the pinned official POP909 archive; no extra Python dependencies."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import urllib.request
import zipfile

COMMIT = 'd83e6edba6872a704f5d3b8b32f5cb540088dae6'
URL = f'https://raw.githubusercontent.com/music-x-lab/POP909-Dataset/{COMMIT}/POP909.zip'
SHA256 = '32cedcc22585eff9c090791941a0c4e5e6372daa2a11f7b04bd038f941ac32c6'


def download(destination: Path):
    destination = destination.resolve()
    if destination.exists():
        receipt = destination / 'download.json'
        if receipt.is_file() and json.loads(receipt.read_text()).get('archive_sha256') == SHA256:
            print(f'Already downloaded: {destination} (prepare validates current contents)')
            return
        raise ValueError(f'Refusing to overwrite existing dataset: {destination}')
    cache = destination.parent / 'downloads'
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / 'POP909.zip'
    partial = archive.with_suffix('.zip.part')
    if not archive.exists():
        if not partial.exists() or sha256(partial.read_bytes()).hexdigest() != SHA256:
            print(f'Downloading {URL}', flush=True)
            with urllib.request.urlopen(URL, timeout=120) as src, partial.open('wb') as dst:
                shutil.copyfileobj(src, dst)
        if sha256(partial.read_bytes()).hexdigest() != SHA256:
            raise ValueError('Archive SHA-256 mismatch; extraction aborted')
        partial.replace(archive)
    if sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Cached archive SHA-256 mismatch')
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        for entry in z.infolist():
            parts = PurePosixPath(entry.filename).parts
            if not parts or parts[0] != 'POP909' or '..' in parts or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f'Unexpected archive member: {entry.filename}')
        if z.testzip() is not None:
            raise ValueError('Archive CRC validation failed')
        z.extractall(tmp)
        root = Path(tmp)/'POP909'
        songs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit())
        if len(songs) != 909 or any(not (p/f'{p.name}.mid').is_file() for p in songs):
            raise ValueError('Expected 909 canonical song MIDI files')
        for name in ('LICENSE', 'README.md'):
            with urllib.request.urlopen(f'https://raw.githubusercontent.com/music-x-lab/POP909-Dataset/{COMMIT}/{name}',timeout=60) as src:
                (root/name).write_bytes(src.read())
        (root/'download.json').write_text(json.dumps(dict(repository='https://github.com/music-x-lab/POP909-Dataset',
            commit=COMMIT,url=URL,archive_sha256=SHA256,canonical_songs=len(songs),
            downloaded_at=datetime.now(timezone.utc).isoformat()),indent=2)+'\n')
        root.replace(destination)
    print(f'Validated 909 songs: {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]/'data/POP909')
    download(parser.parse_args().root)
