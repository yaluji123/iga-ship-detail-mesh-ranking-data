from hashlib import file_digest
from pathlib import Path, PurePosixPath

root = Path(__file__).resolve().parent.parent
manifest = root / 'SHA256SUMS'
expected = {}
for row in manifest.read_text(encoding='utf-8').splitlines():
    sha, name = row.split('  ', 1)
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or name in expected:
        raise ValueError(name)
    expected[name] = sha
for name, sha in expected.items():
    path = root.joinpath(*PurePosixPath(name).parts)
    with path.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != sha:
            raise ValueError(f'Checksum mismatch: {name}')
actual = {
    p.relative_to(root).as_posix() for p in root.rglob('*')
    if p.is_file() and p != manifest
    and not ({'.git', '__pycache__'} & set(p.relative_to(root).parts))
}
if actual != expected.keys():
    raise ValueError(f'Inventory mismatch: {sorted(actual ^ expected.keys())}')
print(f'Verified {len(expected)} files.')
