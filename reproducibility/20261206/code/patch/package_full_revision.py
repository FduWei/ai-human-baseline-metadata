from pathlib import Path
import hashlib
import json
import shutil
import zipfile

root = Path('/data/claim_matching_ai_vs_human_full_20261202_patch1')
base = Path('/data/claim_matching_ai_vs_human_full_20261124')
shutil.copy2(base / 'code/summarize_full.py', root / 'code/summarize_full.py')
shutil.copy2(base / 'work/comparison_summary.json', root / 'work/comparison_summary_before_supplement.json')
old_report = root / 'work/AI_vs_HUMAN_FULL_REPORT_20261124.md'
report = old_report.read_text(encoding='utf-8').replace('日期：2026-11-24', '日期：2026-12-02（补测修订版）')
(root / 'work/AI_vs_HUMAN_FULL_REPORT_20261202.md').write_text(report, encoding='utf-8')
files = sorted(p for directory in ('work', 'supplement', 'input', 'code') for p in (root / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
files += sorted(root.glob('*.log'))
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
checksums = root / 'SHA256SUMS_FULL.txt'
checksums.write_text(''.join(f'{digest(p)}  {p.relative_to(root).as_posix()}\n' for p in files), encoding='utf-8')
files.append(checksums)
archive = root / 'AI_vs_HUMAN_FULL_RESULTS_20261202.zip'
if archive.exists():
    raise FileExistsError(archive)
partial = archive.with_suffix('.zip.partial')
with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for path in files:
        z.write(path, 'AI_vs_HUMAN_FULL_RESULTS_20261202/' + path.relative_to(root).as_posix())
with zipfile.ZipFile(partial) as z:
    bad = z.testzip()
    if bad:
        raise ValueError(bad)
partial.rename(archive)
archive.with_suffix('.zip.sha256').write_text(f'{digest(archive)}  {archive.name}\n', encoding='ascii')
print(json.dumps({'archive': str(archive), 'bytes': archive.stat().st_size, 'files': len(files), 'sha256': digest(archive)}), flush=True)
