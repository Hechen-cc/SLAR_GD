"""Restore the frozen reproducibility assets from locally downloaded release ZIPs."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import shutil
import stat
import urllib.request

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def restore(root, directory, manifest, verify_only=False):
    import zipfile
    root=root.resolve()
    for archive in manifest['archives']:
        path=directory/archive['name']
        if not path.is_file() or sha(path)!=archive['sha256']:
            raise ValueError('Missing or corrupt archive: '+str(path))
        expected={row['path']:row for row in archive['files']}
        with zipfile.ZipFile(path) as z:
            names=[i.filename for i in z.infolist()]
            if len(names)!=len(set(names)) or set(names)!=set(expected):
                raise ValueError('Archive member list differs from manifest: '+path.name)
            for info in z.infolist():
                member=PurePosixPath(info.filename)
                if member.is_absolute() or '..' in member.parts or '\\' in info.filename or ':' in info.filename or stat.S_ISLNK(info.external_attr>>16):
                    raise ValueError('Unsupported archive member: '+info.filename)
                dest=(root/Path(member.as_posix())).resolve()
                if root not in dest.parents:raise ValueError('Member is outside the project')
                row=expected[info.filename]
                if info.file_size!=row['bytes']:raise ValueError('Incorrect member size')
                if verify_only:continue
                if dest.exists():
                    if sha(dest)==row['sha256']:continue
                    raise ValueError('Existing file differs; preserve it before restoring: '+str(dest))
                dest.parent.mkdir(parents=True,exist_ok=True)
                partial=dest.with_name(dest.name+'.restoring')
                with z.open(info) as src,partial.open('wb') as out:shutil.copyfileobj(src,out,4*1024*1024)
                if sha(partial)!=row['sha256']:raise ValueError('Restored checksum mismatch: '+str(dest))
                partial.replace(dest)
        print(('VERIFIED ' if verify_only else 'RESTORED ')+path.name,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive-dir',type=Path,required=True)
    p.add_argument('--release-base-url',help='Optional HTTPS release download URL ending in the release tag')
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    manifest=json.loads((ROOT/'release/assets_manifest.json').read_text('utf-8'))
    if args.release_base_url:
        if not args.release_base_url.startswith('https://'):p.error('Use an HTTPS release URL')
        args.archive_dir.mkdir(parents=True,exist_ok=True)
        for archive in manifest['archives']:
            target=args.archive_dir/archive['name']
            if target.is_file() and sha(target)==archive['sha256']:continue
            temporary=target.with_suffix('.download')
            print('DOWNLOADING '+archive['name'],flush=True)
            urllib.request.urlretrieve(args.release_base_url.rstrip('/')+'/'+archive['name'],temporary)
            if sha(temporary)!=archive['sha256']:raise ValueError('Downloaded checksum mismatch')
            temporary.replace(target)
    restore(ROOT,args.archive_dir,manifest,args.verify_only)

if __name__=='__main__':main()
