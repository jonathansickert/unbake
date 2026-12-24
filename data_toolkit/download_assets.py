"""
Download every object in data_toolkit/selected_assets.json (written by select_assets.py) to <root>/<sha256>/pbr.glb and
write <root>/metadata.csv. Newly added objects get the split given by --split (default eval); objects already in
metadata.csv keep theirs. Objects already in the dataset are skipped; --n limits the run to the next n missing ones.

Run from the repo root (pip install objaverse pandas trimesh tqdm):
    python data_toolkit/download_assets.py baked_env/objaverse
"""
import os
import json
import shutil
import argparse
import tempfile
import pandas as pd
from select_assets import download


def download_objects(opt):
    records = json.load(open(opt.list))
    os.makedirs(opt.root, exist_ok=True)
    todo = [r for r in records if not os.path.isfile(os.path.join(opt.root, r['sha256'], 'pbr.glb'))][:opt.n]
    print(f'Downloading {len(todo)} of {len(records)} objects to {opt.root}')
    if todo:
        objects = pd.DataFrame([{'fileIdentifier': r['file_identifier'], 'source': r['source'],
                                 'sha256': r['sha256']} for r in todo])
        with tempfile.TemporaryDirectory() as tmp:
            downloaded = download(objects, tmp)   # skips objects that fail instead of aborting
            for r in todo:
                path = downloaded.get(r['file_identifier'])
                if path is None or not os.path.exists(path):
                    print(f'  failed: {r["sha256"]}')
                    continue
                target = os.path.join(opt.root, r['sha256'], 'pbr.glb')
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.move(path, target + '.tmp')   # may be a slow copy across disks...
                os.replace(target + '.tmp', target)  # ...so pbr.glb only appears once complete
    present = pd.DataFrame([r for r in records if os.path.isfile(os.path.join(opt.root, r['sha256'], 'pbr.glb'))])
    meta_path = os.path.join(opt.root, 'metadata.csv')
    old = pd.read_csv(meta_path, dtype=str) if os.path.exists(meta_path) else pd.DataFrame()
    split = dict(old.dropna(subset=['split'])[['sha256', 'split']].values) if 'split' in old else {}
    if len(present):   # objects already listed keep their split, new ones get --split
        present['split'] = [split.get(s, opt.split) for s in present['sha256']]
    present.to_csv(meta_path, index=False)
    print(f'{len(present)} objects in {opt.root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', nargs='?', default='baked_env/objaverse', help='dataset folder')
    parser.add_argument('--list', default='data_toolkit/selected_assets.json', help='JSON list of objects to download')
    parser.add_argument('--n', type=int, default=None, help='download only the next n missing objects of the list')
    parser.add_argument('--split', default='eval', choices=['eval', 'dev'], help='split of newly added objects')
    download_objects(parser.parse_args())
