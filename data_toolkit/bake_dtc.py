"""
Download random objects of the DTC dataset (Digital Twin Catalog) to <root>/<name>/pbr.glb until N of them
pass the same checks as the Objaverse assets (select_assets.check_object), then run the same diffuse bake on
them (bake_diffuse.py). Objects are downloaded to <root>/.pending and only moved into <root> once accepted, so a
bake running at the same time never sees unchecked objects; rejected ones are deleted. Every checked object is
recorded in <root>/checked.json (name -> check record, reason null if accepted), so later runs skip it, and the
accepted ones with their statistics in data_toolkit/selected_assets_dtc.json.

Run from the repo root (DTC is CC BY-SA throughout, so no license filter is needed):
    python data_toolkit/bake_dtc.py baked_env/dtc env_maps --n 30
"""
import os
import json
import random
import shutil
import hashlib
import argparse
import subprocess
import urllib.request
from select_assets import check_object, save, CHECKS

HERE = os.path.dirname(os.path.abspath(__file__))


def sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(name, obj, root):
    """Download to <root>/<name>/pbr.glb; returns whether it is there."""
    target = os.path.join(root, name, 'pbr.glb')
    if os.path.isfile(target):
        return True
    info = obj['3d-asset_glb']
    os.makedirs(os.path.dirname(target), exist_ok=True)
    print(f'Downloading {name} ({info["file_size_bytes"] / 1e6:.0f} MB)', flush=True)
    for attempt in range(3):   # the CDN sometimes cuts transfers short
        try:
            urllib.request.urlretrieve(info['download_url'], target + '.tmp')
            if sha1(target + '.tmp') != info['sha1sum']:
                raise ValueError('sha1 mismatch')
            os.replace(target + '.tmp', target)   # pbr.glb only appears once complete and verified
            return True
        except Exception as e:   # one bad download must not stop the run
            print(f'  attempt {attempt + 1} failed: {name}: {e!r}', flush=True)
    shutil.rmtree(os.path.dirname(target))
    return False


def select(objects, root, n, list_path):
    checked_path = os.path.join(root, 'checked.json')
    checked = json.load(open(checked_path)) if os.path.exists(checked_path) else {}
    accepted = [k for k, r in checked.items() if r['reason'] is None]
    pending = os.path.join(root, '.pending')
    for name, obj in objects:
        if len(accepted) >= n:
            break
        if name in checked or not download(name, obj, pending):
            continue   # failed downloads are not recorded: retried in a later run
        try:
            passed, record = check_object(os.path.join(pending, name, 'pbr.glb'), CHECKS)
        except Exception as e:
            passed, record = False, {'reason': f'check failed: {e}'}
        checked[name] = record
        save(checked, checked_path)
        print(f'  {"accepted" if passed else "rejected: " + record["reason"]} ({len(accepted) + passed}/{n})',
              flush=True)
        if passed:
            os.replace(os.path.join(pending, name), os.path.join(root, name))
            accepted.append(name)
            save([{'name': k, 'license': 'CC BY-SA', **{f: v for f, v in checked[k].items() if f != 'reason'}}
                  for k in accepted], list_path)
        else:
            shutil.rmtree(os.path.join(pending, name))
    print(f'{len(accepted)} accepted objects in {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', nargs='?', default='baked_env/dtc', help='output dataset folder')
    parser.add_argument('env_dir', nargs='?', default='env_maps')
    parser.add_argument('--n', type=int, default=30, help='number of objects that pass the checks')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--urls', default=os.path.join(HERE, 'DTC_objects_all_download_urls.json'))
    parser.add_argument('--blender', default='/Applications/Blender.app/Contents/MacOS/Blender')
    parser.add_argument('--list', default=os.path.join(HERE, 'selected_assets_dtc.json'),
                        help='JSON list of accepted objects')
    parser.add_argument('--no-bake', action='store_true', help='only download and check')
    opt = parser.parse_args()

    objects = sorted(json.load(open(opt.urls))['releases']['DTC']['objects'].items())
    random.Random(opt.seed).shuffle(objects)
    os.makedirs(opt.root, exist_ok=True)
    select(objects, opt.root, opt.n, opt.list)
    if not opt.no_bake:
        subprocess.run([opt.blender, '-b', '-P', os.path.join(HERE, 'bake_diffuse.py'), '--', opt.root,
                        opt.env_dir], check=True)
