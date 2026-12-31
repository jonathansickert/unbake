"""
Bookkeeping of the final UnBake run: balanced lights, batches, verified upload, wiping, statistics
(python scripts/final_run.py <command> --help). No model runs here; the steps of a batch are in the run primer.

    plan       pick 4 of 8 lights per object, split into batches (--hub: data fetched batch by batch)
    fetch      download and verify the files of one batch; --drop deletes them again after archiving
    preflight  check the Hugging Face repo and test one upload
    archive    check the metrics, upload a batch, verify every file, then (--wipe) delete it locally
    stats      merge the metrics of all batches: table, paired tests, Holm correction

Folders, below --out:
    <set>/plan.json                     fixed selection
    <set>/batches/bNN/data/             dataset root of one batch (symlinks)
    <set>/batches/bNN/pred/<variant>/   predictions (wiped after the verified upload)
    <set>/batches/bNN/eval/             metrics of the batch (copied to <set>/metrics/bNN before wiping)
    <set>/receipts/bNN.json             what was uploaded, with hashes
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

from unbake import INPUT_AS_ALBEDO, METHOD_NAMES

MARKER = ".unbake_final_batch"
METRICS = ("metrics_uv.json", "metrics_relit.json", "diagnostics.json")
BASELINE = INPUT_AS_ALBEDO
# folder under pred/ -> name in the metric files (predictions.METHOD_NAMES, else the folder name); these are scored
SCORED = {f: METHOD_NAMES.get(f, f) for f in (
    "trellis_unguided_1024", "supermat", "material_anything", "unbake", "unbake_no_blend", "supermat_fused_rm",
    "unbake_unguided", "unbake_unguided_no_blend", "abl_unguided_fused_rm", "abl_guided_fused_rm",
    "abl_ensemble_fused_rm", "abl_one_seed", "abl_constant_rm")}
# uploaded but not scored
RAW = ["guided_s42", "guided_s1", "guided_s2", "unguided_s1", "unguided_s2", "supermat_views"]
# steps that can be rebuilt from the uploaded folders: deleted without upload
INTERMEDIATE = ["guided_ensemble", "unguided_ensemble", "unguided_ensemble_delit", "guided_s42_delit"]
# method, reference
REFERENCE = "unbake"  # the method
PRIMARY = [("supermat_fused_rm", REFERENCE), ("unbake_unguided", REFERENCE)]


# evaluation objects that earlier experiments already used (30-object set without its 4 tuning objects)
OLD = """d928b3bfedbb d6aafd92c60a 58a654473132 9262dae6365a 36c371f974e7 8f924396acf4 fce7e0cc1637 f031ba1896e3
97dd0d215fd4 687b0d72415c 3d95d9cfe60a d7ef44f7352d 93bf472ffcbe 935ab7e542cb 2691259385c3 8e4a64d3d0a5 eb1cdd64db00
5554c97f7ed6 7fc1eee0889b 19abae83e251 bfddc9e0f161 33aaff3896c5 0858f81fb807 b11072d156ea 73168365be5f 93dc48548262""".split()
# DTC objects the earlier experiments used (the 30 of dataset commit 3ef044ef)
OLD += """Airplane_B09Y84Z1NB_OrangeWhiteBlue Airplane_B0B2CNHW9M_Blue Can_Toy_B01I0E4PXA_Carrots
Can_Toy_B01I0E4PXA_Cherries_1 Can_Toy_B0B4JQS364_Beefaroni Candle_B07HHXZ2G3_GreenCabbage2
Dino_B07SHQ9Y7B_YellowWithGreenBack_1 Hammer_1954889_Blue Hammer_B00018ADXA_Wood Hammer_B000FK3VZ6_Wood
Hammer_B07QXMMJY1_BlackBlue Hammer_B0CMGH37WM_GreenBlack Key_B0C58S63T6_BlackRemote
Kitchen_I1_20373206_SmallBlackCanister_1 Knife_B0CHSG2M7H_Blue Knife_B0CHSG2M7H_Yellow Marker_B000J09C06_Black_1_TU
Shaver_B004Q3PUJI_PinkWhite Shaver_B0B6B9BW1Q_White Shaver_B0CRDZ7HD3_OceanBlue Speaker_B00KSLX5QM_Black
Speaker_B07X3KFV3F_RedBlack Speaker_B07X3KFV3F_RedBlackControl Speaker_B0CXT42993_BlackPower Spoon_B0013NB70A_Blue
Spoon_B09JLHYBD8_Blue Spoon_B09JLHYBD8_BluePurple TeaPot_B08HSDV7SC_GreenGoldLeaves TeaPot_B0BTH8SWHB_BlueWaves_TU
TeaPot_B0BZ3CYTK6_PinkLines_TU""".split()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def read_ids(path):
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


# ------------------------------------------------------------------ plan
def assign_lights(ids, lights, seed):
    """4 of 8 lights per object; objects are paired and get complementary halves, so every light is used equally."""
    rng = random.Random(seed)
    ids, out = sorted(ids), {}
    rng.shuffle(ids)
    for i in range(0, len(ids), 2):
        order = sorted(lights)
        rng.shuffle(order)
        for obj, chosen in zip(ids[i:i + 2], (order[:4], order[4:])):
            out[obj] = sorted(chosen)
    return out  # in shuffled order


def select(root, args):
    """Object ids: --ids (names or prefixes), or --split of metadata.csv, or every object folder."""
    present = sorted(d.name for d in root.iterdir() if (d / "meta.json").is_file())
    if args.ids:
        found = [[p for p in present if p.startswith(i)] for i in args.ids]
        assert all(len(f) == 1 for f in found), f"not exactly one object per id: {[len(f) for f in found]}"
        return [f[0] for f in found]
    if args.split:
        rows = list(csv.DictReader(open(root / "metadata.csv")))
        ids = [r["sha256"] for r in rows if r["split"] == args.split]
        assert set(ids) <= set(present), f"without bakes: {sorted(set(ids) - set(present))[:3]}"
        return ids
    assert not (root / "metadata.csv").exists(), "this dataset has a split: pass --split eval"
    return present


def plan(args):
    root, out = Path(args.data).resolve(), Path(args.out).resolve() / args.set
    assert not (out / "plan.json").exists(), f"{out}/plan.json exists: the selection is made only once"
    ids = select(root, args)
    assert len(ids) == len(set(ids)) == args.count, f"{len(set(ids))} different ids, expected {args.count}"
    assert args.count % 2 == 0, "an even number of objects is needed to balance the lights"
    metas = {i: json.load(open(root / i / "meta.json")) for i in ids}
    lights = sorted({m["env_map"] for m in metas[ids[0]]})
    assert len(lights) == 8, lights
    hub = None
    if args.hub:  # only meta.json is local: the files are checked on the Hub and fetched batch by batch (fetch)
        repo, rev = args.hub.split("@")
        assert len(rev) == 40, "pin the dataset: --hub <repo>@<full commit hash>"
        hub = api()
    for i, meta in metas.items():
        assert sorted(m["env_map"] for m in meta) == lights, f"{i}: not baked under the same 8 lights"
        need = ["pbr.glb"] + [m["name"] + ".glb" for m in meta]
        if hub:
            have = {f.path.split("/")[-1] for f in hub.list_repo_tree(repo, path_in_repo=f"{root.name}/{i}",
                                                                     repo_type="dataset", revision=rev)}
            assert set(need) <= have, f"{i}: not on the Hub at {rev[:8]}: {sorted(set(need) - have)}"
        else:
            for f in need:
                assert (root / i / f).is_file(), f"missing {root / i / f}"
    chosen = assign_lights(ids, lights, args.seed)
    order, batches = list(chosen), {}
    for n in range(0, len(order), args.per_batch):
        name = f"b{n // args.per_batch:02d}"
        batches[name] = order[n:n + args.per_batch]
        batch = out / "batches" / name
        batch.mkdir(parents=True)
        (batch / MARKER).write_text(f"{args.set}/{name}\n")
        for i in batches[name]:
            d = batch / "data" / i
            d.mkdir(parents=True)
            meta = [m for m in metas[i] if m["env_map"] in chosen[i]]
            for f in ["pbr.glb"] + [m["name"] + ".glb" for m in meta]:
                (d / f).symlink_to(root / i / f)
            write_json(d / "meta.json", meta)
    counts = {l: sum(l in c for c in chosen.values()) for l in lights}
    assert len(set(counts.values())) == 1, counts
    write_json(out / "plan.json", {"set": args.set, "seed": args.seed, "data": str(root), "lights": chosen,
                                   "batches": batches, "uses_per_light": counts,
                                   **({"hub": {"repo": repo, "revision": rev, "path": root.name}} if hub else {})})
    print(f"{len(ids)} objects, {4 * len(ids)} inputs, {len(batches)} batches, every light used {counts[lights[0]]} times")


# ------------------------------------------------------------------ Hugging Face
def api():
    from huggingface_hub import HfApi
    return HfApi()


def check_repo(hub, repo, allow_public):
    info = hub.repo_info(repo, repo_type="dataset")
    assert info.private or allow_public, f"{repo} is public. Ask the owner, then pass --allow-public if that is intended."


def file_hashes(path):
    """(size, sha256, git blob sha1): the Hub lists sha256 for large files and the git hash for small ones."""
    size = path.stat().st_size
    sha, git = hashlib.sha256(), hashlib.sha1(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            sha.update(chunk)
            git.update(chunk)
    return size, sha.hexdigest(), git.hexdigest()


def verify(hub, repo, local, folders):
    """Compare local files {path in repo: Path} with the Hub by size and hash. Returns the problems."""
    remote = {}
    for folder in folders:
        for f in hub.list_repo_tree(repo, path_in_repo=folder, recursive=True, repo_type="dataset"):
            if hasattr(f, "blob_id"):  # files only
                remote[f.path] = f
    problems, manifest = [], {}
    for name, path in local.items():
        size, sha, git = file_hashes(path)
        manifest[name] = {"size": size, "sha256": sha}
        f = remote.get(name)
        if f is None:
            problems.append(f"missing: {name}")
        elif f.size != size or (f.lfs.sha256 != sha if f.lfs else f.blob_id != git):
            problems.append(f"different: {name}")
    return problems, manifest


def upload(hub, repo, folder, target, message, tries=5):
    for n in range(tries):
        try:
            return hub.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder), path_in_repo=target,
                                     commit_message=message)
        except Exception as e:  # network errors and rate limits: files already sent are skipped on the next try
            print(f"  upload failed ({n + 1}/{tries}): {type(e).__name__}: {str(e)[:300]}", flush=True)
            if n == tries - 1:
                raise
            time.sleep(60 * 2 ** n)


def fetch(args):
    """Download the files one batch reads (pbr.glb and its chosen bakes) from the dataset revision pinned by plan
    --hub into the data root, each verified by size and hash; files already there and identical are kept. With --drop
    (only after the batch is archived and wiped): delete the objects this command downloaded, keeping their meta.json;
    objects that were complete before are kept. Record: fetched/<batch>.json."""
    from huggingface_hub import hf_hub_download
    batch = Path(args.batch).resolve()
    assert (batch / MARKER).is_file(), f"{batch} is not a batch of this run"
    set_name, name = (batch / MARKER).read_text().strip().split("/")
    top = batch.parent.parent
    p = json.load(open(top / "plan.json"))
    assert "hub" in p, "the plan was not made with --hub"
    h, root = p["hub"], Path(p["data"])
    record = top / "fetched" / f"{name}.json"
    if args.drop:
        receipt = top / "receipts" / f"{name}.json"
        assert receipt.is_file() and json.load(open(receipt))["wiped"], f"{name} is not archived and wiped yet"
        got = json.load(open(record))
        for rel in got["downloaded_objects_files"]:
            (root / rel).unlink(missing_ok=True)
        write_json(record, {**got, "dropped": True})
        print(f"dropped {len(got['downloaded_objects_files'])} files of {len(got['downloaded_objects'])} objects")
        return
    files = sorted(str(Path(os.readlink(f)).relative_to(root)) for i in p["batches"][name]
                   for f in (batch / "data" / i).iterdir() if f.is_symlink())
    hub = api()
    info = {f.path: f for f in hub.get_paths_info(h["repo"], [f"{h['path']}/{x}" for x in files], repo_type="dataset",
                                                   revision=h["revision"])}

    def same(x):  # local file identical to the pinned revision
        if not (root / x).is_file():
            return False
        size, sha, git = file_hashes(root / x)
        f = info[f"{h['path']}/{x}"]
        return f.size == size and (f.lfs.sha256 == sha if f.lfs else f.blob_id == git)

    complete_before = {i for i in p["batches"][name] if (root / i / "pbr.glb").is_file()}
    fetched = []
    for x in files:
        if same(x):
            continue
        hf_hub_download(h["repo"], f"{h['path']}/{x}", repo_type="dataset", revision=h["revision"], local_dir=root.parent)
        assert same(x), f"{x}: downloaded file does not match the Hub"
        fetched.append(x)
    new_objects = set(p["batches"][name]) - complete_before
    if record.is_file():  # fetched before (e.g. a restart): the objects downloaded then still count as downloaded
        new_objects |= set(json.load(open(record))["downloaded_objects"])
    new_objects = sorted(new_objects)
    write_json(record, {"repo": h["repo"], "revision": h["revision"], "files": files, "fetched": fetched,
                        "downloaded_objects": new_objects,
                        "downloaded_objects_files": [x for x in files if x.split("/")[0] in new_objects],
                        "dropped": False})
    print(f"{len(files)} files verified, {len(fetched)} downloaded; {len(new_objects)} objects were not here before")


def preflight(args):
    from huggingface_hub.errors import RepositoryNotFoundError
    hub = api()
    print("logged in as", hub.whoami()["name"])
    try:
        check_repo(hub, args.repo, args.allow_public)
    except RepositoryNotFoundError:
        assert args.create, f"{args.repo} not found or no access. Pass --create to make it as a private dataset."
        hub.create_repo(args.repo, repo_type="dataset", private=True)
        print("created", args.repo, "(private)")
    out = Path(args.out).resolve() / args.set
    existing = [f for f in hub.list_repo_files(args.repo, repo_type="dataset") if f.startswith(args.set + "/")]
    assert not existing or args.resume, f"{args.repo}/{args.set}/ already has {len(existing)} files. Ask before adding to it."
    tmp = out / "preflight"
    tmp.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "plan.json", tmp / "plan.json")
    upload(hub, args.repo, tmp, f"{args.set}/plan", "Final run: selection")
    problems, _ = verify(hub, args.repo, {f"{args.set}/plan/plan.json": tmp / "plan.json"}, [f"{args.set}/plan"])
    assert not problems, problems
    print("upload and verification work")


def skip_variants(args):
    """--skip: scored variants left out of this run (not predicted, not uploaded, not in the statistics)."""
    bad = set(args.skip) - set(SCORED) | set(args.skip) & {REFERENCE, *(a for a, _ in PRIMARY)}
    assert not bad, f"cannot skip {sorted(bad)}: not a scored variant, or needed by the primary tests"
    for v in args.skip:
        SCORED.pop(v)


def archive(args):
    if args.only:
        return archive_rerun(args) if args.rerun_failed else archive_variant(args)
    skip_variants(args)
    batch = Path(args.batch).resolve()
    marker = batch / MARKER
    assert marker.is_file(), f"{batch} is not a batch of this run"
    set_name, name = marker.read_text().strip().split("/")
    top = batch.parent.parent
    assert (top.name, batch.name) == (set_name, name) and (top / "plan.json").is_file(), "unexpected folder layout"
    pred = batch / "pred"
    assert pred.is_dir() and not pred.is_symlink(), f"no {pred} (already wiped?)"

    unknown = {p.name for p in pred.iterdir()} - {*SCORED, *RAW, *INTERMEDIATE}
    assert not unknown & set(args.skip), f"{sorted(unknown & set(args.skip))} exist but are skipped: drop --skip"
    assert not unknown, f"unexpected in {pred}: {sorted(unknown)}. They would be deleted without upload; move them first."

    inputs = [f"{d.name}__{m['name']}" for d in sorted((batch / "data").iterdir()) for m in json.load(open(d / "meta.json"))]
    failed = set(read_ids(args.failed)) if args.failed else set()  # lines "<folder>/<input>", reported by the agent
    absent = [f"{v}/{i}" for v in [*SCORED, *RAW[:-1]] for i in inputs if not (pred / v / i / "textured.glb").is_file()]
    absent += [f"{RAW[-1]}/{i}" for i in inputs
               if len(list((pred / RAW[-1] / i / "supermat_sv_pred").glob("*/roughness.png"))) != 16
               or len(list((pred / RAW[-1] / i / "supermat_sv_pred").glob("*/metallic.png"))) != 16]
    unexplained = sorted(set(absent) - failed)
    assert not unexplained, f"{len(unexplained)} predictions missing, e.g. {unexplained[:3]}"

    # metrics must cover every prediction before anything can be deleted
    want = {(BASELINE, i) for i in inputs} | {(SCORED[v], i) for v in SCORED for i in inputs if f"{v}/{i}" not in absent}
    data = {m: json.load(open(batch / "eval" / m)) for m in METRICS}
    have = {m: {(r["method"], f"{r['item']}__{r['lighting']}") for r in data[m]["records"]} for m in METRICS[:2]}
    have[METRICS[2]] = {(k.split("|")[0], "__".join(k.split("|")[1:])) for k in data[METRICS[2]]["scale_invariant"]}
    for m in METRICS:
        assert want <= have[m], f"{m} lacks {len(want - have[m])} scores, e.g. {sorted(want - have[m])[:2]}"
    keep = top / "metrics" / name
    keep.mkdir(parents=True, exist_ok=True)
    for m in METRICS:
        shutil.copy(batch / "eval" / m, keep / m)

    hub = api()
    check_repo(hub, args.repo, args.allow_public)
    commits, local, folders = [], {}, []
    for v in [*SCORED, *RAW, "eval"]:
        src, dst = (keep, f"{set_name}/metrics/{name}") if v == "eval" else (pred / v, f"{set_name}/predictions/{v}")
        files = [p for p in sorted(src.rglob("*")) if p.is_file()]
        if not files:
            continue
        print(f"  {v}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB", flush=True)
        commits.append(str(getattr(upload(hub, args.repo, src, dst, f"{set_name} {name}: {v}"), "oid", "")))
        local.update({f"{dst}/{p.relative_to(src).as_posix()}": p for p in files})
        folders.append(dst)
    problems, manifest = verify(hub, args.repo, local, folders)
    assert not problems, f"NOT WIPED. {len(problems)} files are not on the Hub as they are here, e.g. {problems[:3]}"
    receipt = {"repo": args.repo, "batch": f"{set_name}/{name}", "commits": commits, "failed": sorted(failed & set(absent)), "skipped": sorted(args.skip),
               "bytes": sum(f["size"] for f in manifest.values()), "files": manifest, "wiped": False}
    write_json(top / "receipts" / f"{name}.json", receipt)
    print(f"verified {len(manifest)} files, {receipt['bytes'] / 1e9:.2f} GB")
    if args.wipe:
        shutil.rmtree(pred)
        for extra in ("cond", "work"):  # caches of this batch
            shutil.rmtree(batch / extra, ignore_errors=True)
        write_json(top / "receipts" / f"{name}.json", {**receipt, "wiped": True})
        print(f"wiped {pred}")


def archive_rerun(args):
    """--only VARIANT --rerun-failed: add predictions of a variant that is already archived for inputs it had failed
    on (e.g. a rerun with a fixed baseline). pred/VARIANT holds only those reruns, eval_VARIANT_rerun/ their scores.
    The scores are added to the batch's kept metrics for exactly these inputs; each rerun folder replaces the
    error-only folder on the Hub. Receipt: receipts/<batch>_<variant>_rerun.json (the earlier receipt is kept)."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete
    v = args.only
    batch = Path(args.batch).resolve()
    assert (batch / MARKER).is_file(), f"{batch} is not a batch of this run"
    set_name, name = (batch / MARKER).read_text().strip().split("/")
    top = batch.parent.parent
    first = json.load(open(top / "receipts" / f"{name}_{v}.json"))
    assert first["wiped"], f"{v} of {name} is not archived yet"
    failed_before = {f.split("/", 1)[1] for f in first["failed"]}
    pred = batch / "pred" / v
    reruns = sorted(p.name for p in pred.iterdir() if p.is_dir())
    assert set(reruns) <= failed_before, f"not failed before: {sorted(set(reruns) - failed_before)}"
    done = [i for i in reruns if (pred / i / "textured.glb").is_file()]
    still = sorted(failed_before - set(done))
    method = SCORED[v]
    key = lambda r: (r["method"], f"{r['item']}__{r['lighting']}")
    new = {m: json.load(open(batch / f"eval_{v}_rerun" / m)) for m in METRICS}
    want = {(method, i) for i in done}
    for m in METRICS[:2]:
        assert want <= {key(r) for r in new[m]["records"]}, f"{m} lacks scores of the reruns"
    keep = top / "metrics" / name
    backup = top / "metrics_before" / f"{name}_{v}_rerun"
    if not backup.exists():
        shutil.copytree(keep, backup)
    for m in METRICS:
        old = json.load(open(backup / m))
        if m == METRICS[2]:
            add = {k: x for k, x in new[m]["scale_invariant"].items()
                   if (k.split("|")[0], "__".join(k.split("|")[1:])) in want}
            assert not set(add) & set(old["scale_invariant"]), "a rerun input already has scores"
            old["scale_invariant"].update(add)
        else:
            add = [r for r in new[m]["records"] if key(r) in want]
            assert not {key(r) for r in add} & {key(r) for r in old["records"]}, "a rerun input already has scores"
            old["records"] += add
        write_json(keep / m, old)

    hub = api()
    check_repo(hub, args.repo, args.allow_public)
    remote = [f for f in hub.list_repo_files(args.repo, repo_type="dataset")]
    commits, local = [], {}
    for i in done:  # replace the error-only folder of each input
        dst = f"{set_name}/predictions/{v}/{i}"
        files = [p for p in sorted((pred / i).rglob("*")) if p.is_file()]
        ops = [CommitOperationDelete(path_in_repo=f) for f in remote if f.startswith(dst + "/")]
        ops += [CommitOperationAdd(path_in_repo=f"{dst}/{p.relative_to(pred / i).as_posix()}", path_or_fileobj=str(p)) for p in files]
        commits.append(hub.create_commit(args.repo, repo_type="dataset", operations=ops,
                                         commit_message=f"{set_name} {name}: {v} rerun of {i}").oid)
        local.update({f"{dst}/{p.relative_to(pred / i).as_posix()}": p for p in files})
    mdst = f"{set_name}/metrics/{name}"
    commits.append(str(getattr(upload(hub, args.repo, keep, mdst, f"{set_name} {name}: {v} reruns scored"), "oid", "")))
    local.update({f"{mdst}/{p.name}": p for p in keep.iterdir() if p.is_file()})
    problems, manifest = verify(hub, args.repo, local, [f"{set_name}/predictions/{v}/{i}" for i in done] + [mdst])
    assert not problems, f"NOT WIPED. {len(problems)} files are not on the Hub as they are here, e.g. {problems[:3]}"
    extra = [f for f in hub.list_repo_files(args.repo, repo_type="dataset")
             if any(f.startswith(f"{set_name}/predictions/{v}/{i}/") for i in done) and f not in local]
    assert not extra, f"stale files left on the Hub: {extra[:3]}"
    out = {"repo": args.repo, "batch": f"{set_name}/{name}", "variant": v, "rerun_of": first["failed"], "note": args.note,
           "done": [f"{v}/{i}" for i in done], "still_failed": [f"{v}/{i}" for i in still], "commits": commits,
           "bytes": sum(f["size"] for f in manifest.values()), "files": manifest, "wiped": False}
    write_json(top / "receipts" / f"{name}_{v}_rerun.json", out)
    print(f"{len(done)} reruns added, {len(still)} still failed; verified {len(manifest)} files")
    if args.wipe:
        shutil.rmtree(batch / "pred")
        shutil.rmtree(batch / "work", ignore_errors=True)
        write_json(top / "receipts" / f"{name}_{v}_rerun.json", {**out, "wiped": True})
        print(f"wiped {batch / 'pred'}")


def archive_variant(args):
    """--only VARIANT: add one scored variant to a batch that is already archived (e.g. a baseline run later).
    Its predictions are in pred/VARIANT, its scores in eval_VARIANT/ (evaluate.py on that variant alone). The scores
    are merged into the batch's kept metrics, then predictions and metrics are uploaded, verified and (--wipe) the
    predictions deleted. Receipt: receipts/<batch>_<variant>.json."""
    v = args.only
    assert v in SCORED, f"{v} is not a scored variant"
    batch = Path(args.batch).resolve()
    assert (batch / MARKER).is_file(), f"{batch} is not a batch of this run"
    set_name, name = (batch / MARKER).read_text().strip().split("/")
    top = batch.parent.parent
    receipt = json.load(open(top / "receipts" / f"{name}.json"))
    assert receipt["wiped"], f"{name} is not archived yet: archive it first"
    pred = batch / "pred"
    assert pred.is_dir() and {p.name for p in pred.iterdir()} == {v}, f"{pred} must hold only {v}"

    inputs = [f"{d.name}__{m['name']}" for d in sorted((batch / "data").iterdir()) for m in json.load(open(d / "meta.json"))]
    failed = set(read_ids(args.failed)) if args.failed else set()
    absent = [f"{v}/{i}" for i in inputs if not (pred / v / i / "textured.glb").is_file()]
    unexplained = sorted(set(absent) - failed)
    assert not unexplained, f"{len(unexplained)} predictions missing, e.g. {unexplained[:3]}"
    method = SCORED[v]
    want = {(method, i) for i in inputs if f"{v}/{i}" not in absent}
    new = {m: json.load(open(batch / f"eval_{v}" / m)) for m in METRICS}
    have = {m: {(r["method"], f"{r['item']}__{r['lighting']}") for r in new[m]["records"]} for m in METRICS[:2]}
    have[METRICS[2]] = {(k.split("|")[0], "__".join(k.split("|")[1:])) for k in new[METRICS[2]]["scale_invariant"]}
    for m in METRICS:
        assert want <= have[m], f"{m} lacks {len(want - have[m])} scores, e.g. {sorted(want - have[m])[:2]}"

    keep = top / "metrics" / name
    backup = top / "metrics_before" / f"{name}_{v}"
    if not backup.exists():  # the batch's metrics as archived, before this variant was merged in
        shutil.copytree(keep, backup)
    for m in METRICS:
        old = json.load(open(backup / m))
        if m == METRICS[2]:
            old["scale_invariant"] = {k: x for k, x in old["scale_invariant"].items() if k.split("|")[0] != method}
            old["scale_invariant"].update({k: x for k, x in new[m]["scale_invariant"].items() if k.split("|")[0] == method})
        else:
            old["records"] = [r for r in old["records"] if r["method"] != method] + \
                             [r for r in new[m]["records"] if r["method"] == method]
            old["methods"] = list(dict.fromkeys([*old.get("methods", []), method]))
        write_json(keep / m, old)

    hub = api()
    check_repo(hub, args.repo, args.allow_public)
    commits, local, folders = [], {}, []
    for src, dst in ((pred / v, f"{set_name}/predictions/{v}"), (keep, f"{set_name}/metrics/{name}")):
        files = [p for p in sorted(src.rglob("*")) if p.is_file()]
        print(f"  {dst}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB", flush=True)
        commits.append(str(getattr(upload(hub, args.repo, src, dst, f"{set_name} {name}: {v}"), "oid", "")))
        local.update({f"{dst}/{p.relative_to(src).as_posix()}": p for p in files})
        folders.append(dst)
    problems, manifest = verify(hub, args.repo, local, folders)
    assert not problems, f"NOT WIPED. {len(problems)} files are not on the Hub as they are here, e.g. {problems[:3]}"
    out = {"repo": args.repo, "batch": f"{set_name}/{name}", "variant": v, "commits": commits,
           "failed": sorted(failed & set(absent)), "bytes": sum(f["size"] for f in manifest.values()), "files": manifest,
           "wiped": False}
    write_json(top / "receipts" / f"{name}_{v}.json", out)
    print(f"verified {len(manifest)} files, {out['bytes'] / 1e9:.2f} GB")
    if args.wipe:
        shutil.rmtree(pred)
        shutil.rmtree(batch / "work", ignore_errors=True)
        write_json(top / "receipts" / f"{name}_{v}.json", {**out, "wiped": True})
        print(f"wiped {pred}")


# ------------------------------------------------------------------ statistics
def holm(ps):
    order, out, worst = sorted(range(len(ps)), key=lambda k: ps[k]), [0.0] * len(ps), 0.0
    for rank, k in enumerate(order):
        worst = max(worst, min(1.0, (len(ps) - rank) * ps[k]))
        out[k] = worst
    return out


def stats(args):
    import numpy as np
    from unbake import paired, per_object
    skip_variants(args)
    top = Path(args.out).resolve() / args.set
    batches = json.load(open(top / "plan.json"))["batches"]
    uv, relit, si = [], [], []
    for name in batches:
        assert (top / "metrics" / name / METRICS[0]).is_file(), f"batch {name} has no metrics yet"
        u, r, d = (json.load(open(top / "metrics" / name / m)) for m in METRICS)
        uv += u["records"]
        relit += r["records"]
        for k, v in d["scale_invariant"].items():
            m, item, light = k.split("|")
            si.append({"method": m, "item": item, "lighting": light, **v})
    bad = set(args.partial) - set(SCORED) | set(args.partial) & {REFERENCE, *(a for a, _ in PRIMARY)}
    assert not bad, f"cannot mark {sorted(bad)} partial: not a scored variant, or needed by the primary tests"
    partial = {SCORED[v] for v in args.partial}  # failed on some inputs: scored on what they have, outside the common set
    names = [BASELINE, *SCORED.values()]
    key = lambda r: (r["item"], r["lighting"])
    common = set.intersection(*[{key(r) for r in uv if r["method"] == n} for n in names if n not in partial])
    everything = {key(r) for r in uv}
    known = {i for i in {k[0] for k in common} if any(i.startswith(o) for o in OLD)} if args.old else set()
    env_mean = lambda r, k: float(np.mean([e[k] for e in r["relit"].values()]))
    metrics = {"BC MAE": (uv, lambda r: r["uv"]["base_color"]["MAE"], True), "BC si3": (si, lambda r: r["si3_MAE"], True),
               "rough MAE": (uv, lambda r: r["uv"]["roughness"]["MAE"], True),
               "metal MAE": (uv, lambda r: r["uv"]["metallic"]["MAE"], True),
               "relit PSNR": (relit, lambda r: env_mean(r, "PSNR"), False), "relit SSIM": (relit, lambda r: env_mean(r, "SSIM"), False),
               "relit LPIPS": (relit, lambda r: env_mean(r, "LPIPS"), True), "relit MAE": (relit, lambda r: env_mean(r, "MAE"), True)}
    lines = [f"# {args.set}: {len({k[0] for k in common})} objects, {len(common)} inputs scored for every method "
             f"({len(everything) - len(common)} dropped)", ""]
    if args.skip:
        lines += [f"Not run: {', '.join(args.skip)}.", ""]
    for title, keep in [("All objects", common)] + ([("New objects only (never used before)", {k for k in common if k[0] not in known})] if known else []):
        sel = {m: per_object([r for r in recs if key(r) in keep], f) for m, (recs, f, _) in metrics.items()}
        n = len({k[0] for k in keep})
        lines += [f"## {title} (n = {n})", "", "| Method | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
        for name in names:
            lines.append(f"| {name}{' †' if name in partial else ''} | " + " | ".join(
                f"{np.mean(list(sel[m][name].values())):.{2 if m == 'relit PSNR' else 4}f}" for m in metrics) + " |")
        for name in sorted(partial):
            have = [r for r in uv if r["method"] == name and key(r) in keep]
            objs = {i for i, _ in keep}
            gone = sorted(objs - {r["item"] for r in have})
            some = sorted({r["item"] for r in have if any(k not in {key(x) for x in have} for k in keep if k[0] == r["item"])})
            lines += ["", f"† {name}: scored on the {n - len(gone)} of {n} objects it has ({len(have)} of {len(keep)} inputs; "
                          f"it failed on all inputs of {len(gone)} object{'' if len(gone) == 1 else 's'}: {', '.join(i[:12] for i in gone) or 'none'}"
                          + (f"; on some inputs of {', '.join(i[:12] for i in some)}" if some else "")
                          + "). The other rows use all objects; its paired differences below use the objects it shares "
                            f"with `{REFERENCE}`."]
        tests = [(a, b, m) for a, b in PRIMARY for m in ("BC MAE", "relit PSNR")]
        res = [paired(sel[m], a, b, metrics[m][2]) for a, b, m in tests]
        lines += ["", f"Primary tests, difference = method minus `{REFERENCE}` (positive MAE / negative PSNR: `{REFERENCE}` is better)", "",
                  "| Method | Metric | Difference [95% CI] | p | Holm p | Method better |", "|---|---|---|---|---|---|"]
        for (a, _, m), r, h in zip(tests, res, holm([r["p"] for r in res])):
            lines.append(f"| {a} | {m} | {r['diff']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {r['p']:.2g} | {h:.2g} | {r['wins']}/{r['n']} |")
        lines += ["", f"Secondary, uncorrected, difference = method minus `{REFERENCE}`", "",
                  "| Method | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
        for name in names:
            if name != REFERENCE:
                rs = [paired(sel[m], name, REFERENCE, metrics[m][2]) for m in metrics]
                lines.append(f"| {name}{' †' if name in partial else ''} | " + " | ".join(f"{r['diff']:+.4f} (p={r['p']:.2g})" for r in rs) + " |")
        lines.append("")
    (top / "STATS.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan"); p.set_defaults(run=plan)
    p.add_argument("--data", required=True); p.add_argument("--split", help="use the objects with this split in metadata.csv")
    p.add_argument("--count", type=int, required=True); p.add_argument("--ids", nargs="+", help="only these objects (id prefixes)")
    p.add_argument("--per-batch", type=int, default=10); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", required=True); p.add_argument("--out", required=True)
    p.add_argument("--hub", help="<repo>@<commit>: only meta.json is local; check the files on the Hub (then use fetch)")
    p = sub.add_parser("fetch"); p.set_defaults(run=fetch)
    p.add_argument("--batch", required=True); p.add_argument("--drop", action="store_true",
                                                             help="after archiving: delete what fetch downloaded")
    p = sub.add_parser("preflight"); p.set_defaults(run=preflight)
    p.add_argument("--set", required=True); p.add_argument("--out", required=True); p.add_argument("--repo", required=True)
    p.add_argument("--create", action="store_true"); p.add_argument("--allow-public", action="store_true")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("archive"); p.set_defaults(run=archive)
    p.add_argument("--batch", required=True); p.add_argument("--repo", required=True)
    p.add_argument("--failed", help="file with lines <variant>/<input>: predictions that could not be made")
    p.add_argument("--wipe", action="store_true"); p.add_argument("--allow-public", action="store_true")
    p.add_argument("--skip", nargs="+", default=[], help="scored variants not run, e.g. material_anything")
    p.add_argument("--only", help="add this one variant to an already archived batch (predictions in pred/<variant>, "
                                  "scores in eval_<variant>/)")
    p.add_argument("--rerun-failed", action="store_true", help="with --only: add reruns of inputs that failed "
                   "(predictions in pred/<variant>, scores in eval_<variant>_rerun/)")
    p.add_argument("--note", default="", help="with --rerun-failed: what changed, kept in the receipt")
    p = sub.add_parser("stats"); p.set_defaults(run=stats)
    p.add_argument("--set", required=True); p.add_argument("--out", required=True)
    p.add_argument("--old", action="store_true", help="also report without the objects that earlier experiments used")
    p.add_argument("--skip", nargs="+", default=[], help="the variants skipped in archive")
    p.add_argument("--partial", nargs="+", default=[], help="variants that failed on some inputs (e.g. material_anything): "
                   "scored on the objects they have and marked †; the common input set ignores them")
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()