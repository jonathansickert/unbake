"""
Download the UnBake dataset from Hugging Face (JonathanSickert/unbake) into data/ (unbake/paths.py).

    python scripts/download_dataset.py                       # everything except the radiance EXRs
    python scripts/download_dataset.py --subset objaverse --revision <commit>

The radiance EXRs (renders of the baked lighting) are only needed to rebuild the dataset; --exr includes them.
"""
import argparse

from unbake import DATA

REPO = "JonathanSickert/unbake"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output", default=DATA, help="dataset root")
    ap.add_argument("--subset", choices=("objaverse", "dtc"), default=None, help="only one of the datasets")
    ap.add_argument("--revision", default=None, help="dataset commit (default: the latest)")
    ap.add_argument("--exr", action="store_true", help="also download the radiance EXRs (large)")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=REPO, repo_type="dataset", revision=args.revision, local_dir=args.output,
                      allow_patterns=[f"{args.subset}/*"] if args.subset else None,
                      ignore_patterns=None if args.exr else ["*.exr"])


if __name__ == "__main__":
    main()
