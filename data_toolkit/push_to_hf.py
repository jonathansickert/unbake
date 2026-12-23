"""Upload baked_env (objaverse/<sha256>/ and dtc/<name>/ subsets) to the Hugging Face dataset repo, replacing its
contents (remote files missing from baked_env are deleted in the same commit). Run from the repo root after
`huggingface-cli login`."""
from huggingface_hub import HfApi

api = HfApi()
api.upload_folder(repo_id='JonathanSickert/unbake', folder_path='baked_env', repo_type='dataset',
                  delete_patterns='*', ignore_patterns=['.DS_Store', '**/.DS_Store'])
