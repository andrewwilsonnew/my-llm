# Downloads trained checkpoints from the project's GitHub release into data/: the Wikipedia base model (~400MB) and
# its chat fine-tune (~400MB) by default, or any named ones, including the small Shakespeare models (~43MB each); see
# the README's Results and the release notes for how they were trained. Each file is checked against the SHA-256
# GitHub records for it: a corrupt download is deleted, and a local file that doesn't match (an older upload under the
# same name) is fetched again.
# Usage: python src/get_models.py [names...]   then e.g. python src/serve.py
import argparse, hashlib, os
from common import data_path, download

RELEASE = "https://github.com/andrewwilsonnew/my-llm/releases/download/models-v1/{}.safetensors"
SHA256 = {
    "wiki_full": "712391c53b741e0dd76e6cbd19ec1da5ef1a435dff4ca895f19d05551904430e",
    "chat": "cbcca29087a4797267ee635b9de976c959a7d79881511cd9e31afede3ac45b2b",
    "tiny_shakespeare_char": "cb90dbadc0b1b08c66ad23ebf6a814829bbb13e5bf08bc66a87da89dc86c0c52",
    "tiny_shakespeare_char_nodropout": "3ddfed491c3181982bab4974d8581d912da06b08c495b15dd56884d2180f651e",
    "tiny_shakespeare_bpe1024": "362350d16a5798aeba67a38d06c6e16c8528d3efa2e6b1522e7892db35ce01f6",
    "shakespeare_complete_char": "7293251692cbdc1ab6d6f5bc1fba63a5963a01cfccf0fba934a552318f58868d",
    "shakespeare_complete_bpe1024": "5defb6d2ca0c84b829403721c0eb771ac3618a7ce25a222fd22cd8347c146a1f",
}
DEFAULT = ["wiki_full", "chat"]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", default=DEFAULT, choices=list(SHA256),
                   help="models to fetch (default: wiki_full and chat)")
    args = p.parse_args(argv)
    for name in args.names:
        path = data_path(f"{name}.safetensors")
        if os.path.exists(path) and sha256(path) != SHA256[name]:
            print(f"{path} doesn't match the release; fetching it again")
            os.remove(path)
        if not os.path.exists(path):
            print(f"downloading {name}")
            download(RELEASE.format(name), path)
            if sha256(path) != SHA256[name]:
                os.remove(path)
                raise SystemExit(f"{name}: the download doesn't match the release's SHA-256; try again")
        print(f"{path}: {os.path.getsize(path) / 1e6:,.0f}MB, verified")

if __name__ == "__main__":
    main()
