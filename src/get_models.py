# Downloads trained checkpoints from the project's GitHub releases into data/: by default the 2,048-token Wikipedia
# base model and its chat fine-tune (models-v2, ~400MB each), or any named ones, including the 1,024-token originals
# and the small Shakespeare models (models-v1), chat_wiki, which calls the calculator and Wikipedia (models-v3), and
# chat_python, which also runs Python in a sandbox (models-v4), and chat_rag, which answers from retrieved passages
# (models-v5);
# see the README's Results and the release notes for how each was
# trained. Each file is checked against the SHA-256 GitHub records for it: a corrupt download is deleted, and a local
# file that doesn't match (an older upload under the same name) is fetched again.
# Usage: python src/get_models.py [names...]   then e.g. python src/serve.py
import argparse, hashlib, os
from common import data_path, download

URL = "https://github.com/andrewwilsonnew/my-llm/releases/download/{}/{}.safetensors"
MODELS = {  # name -> (release, SHA-256)
    "chat_rag": ("models-v5", "6d70b5d7acd0b3b324039e36ba0019370eef6fde036ff61c87681c4f6524d6ff"),
    "chat_python": ("models-v4", "3c6ab42b45c2187411a3fcf96d1381b613063dd8ab8359d4bbdfe17aad151d22"),
    "chat_wiki": ("models-v3", "59cf0af88d9bdeb14db8ccd98368252bbd88271af0b87201e1d3bc91bd8a0e34"),
    "wiki_long": ("models-v2", "dd19123895b28c4edab346b028edc97b2972837c32ae0c23f38fcf47bd9b7d41"),
    "chat_long": ("models-v2", "c101e850df9eb01dcb06b973b8d147304f4afcab1c0be8d92dfe3290db37f692"),
    "wiki_full": ("models-v1", "712391c53b741e0dd76e6cbd19ec1da5ef1a435dff4ca895f19d05551904430e"),
    "chat": ("models-v1", "cbcca29087a4797267ee635b9de976c959a7d79881511cd9e31afede3ac45b2b"),
    "tiny_shakespeare_char": ("models-v1", "cb90dbadc0b1b08c66ad23ebf6a814829bbb13e5bf08bc66a87da89dc86c0c52"),
    "tiny_shakespeare_char_nodropout": ("models-v1", "3ddfed491c3181982bab4974d8581d912da06b08c495b15dd56884d2180f651e"),
    "tiny_shakespeare_bpe1024": ("models-v1", "362350d16a5798aeba67a38d06c6e16c8528d3efa2e6b1522e7892db35ce01f6"),
    "shakespeare_complete_char": ("models-v1", "7293251692cbdc1ab6d6f5bc1fba63a5963a01cfccf0fba934a552318f58868d"),
    "shakespeare_complete_bpe1024": ("models-v1", "5defb6d2ca0c84b829403721c0eb771ac3618a7ce25a222fd22cd8347c146a1f"),
}
DEFAULT = ["wiki_long", "chat_long"]

def url(name):
    return URL.format(MODELS[name][0], name)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", default=DEFAULT, choices=list(MODELS),
                   help="models to fetch (default: wiki_long and chat_long)")
    args = p.parse_args(argv)
    for name in args.names:
        path = data_path(f"{name}.safetensors")
        if os.path.exists(path) and sha256(path) != MODELS[name][1]:
            print(f"{path} doesn't match the release; fetching it again")
            os.remove(path)
        if not os.path.exists(path):
            print(f"downloading {name}")
            download(url(name), path)
            if sha256(path) != MODELS[name][1]:
                os.remove(path)
                raise SystemExit(f"{name}: the download doesn't match the release's SHA-256; try again")
        print(f"{path}: {os.path.getsize(path) / 1e6:,.0f}MB, verified")

if __name__ == "__main__":
    main()
