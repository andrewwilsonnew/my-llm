# Downloads trained checkpoints from the project's GitHub release into data/: the Wikipedia base model (~400MB) and
# its chat fine-tune (~400MB) by default, or any named ones, including the small Shakespeare models (~43MB each); see
# the README's Results and the release notes for how they were trained.
# Usage: python src/get_models.py [names...]   then e.g. python src/serve.py
import argparse, os
from common import data_path, download

RELEASE = "https://github.com/andrewwilsonnew/my-llm/releases/download/models-v1/{}.safetensors"
MODELS = ["wiki_full", "chat"]  # the default
SHAKESPEARE = ["tiny_shakespeare_char", "tiny_shakespeare_char_nodropout", "tiny_shakespeare_bpe1024",
               "shakespeare_complete_char", "shakespeare_complete_bpe1024"]

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", default=MODELS, choices=MODELS + SHAKESPEARE,
                   help="models to fetch (default: wiki_full and chat)")
    args = p.parse_args(argv)
    for name in args.names:
        path = data_path(f"{name}.safetensors")
        if not os.path.exists(path):
            print(f"downloading {name}")
        download(RELEASE.format(name), path)
        print(f"{path}: {os.path.getsize(path) / 1e6:,.0f}MB")

if __name__ == "__main__":
    main()
