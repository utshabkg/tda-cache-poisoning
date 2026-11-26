#!/usr/bin/env bash
# Download the datasets (CoOp layout, as TDA expects) and the CLIP weights.
# Usage: bash scripts/download_data.sh [ROOT]
#   ROOT defaults to $TDAP_ROOT or /media/20TB/datasets/tda-poison
# Layout produced:
#   ROOT/data/{oxford_pets,caltech-101,dtd,eurosat,oxford_flowers,imagenetv2}
#   ROOT/clip/{ViT-B-16.pt,RN50.pt}
#   ROOT/archives/  (downloaded archives, kept for re-extraction)
set -euo pipefail
ROOT="${1:-${TDAP_ROOT:-/media/20TB/datasets/tda-poison}}"
D="$ROOT/data"; A="$ROOT/archives"; C="$ROOT/clip"
mkdir -p "$D" "$A" "$C"

# be gentle with a shared machine
NICE="nice -n 10 ionice -c3"

fetch() {  # fetch URL OUT
    local url="$1" out="$2"
    if [ -s "$out" ]; then echo "have $(basename "$out")"; return; fi
    echo "get  $(basename "$out")"
    curl -fL --retry 5 --retry-delay 5 -C - -o "$out.part" "$url"
    mv "$out.part" "$out"
}
gdrive() {  # gdrive ID OUT  (small CoOp split files)
    fetch "https://drive.usercontent.google.com/download?id=$1&export=download" "$2"
}

# ---------------- Oxford Pets ----------------
mkdir -p "$D/oxford_pets"
fetch https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz "$A/pets_images.tar.gz"
fetch https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz "$A/pets_annotations.tar.gz"
[ -d "$D/oxford_pets/images" ] || $NICE tar -xzf "$A/pets_images.tar.gz" -C "$D/oxford_pets"
[ -d "$D/oxford_pets/annotations" ] || $NICE tar -xzf "$A/pets_annotations.tar.gz" -C "$D/oxford_pets"
gdrive 1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs "$D/oxford_pets/split_zhou_OxfordPets.json"

# ---------------- Flowers102 ----------------
mkdir -p "$D/oxford_flowers"
fetch https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz "$A/102flowers.tgz"
fetch https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat "$D/oxford_flowers/imagelabels.mat"
[ -d "$D/oxford_flowers/jpg" ] || $NICE tar -xzf "$A/102flowers.tgz" -C "$D/oxford_flowers"
gdrive 1AkcxCXeK_RCGCEC_GvmWxjcjaNhu-at0 "$D/oxford_flowers/cat_to_name.json"
gdrive 1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT "$D/oxford_flowers/split_zhou_OxfordFlowers.json"

# ---------------- DTD ----------------
fetch https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz "$A/dtd-r1.0.1.tar.gz"
[ -d "$D/dtd/images" ] || $NICE tar -xzf "$A/dtd-r1.0.1.tar.gz" -C "$D"
gdrive 1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x "$D/dtd/split_zhou_DescribableTextures.json"

# ---------------- Caltech101 (CaltechDATA; old vision.caltech.edu URL is dead) ----------------
fetch "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1" "$A/caltech-101.zip"
if [ ! -d "$D/caltech-101/101_ObjectCategories" ]; then
    $NICE unzip -q -o "$A/caltech-101.zip" -d "$D"
    rm -rf "$D/__MACOSX"
    $NICE tar -xzf "$D/caltech-101/101_ObjectCategories.tar.gz" -C "$D/caltech-101"
    rm -f "$D/caltech-101/101_ObjectCategories.tar.gz" "$D/caltech-101/Annotations.tar"
fi
gdrive 1hyarUivQE36mY6jSomru6Fjd-JzwcCzN "$D/caltech-101/split_zhou_Caltech101.json"

# ---------------- EuroSAT (HF mirror keeps the original 2750/ folder; old DFKI host is dead) ----------------
mkdir -p "$D/eurosat"
fetch https://huggingface.co/datasets/torchgeo/eurosat/resolve/main/EuroSAT.zip "$A/EuroSAT.zip"
[ -d "$D/eurosat/2750" ] || $NICE unzip -q -o "$A/EuroSAT.zip" -d "$D/eurosat"
gdrive 1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o "$D/eurosat/split_zhou_EuroSAT.json"

# ---------------- ImageNet-V2 matched-frequency (HF mirror; the S3 bucket now returns 403) ----------------
mkdir -p "$D/imagenetv2"
fetch https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz "$A/imagenetv2-matched-frequency.tar"
# the file is an uncompressed tar despite its .gz name
[ -d "$D/imagenetv2/imagenetv2-matched-frequency-format-val" ] || $NICE tar -xf "$A/imagenetv2-matched-frequency.tar" -C "$D/imagenetv2"
gdrive 1-61f_ol79pViBFDG_IDlUQSwoLcn2XXF "$D/imagenetv2/classnames.txt"

# DPE (third_party/DPE) looks for two datasets under other folder names
ln -sfn oxford_pets "$D/oxfordpets"
ln -sfn oxford_flowers "$D/flowers102"

# ---------------- CLIP weights (sha256 is part of the URL and checked by clip.load) ----------------
fetch https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt "$C/ViT-B-16.pt"
fetch https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt "$C/RN50.pt"
(cd "$C" && echo "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f  ViT-B-16.pt" | sha256sum -c - \
          && echo "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762  RN50.pt" | sha256sum -c -)

echo "---- image counts ----"
for d in oxford_pets/images oxford_flowers/jpg dtd/images caltech-101/101_ObjectCategories eurosat/2750 imagenetv2/imagenetv2-matched-frequency-format-val; do
    printf "%-55s %s\n" "$d" "$(find "$D/$d" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)"
done
echo "download done"
