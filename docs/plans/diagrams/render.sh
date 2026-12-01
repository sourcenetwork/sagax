#!/bin/sh
# Renders every .mermaid file in this directory to a .png and a .svg beside it.
# Needs mmdc (mermaid-cli) on PATH.
set -eu
cd "$(dirname "$0")"
for source in *.mermaid; do
    name="${source%.mermaid}"
    mmdc --quiet --input "$source" --output "$name.svg" --backgroundColor white
    mmdc --quiet --input "$source" --output "$name.png" --backgroundColor white --scale 2
done
