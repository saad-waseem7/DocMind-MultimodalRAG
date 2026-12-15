#!/bin/sh
# Ubuntu, no sudo. Use the distribution's checksummed English language pack.
set -eu
target=$(python -c 'import sys; assert sys.prefix != sys.base_prefix, "Activate the virtual environment first"; print(sys.prefix + "/share/tessdata")')
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
apt-get download tesseract-ocr-eng
dpkg-deb -x ./*.deb unpacked
mkdir -p "$target"
cp unpacked/usr/share/tesseract-ocr/*/tessdata/eng.traineddata "$target/"
cp unpacked/usr/share/doc/tesseract-ocr-eng/copyright "$target/eng.copyright"
