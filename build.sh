#!/bin/sh
# Builds Potluck for every supported system into dist/.
set -e
cd "$(dirname "$0")"
for target in darwin/arm64 windows/amd64 windows/arm64 linux/amd64 linux/arm64; do
  os=${target%/*} arch=${target#*/} ext=
  [ "$os" = windows ] && ext=.exe
  CGO_ENABLED=0 GOOS=$os GOARCH=$arch go build -trimpath -ldflags="-s -w" -o "dist/potluck-$os-$arch$ext" .
  echo "dist/potluck-$os-$arch$ext"
done
