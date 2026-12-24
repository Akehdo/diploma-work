#!/usr/bin/env bash
# Code (and the tumour model, if there is one) in one file for the server,
# for copying over SFTP instead of git: dist/diploma-work-server.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
files=()
# Tracked and new files, without ignored ones; docs/ is not needed there.
while IFS= read -r -d '' f; do
    [[ "$f" == docs/* || ! -f "$f" ]] || files+=("$f")
done < <(git ls-files -z --cached --others --exclude-standard)
[[ ! -f models/tumor.pt ]] || files+=(models/tumor.pt)
tar -czf dist/diploma-work-server.tar.gz --transform 's#^#diploma-work/#' "${files[@]}"
echo "dist/diploma-work-server.tar.gz: ${#files[@]} files, $(du -h dist/diploma-work-server.tar.gz | cut -f1)"
