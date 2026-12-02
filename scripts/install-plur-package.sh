#!/usr/bin/env bash
# Install a published @plur-ai/core into vendor-pkg/<version>/ for --mode package.
# Kept outside the harness's own dependencies so any release can be measured
# side by side without touching pnpm-lock.yaml.
set -euo pipefail
version="${1:?usage: scripts/install-plur-package.sh <version>}"
root="$(cd "$(dirname "$0")/.." && pwd)"
dest="$root/vendor-pkg/$version"
mkdir -p "$dest"
cd "$dest"
[ -f package.json ] || echo '{"name":"plur-bench-vendor-pkg","private":true}' > package.json
npm install --no-audit --no-fund --save-exact "@plur-ai/core@$version"
node -e "const p=require('./node_modules/@plur-ai/core/package.json');if(p.version!==process.argv[1]){console.error('installed '+p.version+', wanted '+process.argv[1]);process.exit(1)}console.log('@plur-ai/core '+p.version+' ready in '+process.cwd())" "$version"
