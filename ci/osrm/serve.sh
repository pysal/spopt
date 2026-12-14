#!/usr/bin/env bash
# Build the OSRM graph for ci/osrm/dublin.osm.pbf (if not built yet) and serve it.
# Usage: ci/osrm/serve.sh [port]
# Then:  SPOPT_OSRM_URL=http://localhost:<port> pytest spopt/tests/test_route
# On macOS port 5000 is often taken by AirPlay, so pass another port there.
# Delete ci/osrm/build after changing the extract or the image.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
port="${1:-5000}"
image="ghcr.io/project-osrm/osrm-backend:v26.11.0-debian@sha256:e1929ae2818226284d7ef007329098a30851c11528ab3712bc9c8d68da78278b"
build="$here/build"

if [ ! -f "$build/dublin.osrm.mldgr" ]; then
  mkdir -p "$build"
  cp "$here/dublin.osm.pbf" "$build/"
  docker run --rm -v "$build:/data" "$image" osrm-extract -p /opt/car.lua /data/dublin.osm.pbf
  docker run --rm -v "$build:/data" "$image" osrm-partition /data/dublin.osrm
  docker run --rm -v "$build:/data" "$image" osrm-customize /data/dublin.osrm
fi

docker rm -f spopt-osrm >/dev/null 2>&1 || true
docker run -d --name spopt-osrm -p "$port:5000" -v "$build:/data" "$image" \
  osrm-routed --algorithm mld --max-table-size 1000 /data/dublin.osrm

for _ in $(seq 60); do
  if curl -sf "http://localhost:$port/nearest/v1/driving/-6.26,53.35" >/dev/null; then
    echo "osrm is serving on http://localhost:$port"
    exit 0
  fi
  sleep 1
done
docker logs spopt-osrm
exit 1
