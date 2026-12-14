#!/usr/bin/env bash
# Rebuild ci/osrm/dublin.osm.pbf, the road network for the Dublin pubs route test.
# It is Geofabrik's Ireland extract clipped to the pubs' bounding box plus ~3 km,
# keeping only roads and turn restrictions, without OSM edit metadata.
# Needs osmium (conda-forge osmium-tool) and downloads ~420 MB from Geofabrik.
# Current file: built 2026-12-11 from ireland-and-northern-ireland-latest.osm.pbf
# (md5 dd1e96d3d5c8c5fe2623aadd3708fab1).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

curl -sSL -o "$work/ireland.osm.pbf" \
  https://download.geofabrik.de/europe/ireland-and-northern-ireland-latest.osm.pbf

osmium extract -b -6.404,53.283,-6.110,53.430 --strategy complete_ways \
  "$work/ireland.osm.pbf" -o "$work/bbox.osm.pbf"

osmium tags-filter "$work/bbox.osm.pbf" \
  w/highway=motorway,motorway_link,trunk,trunk_link,primary,primary_link,secondary,secondary_link,tertiary,tertiary_link,unclassified,residential,living_street,service,road \
  r/type=restriction \
  -o "$work/roads.osm.pbf"

osmium cat "$work/roads.osm.pbf" -f pbf,add_metadata=false \
  -o "$here/dublin.osm.pbf" --overwrite
