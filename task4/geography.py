"""Community-area lookup by ray casting and distances by the haversine formula."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


Coordinate = tuple[float, float]
Ring = list[Coordinate]
Polygon = list[Ring]
EARTH_RADIUS_KM = 6371.0088
BOUNDARY_TOLERANCE = 1e-10


@dataclass
class CommunityArea:
    number: int
    name: str
    polygons: list[Polygon]


def load_boundaries(path: Path) -> list[CommunityArea]:
    # Normalize Polygon and MultiPolygon features into the same structure.
    geojson = json.loads(path.read_text(encoding="utf-8"))
    areas: list[CommunityArea] = []

    for feature in geojson["features"]:
        geometry = feature["geometry"]
        coordinates = geometry["coordinates"]
        if geometry["type"] == "Polygon":
            coordinates = [coordinates]
        elif geometry["type"] != "MultiPolygon":
            continue

        # GeoJSON stores longitude first; retain interior rings as holes.
        polygons: list[Polygon] = []
        for polygon_coordinates in coordinates:
            rings: Polygon = []
            for ring_coordinates in polygon_coordinates:
                ring = [
                    (float(point[0]), float(point[1])) for point in ring_coordinates
                ]
                rings.append(ring)
            polygons.append(rings)

        properties = feature["properties"]
        areas.append(
            CommunityArea(
                number=int(properties["area_numbe"]),
                name=properties["community"],
                polygons=polygons,
            )
        )

    return sorted(areas, key=lambda area: area.number)


def ring_location(longitude: float, latitude: float, ring: Ring) -> str:
    """Return inside, outside, or boundary, with a horizontal ray to the east."""
    inside = False
    previous = ring[-1]

    for current in ring:
        x1, y1 = previous
        x2, y2 = current
        previous = current

        # Recognize points on an edge before counting ray crossings.
        cross_product = (longitude - x1) * (y2 - y1) - (latitude - y1) * (x2 - x1)
        within_x = (
            min(x1, x2) - BOUNDARY_TOLERANCE
            <= longitude
            <= max(x1, x2) + BOUNDARY_TOLERANCE
        )
        within_y = (
            min(y1, y2) - BOUNDARY_TOLERANCE
            <= latitude
            <= max(y1, y2) + BOUNDARY_TOLERANCE
        )
        if abs(cross_product) <= BOUNDARY_TOLERANCE and within_x and within_y:
            return "boundary"

        # A half-open crossing rule avoids counting a vertex twice.
        if (y1 > latitude) != (y2 > latitude):
            crossing_x = x1 + (latitude - y1) * (x2 - x1) / (y2 - y1)
            if longitude < crossing_x:
                inside = not inside

    return "inside" if inside else "outside"


def find_community_area(
    latitude: float,
    longitude: float,
    areas: list[CommunityArea],
) -> CommunityArea | None:
    # Shared edges belong to the lowest area number, giving a stable assignment.
    for area in areas:
        for polygon in area.polygons:
            exterior = ring_location(longitude, latitude, polygon[0])
            if exterior == "outside":
                continue

            # A point inside an interior ring is outside the polygon.
            inside_hole = False
            for hole in polygon[1:]:
                if ring_location(longitude, latitude, hole) == "inside":
                    inside_hole = True
                    break

            if not inside_hole:
                return area

    return None


def haversine_km(
    latitude1: float,
    longitude1: float,
    latitude2: float,
    longitude2: float,
) -> float:
    # Convert angular differences to radians before applying haversine.
    latitude1, latitude2 = map(math.radians, (latitude1, latitude2))
    latitude_difference = latitude2 - latitude1
    longitude_difference = math.radians(longitude2 - longitude1)

    haversine = math.sin(latitude_difference / 2) ** 2
    haversine += (
        math.cos(latitude1)
        * math.cos(latitude2)
        * math.sin(longitude_difference / 2) ** 2
    )
    # Clamp rounding drift for coincident or nearly antipodal points.
    central_angle = 2 * math.asin(math.sqrt(min(1.0, max(0.0, haversine))))
    return EARTH_RADIUS_KM * central_angle
