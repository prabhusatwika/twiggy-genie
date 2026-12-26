"""Idempotent dataset loader for Twiggy Genie (reads directly from source ZIP)."""

import asyncio
import json
import zipfile
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import PROJECT_ROOT, get_settings
from app.core.constants import ALLOWED_ALLERGENS, VegType
from app.db.session import (
    configure_windows_event_loop,
    dispose_engine,
    get_sessionmaker,
)
from app.models.catalog import Dish, Restaurant

EXPECTED_RESTAURANT_COUNT = 120
EXPECTED_DISH_COUNT = 3000
DISH_BATCH_SIZE = 500


@dataclass(frozen=True)
class SeedStats:
    """Summary of records upserted during a seed run."""

    restaurants_upserted: int
    dishes_upserted: int


def _resolve_zip_entry(zf: zipfile.ZipFile, filename: str) -> str:
    """Locate an entry by basename inside the ZIP archive."""
    matches = [name for name in zf.namelist() if name.endswith(f"/{filename}") or name == filename]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 '{filename}' in ZIP, found {matches}")
    return matches[0]


def load_dataset_from_zip(
    zip_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read and validate restaurants.json and dishes.json in memory from the ZIP."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset ZIP not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        rest_entry = _resolve_zip_entry(zf, "restaurants.json")
        dish_entry = _resolve_zip_entry(zf, "dishes.json")
        restaurants_raw: list[dict[str, Any]] = json.loads(zf.read(rest_entry).decode("utf-8"))
        dishes_raw: list[dict[str, Any]] = json.loads(zf.read(dish_entry).decode("utf-8"))

    if len(restaurants_raw) != EXPECTED_RESTAURANT_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_RESTAURANT_COUNT} restaurants, got {len(restaurants_raw)}"
        )
    if len(dishes_raw) != EXPECTED_DISH_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_DISH_COUNT} dishes, got {len(dishes_raw)}"
        )

    rest_ids = {r["id"] for r in restaurants_raw}
    if len(rest_ids) != EXPECTED_RESTAURANT_COUNT:
        raise ValueError("Duplicate restaurant IDs detected in dataset")

    dish_ids = {d["id"] for d in dishes_raw}
    if len(dish_ids) != EXPECTED_DISH_COUNT:
        raise ValueError("Duplicate dish IDs detected in dataset")

    valid_veg_types = {v.value for v in VegType}
    restaurants: list[dict[str, Any]] = []
    for r in restaurants_raw:
        restaurants.append(
            {
                "id": str(r["id"]),
                "name": str(r["name"]),
                "city": str(r["city"]),
                "cuisine": str(r["cuisine"]),
                "description": str(r["description"]),  # Verbatim untrusted data
                "lat": float(r["lat"]),
                "lng": float(r["lng"]),
                "rating": Decimal(str(r["rating"])),
                "open_hours": str(r["open_hours"]),
                "is_open": bool(r["is_open"]),
                "price_band": int(r["price_band"]),
            }
        )

    dishes: list[dict[str, Any]] = []
    for d in dishes_raw:
        if d["restaurant_id"] not in rest_ids:
            raise ValueError(f"Dish {d['id']} references unknown restaurant {d['restaurant_id']}")

        spice = int(d["spice_level"])
        if not (0 <= spice <= 5):
            raise ValueError(f"Dish {d['id']} has invalid spice_level: {spice}")

        veg_type = str(d["veg_type"])
        if veg_type not in valid_veg_types:
            raise ValueError(f"Dish {d['id']} has invalid veg_type: {veg_type}")

        allergens = [str(a) for a in d["allergens"]]
        unknown_allergens = set(allergens) - ALLOWED_ALLERGENS
        if unknown_allergens:
            raise ValueError(f"Dish {d['id']} has unknown allergens: {unknown_allergens}")

        dishes.append(
            {
                "id": str(d["id"]),
                "restaurant_id": str(d["restaurant_id"]),
                "name": str(d["name"]),
                "veg_type": veg_type,
                "jain_friendly": bool(d["jain_friendly"]),
                "spice_level": spice,
                "allergens": allergens,
                "price": int(d["price"]),
                "prep_minutes": int(d["prep_minutes"]),
                "rating": Decimal(str(d["rating"])),
            }
        )

    return restaurants, dishes


async def seed_database(
    session: AsyncSession,
    zip_path: Path | None = None,
) -> SeedStats:
    """Atomically and idempotently upsert all restaurants and dishes into PostgreSQL."""
    settings = get_settings()
    resolved_zip = zip_path or (PROJECT_ROOT / settings.DATASET_ZIP_PATH)
    restaurants, dishes = load_dataset_from_zip(resolved_zip)

    async with session.begin():
        rest_stmt = pg_insert(Restaurant).values(restaurants)
        rest_stmt = rest_stmt.on_conflict_do_update(
            index_elements=[Restaurant.id],
            set_={
                "name": rest_stmt.excluded.name,
                "city": rest_stmt.excluded.city,
                "cuisine": rest_stmt.excluded.cuisine,
                "description": rest_stmt.excluded.description,
                "lat": rest_stmt.excluded.lat,
                "lng": rest_stmt.excluded.lng,
                "rating": rest_stmt.excluded.rating,
                "open_hours": rest_stmt.excluded.open_hours,
                "is_open": rest_stmt.excluded.is_open,
                "price_band": rest_stmt.excluded.price_band,
            },
        )
        await session.execute(rest_stmt)

        for i in range(0, len(dishes), DISH_BATCH_SIZE):
            batch = dishes[i : i + DISH_BATCH_SIZE]
            dish_stmt = pg_insert(Dish).values(batch)
            dish_stmt = dish_stmt.on_conflict_do_update(
                index_elements=[Dish.id],
                set_={
                    "restaurant_id": dish_stmt.excluded.restaurant_id,
                    "name": dish_stmt.excluded.name,
                    "veg_type": dish_stmt.excluded.veg_type,
                    "jain_friendly": dish_stmt.excluded.jain_friendly,
                    "spice_level": dish_stmt.excluded.spice_level,
                    "allergens": dish_stmt.excluded.allergens,
                    "price": dish_stmt.excluded.price,
                    "prep_minutes": dish_stmt.excluded.prep_minutes,
                    "rating": dish_stmt.excluded.rating,
                },
            )
            await session.execute(dish_stmt)

    return SeedStats(
        restaurants_upserted=len(restaurants),
        dishes_upserted=len(dishes),
    )


async def _run_cli() -> SeedStats:
    """Seed the configured development database."""
    session_factory = get_sessionmaker()
    try:
        async with session_factory() as session:
            return await seed_database(session)
    finally:
        await dispose_engine()


def main() -> None:
    """CLI entrypoint for seeding the development database."""
    configure_windows_event_loop()
    stats = asyncio.run(_run_cli())
    print(
        f"Seeded {stats.restaurants_upserted} restaurants and {stats.dishes_upserted} dishes."
    )


if __name__ == "__main__":
    main()
