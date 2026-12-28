# src/ai_api_unified_http/catalog.py

"""
The library's model catalog, as `GET /v1/catalog` serves it.

The same document prints without a server:

    python -m ai_api_unified_http.catalog
    docker run --rm --network none <image> python -m ai_api_unified_http.catalog

Both come from `catalog_json`, so a deployment check can compare an image
with a running service. The library builds the catalog from data: no key, no
provider SDK, no setting, and no network call. Keep this module's imports to
the library and the version, so the command stays that way too.
"""

import sys
from datetime import UTC, date, datetime
from functools import lru_cache
from typing import Any

from ai_api_unified import AIModelCatalog, get_model_catalog
from pydantic import Field

from .__version__ import __version__ as service_version


class CatalogResponse(AIModelCatalog):
    """Every engine and model the pinned library supports, as data.

    This is what the library supports, not what this deployment allows or can
    reach. It ignores the allow and deny lists, the configured models, the
    provider keys, and which engines' packages are installed.

    `models` lists every model, retired ones included, with its lifecycle. An
    engine's own `models` leaves most retired models out. One model can have
    two `uses` with the same capability at different prices, so tell uses
    apart by their `engines`. Prices are decimal strings.

    A model's `description` is text to show a person. With `description_source`
    `published` it is quoted from the page at `description_url`, usually the
    provider's. With `library` it is the library's sentence for the model's
    capability, and `description_url` is null. A use's `purpose` is that
    sentence for its capability. The wording changes between library versions,
    so show it and do not match on it.
    """

    service_version: str = Field(
        description="The ai-api-unified-http version that served or printed this."
    )


def catalog_json() -> str:
    """The catalog as JSON, built once a day.

    Only a price can change while a process runs: the library applies a rate
    a provider has announced from the day it starts (UTC).

    Returns:
        str: A CatalogResponse, with prices as strings so no rate is rounded.
    """
    return _catalog_json_on(datetime.now(UTC).date())


@lru_cache(maxsize=1)
def _catalog_json_on(day: date) -> str:
    """The catalog's JSON, kept until `day` is over."""
    # Every field the library's catalog has, so one it adds is served too.
    return CatalogResponse(
        service_version=service_version, **dict(get_model_catalog())
    ).model_dump_json()


@lru_cache(maxsize=1)
def described_models() -> dict[tuple[str, str], Any]:
    """The catalog's models by (provider, model), for their descriptions.

    `GET /v1/models` reads its descriptions here, so the two routes cannot
    say different things about one model.
    """
    return {
        (entry.provider, entry.model): entry for entry in get_model_catalog().models
    }


def main() -> int:
    """Print the catalog to stdout."""
    sys.stdout.write(catalog_json() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
