# src/ai_api_unified_http/router_guard.py

"""
Router settings this service cannot run safely.

The library's router has a follow-up mode, `router.followup`. Under
"reclassify", the default, each turn of a conversation is classified on its
own. Under "ratchet", a follow-up turn is never routed below the tier that
served the client's previous call, and the library keeps that tier on the
client object. That is exact only with one client per conversation.

This service pools clients: one per configuration for its own calls, and
one per profile for a profile's calls. Under "ratchet", one conversation's
tier would raise the next conversation's, and with the deployment's router,
the next caller's. So "ratchet" is refused wherever this service would put
it on a pooled client: the deployment's router stops the service at
startup, and a profile's router is refused when the profile is saved or
used. A conversation that has to hold its tier needs a per-turn floor
(`route_floor`) instead, which the conversation route does not take yet.

POST /v1/route builds a classify-only router for each request, so nothing
is shared there and its `followup` is left alone.

This module imports nothing from the service, so profiles.py and clients.py
can both use it.
"""

from typing import Final

from ai_api_unified.routing.router_config import AIRouterConfig, load_router_config
from ai_api_unified.util.env_settings import EnvSettings

# The library setting that holds the deployment's router, filled from
# models.json's `router` section or set in the environment.
ROUTER_SETTING: Final[str] = "COMPLETIONS_ROUTER_CONFIG"
RATCHET: Final[str] = "ratchet"


class RouterConfigError(RuntimeError):
    """Raised at startup when the deployment's router cannot run here."""


def shared_ratchet_problem(router: AIRouterConfig | None) -> str | None:
    """Why a router cannot run on a client this service shares, or None.

    Args:
        router: The router configuration, or None when there is none.

    Returns:
        str | None: The reason, naming the fix, or None when it is safe.
    """
    if router is None or router.followup != RATCHET:
        return None
    return (
        "router.followup 'ratchet' is not supported by this service: it "
        "shares one routing client across conversations, and the library "
        "keeps the ratchet's last tier on the client, so one conversation's "
        "tier would raise another's. Use 'reclassify', the default."
    )


def verify_router_config() -> None:
    """Refuse to start with a deployment router this service cannot share.

    Raises:
        RouterConfigError: The router's follow-up mode is "ratchet".
    """
    raw: str = str(EnvSettings().get_setting(ROUTER_SETTING, "") or "").strip()
    if not raw:
        return
    problem: str | None = shared_ratchet_problem(load_router_config(raw))
    if problem is not None:
        raise RouterConfigError(
            f"The deployment's router ({ROUTER_SETTING}, or `router` in "
            f"models.json): {problem}"
        )
