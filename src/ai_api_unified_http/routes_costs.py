# src/ai_api_unified_http/routes_costs.py

"""
The cost summary: spend by user, team, project, key, or model over a range
of UTC days, read from the rollups in cost_rollup.py.

An admin key (HTTP_ADMIN_KEYS) sees every group. Any other key sees only the
spend made with its own label.
"""

from datetime import date, timedelta
from typing import Annotated, Any, Final, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from .cost_rollup import MAX_RANGE_DAYS, CostRollupStore, cost_rollup_store, summarize
from .schemas import CostSummaryResponse, ErrorResponse

COST_SUMMARY_PATH: Final[str] = "/v1/costs/summary"

router: APIRouter = APIRouter(prefix="/v1/costs")


@router.get(
    "/summary",
    response_model=CostSummaryResponse,
    response_model_by_alias=True,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Spend over a date range, grouped by user, team, project, key, or model",
)
async def cost_summary(
    http_request: Request,
    from_date: Annotated[date, Query(alias="from")],
    to_date: Annotated[date, Query(alias="to")],
    group_by: Literal["user", "team", "project", "key", "model"] = "team",
    team: str | None = None,
    project: str | None = None,
    user: str | None = None,
) -> Any:
    """Spend from the per-day rollups, oldest day to newest, inclusive.

    Args:
        http_request: The request, read for the caller's key and admin status.
        group_by: The dimension to group on.
        from_date: First UTC day, inclusive.
        to_date: Last UTC day, inclusive.
        team: Count only this team.
        project: Count only this project.
        user: Count only this user.

    Returns:
        CostSummaryResponse: The total and the groups, largest spend first.
    """
    if to_date < from_date:
        raise HTTPException(status_code=400, detail="to must not be before from.")
    if to_date - from_date > timedelta(days=MAX_RANGE_DAYS - 1):
        raise HTTPException(
            status_code=400, detail=f"The range is at most {MAX_RANGE_DAYS} days."
        )
    store: CostRollupStore | None = cost_rollup_store(http_request.app)
    if store is None:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(
                error="cost_rollup_unavailable",
                detail="Cost rollups need HTTP_REDIS_URL; it is not set.",
            ).model_dump(),
        )
    bool_admin: bool = bool(getattr(http_request.state, "is_admin", False))
    key: str | None = (
        None if bool_admin else getattr(http_request.state, "api_key_label", None)
    )
    rows: list[dict[str, Any]] = await store.rows(from_date, to_date)
    total, groups = summarize(
        rows,
        group_by,
        key=key,
        filters={"team": team, "project": project, "user": user},
    )
    return {
        "from": from_date.isoformat(),
        "to": to_date.isoformat(),
        "group_by": group_by,
        "currency": "USD",
        "total": total,
        "groups": groups,
    }
