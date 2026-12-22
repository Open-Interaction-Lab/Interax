"""Read the public Work delivery snapshot for A2A projection."""

from interax_work.harness.service import SessionService
from interax_work.status_view import StatusSnapshot


async def read_snapshot(service: SessionService, session_id: str) -> StatusSnapshot:
    """Obtain deliverable state through the Work service contract."""
    return await service.delivery_snapshot(session_id)
