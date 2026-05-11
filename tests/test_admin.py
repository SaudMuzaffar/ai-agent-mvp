"""Tests for GET /api/v1/admin/runs and /api/v1/admin/runs/{run_id}."""

from __future__ import annotations

import uuid

import pytest
from httpx import AsyncClient


async def _create_run(client: AsyncClient, message: str) -> dict:
    response = await client.post("/api/v1/chat", json={"message": message})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.asyncio
async def test_admin_list_runs(client: AsyncClient) -> None:
    """Three chat calls should produce three admin rows, newest first."""
    first = await _create_run(client, "one")
    second = await _create_run(client, "two")
    third = await _create_run(client, "three")

    response = await client.get("/api/v1/admin/runs")
    assert response.status_code == 200

    rows = response.json()
    assert len(rows) == 3
    assert rows[0]["user_input"] == "three"
    assert rows[1]["user_input"] == "two"
    assert rows[2]["user_input"] == "one"

    for row in rows:
        assert row["status"] == "success"
        assert "id" in row and "created_at" in row

    assert {row["id"] for row in rows} == {first["run_id"], second["run_id"], third["run_id"]}


@pytest.mark.asyncio
async def test_admin_get_run(client: AsyncClient) -> None:
    """Fetching a known run id returns the full record."""
    created = await _create_run(client, "specific run")

    response = await client.get(f"/api/v1/admin/runs/{created['run_id']}")
    assert response.status_code == 200

    row = response.json()
    assert row["id"] == created["run_id"]
    assert row["user_input"] == "specific run"
    assert row["status"] == "success"


@pytest.mark.asyncio
async def test_admin_get_run_404(client: AsyncClient) -> None:
    """Unknown run id returns 404."""
    response = await client.get(f"/api/v1/admin/runs/{uuid.uuid4()}")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_admin_list_runs_filter_by_status(client: AsyncClient) -> None:
    """The status filter narrows the result set."""
    await _create_run(client, "good")
    response = await client.get("/api/v1/admin/runs", params={"status": "success"})
    assert response.status_code == 200
    rows = response.json()
    assert all(r["status"] == "success" for r in rows)

    response = await client.get("/api/v1/admin/runs", params={"status": "failed"})
    assert response.status_code == 200
    assert response.json() == []
