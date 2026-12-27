from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest

from interax_work import RenderboardOperation
from interax_work.harness.http import create_app
from interax_work.harness.service import SessionService

from .helpers import internal_renderboard
from .test_skill_runtime import root_config


@pytest.mark.parametrize("agent_type", ["coding", "streaming"])
async def test_http_selects_text_session_root(tmp_path: Path, agent_type: str) -> None:
    service = SessionService(root_config(), skill_root="skills", workspace_parent=tmp_path)
    try:
        client = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=create_app(service)), base_url="http://harness"
        )
        async with client:
            response = await client.post("/v1/sessions", json={"agentType": agent_type})
            assert response.status_code == 201
            status = await client.get(response.json()["statusUrl"])
            from interax_work import parse_status

            snapshot = parse_status(status.text)
            assert snapshot.agent_type == agent_type
            assert not snapshot.renderboard.enabled
            assert not snapshot.renderboard.pages
            assert (
                await client.post("/v1/sessions", json={"agentType": "invalid"})
            ).status_code == 400
    finally:
        await service.close()


async def test_skill_catalog_ignores_only_removed_skill_cache(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    shutil.copytree("skills/live-slides", root / "live-slides")
    service = SessionService(root_config(), skill_root=root, workspace_parent=tmp_path / "work")
    try:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=create_app(service)), base_url="http://harness"
        ) as client:
            clean = await client.get("/v1/skills")
            assert clean.status_code == 200
            assert [skill["name"] for skill in clean.json()["skills"]] == ["live-slides"]
            removed = root / "retired"
            cache = removed / "__pycache__"
            cache.mkdir(parents=True)
            (cache / "example.cpython-312.pyc").touch()
            upgraded = await client.get("/v1/skills")
            assert upgraded.status_code == 200
            assert upgraded.json() == clean.json()
            (removed / "SKILL.md").write_text("invalid declaration", encoding="utf-8")
            assert (await client.get("/v1/skills")).status_code == 400
    finally:
        await service.close()


async def test_http_commands_and_read_only_observation(tmp_path: Path) -> None:
    service = SessionService(root_config(), skill_root="skills", workspace_parent=tmp_path)
    app = create_app(service, token="test-token", origins=("https://frontend.test",))
    try:
        client = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://harness"
        )
        async with client:
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/v1/skills")).status_code == 401
            client.headers["Authorization"] = "Bearer test-token"
            preflight = await client.options(
                "/v1/skills",
                headers={
                    "Origin": "https://frontend.test",
                    "Access-Control-Request-Method": "HEAD",
                    "Access-Control-Request-Headers": "Authorization",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers["access-control-allow-origin"] == "https://frontend.test"
            assert preflight.headers["cache-control"] == "no-store"
            assert preflight.headers["x-content-type-options"] == "nosniff"
            catalog = await client.get("/v1/skills")
            assert catalog.status_code == 200
            assert [skill["name"] for skill in catalog.json()["skills"]] == ["live-slides"]
            response = await client.post("/v1/sessions", json={"skill": "live-slides"})
            assert response.status_code == 201
            descriptor = response.json()
            identity = descriptor["sessionId"]
            prefix = f"/v1/sessions/{identity}"
            status = await client.get(descriptor["statusUrl"])
            assert status.status_code == 200
            assert "## session" in status.text
            assert '"schema_version": 3' in status.text
            assert "projectTree" not in status.text
            assert '"progress":' not in status.text
            assert status.headers["cache-control"] == "no-store"
            assert (await client.head(descriptor["statusUrl"])).status_code == 200
            assert (
                await client.put(descriptor["statusUrl"], content="overwrite")
            ).status_code == 405
            agent = cast(Any, service)._sessions[identity].example.initialize()
            board = internal_renderboard(agent)
            board.apply(
                RenderboardOperation(
                    action="create_item", pageid=0, item_id="http-test", content="<p>original</p>"
                )
            )
            entry = next(
                item
                for item in agent.read_status().renderboard.items
                if item.item_id == "http-test"
            )
            original = entry.active_revision
            board.apply(
                RenderboardOperation(
                    action="update_item", pageid=0, item_id="http-test", content="<p>changed</p>"
                )
            )
            file_response = await client.get(f"{prefix}/files/{entry.html_path}")
            assert file_response.status_code == 200
            assert "sandbox allow-scripts" in file_response.headers["content-security-policy"]
            restore = await client.post(
                f"{prefix}/renderboard/restore",
                json={
                    "pageId": 0,
                    "itemId": "http-test",
                    "revision": original,
                },
            )
            assert restore.status_code == 200
            assert restore.json()["activeRevision"] > original
            generic_restore = await client.post(
                f"{prefix}/renderboard/restore",
                json={
                    "itemId": "renderboard:0:http-test",
                    "revision": original,
                },
            )
            assert generic_restore.status_code == 200
            assert generic_restore.json()["activeRevision"] > restore.json()["activeRevision"]
            assert (await client.get(f"{prefix}/files/STATUS.md")).status_code == 404
            assert (await client.get(f"{prefix}/files/.interax/session.lock")).status_code == 404
            assert (await client.get(f"{prefix}/files/.interax/state.json")).status_code == 404
            assert (
                await client.post("/v1/sessions", json={"skill": "../live-slides"})
            ).status_code == 400
            assert (
                await client.post(f"{prefix}/delegations", json={"goal": " "})
            ).status_code == 400
            assert (
                await client.post(
                    f"{prefix}/renderboard/restore",
                    json={
                        "pageId": True,
                        "itemId": "http-test",
                        "revision": original,
                    },
                )
            ).status_code == 400
            assert (await client.get("/sdk/interax.js")).status_code == 200
            quick = await client.post(
                "/v1/quick-session", json={"goal": "Answer", "application": "missing"}
            )
            assert quick.status_code == 200
            assert '"type": "error"' in quick.text
            assert (await client.delete(prefix)).status_code == 204
            assert (await client.get(descriptor["statusUrl"])).status_code == 200
            history = (await client.get("/v1/sessions")).json()["sessions"]
            assert [entry["sessionId"] for entry in history] == [identity]
            assert (await client.post(f"{prefix}/open")).json()["sessionId"] == identity
    finally:
        await service.close()


@pytest.mark.parametrize("status_code", [400, 401, 404, 409])
async def test_http_error_responses_keep_header_policy(tmp_path: Path, status_code: int) -> None:
    service = SessionService(root_config(), skill_root="skills", workspace_parent=tmp_path)
    app = create_app(service, token="test-token", origins=("https://frontend.test",))
    try:
        if status_code == 409:
            await service.close()
        client = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            base_url="http://harness",
            headers={"Origin": "https://frontend.test"},
        )
        async with client:
            if status_code != 401:
                client.headers["Authorization"] = "Bearer test-token"
            if status_code in {400, 409}:
                response = await client.post(
                    "/v1/sessions", json={"agentType": "invalid"} if status_code == 400 else {}
                )
            else:
                response = await client.get("/v1/sessions/missing")
            assert response.status_code == status_code
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["x-content-type-options"] == "nosniff"
            assert response.headers["access-control-allow-origin"] == "https://frontend.test"
            assert set(response.json()) == {"error"}
    finally:
        await service.close()


@pytest.mark.parametrize("path", ["outside.html", "renderboard/pages/link.html"])
async def test_render_file_requires_registration_and_local_regular_files(
    tmp_path: Path, path: str
) -> None:
    service = SessionService(root_config(), skill_root="skills", workspace_parent=tmp_path / "work")
    try:
        descriptor = await service.create_session("live-slides")
        agent = cast(Any, service)._sessions[descriptor.session_id].example.initialize()
        secret = tmp_path / "secret.html"
        secret.write_text("secret")
        link = agent.workspace_root / path
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(secret)
        with pytest.raises(FileNotFoundError):
            await service.render_file(descriptor.session_id, path)
    finally:
        await service.close()
