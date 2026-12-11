"""Tests for authentication, JWT handling, and role-based access control."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from retinaguard.api.main import app
from retinaguard.auth.jwt import create_access_token, hash_password
from retinaguard.db.base import Base
from retinaguard.db.models import User, UserRole
from retinaguard.db.session import get_db


@pytest.fixture
async def test_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
    async with sessionmaker() as session:
        yield session

    await engine.dispose()


@pytest.fixture
async def client(test_db: AsyncSession):
    async def override_get_db():
        yield test_db

    app.dependency_overrides[get_db] = override_get_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_auth_login_success(client: AsyncClient, test_db: AsyncSession):
    # Create test user
    user = User(
        email="clinician@hospital.in",
        hashed_password=hash_password("DoctorPass123!"),
        role=UserRole.CLINICIAN,
        is_active=True,
    )
    test_db.add(user)
    await test_db.commit()

    resp = await client.post(
        "/auth/login",
        data={"username": "clinician@hospital.in", "password": "DoctorPass123!"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["role"] == "clinician"
    assert data["email"] == "clinician@hospital.in"


@pytest.mark.asyncio
async def test_auth_login_invalid_password(client: AsyncClient, test_db: AsyncSession):
    user = User(
        email="screener@clinic.in",
        hashed_password=hash_password("CorrectPass123!"),
        role=UserRole.SCREENER,
        is_active=True,
    )
    test_db.add(user)
    await test_db.commit()

    resp = await client.post(
        "/auth/login",
        data={"username": "screener@clinic.in", "password": "WrongPassword!"},
    )
    assert resp.status_code == 401
    assert "Incorrect email or password" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_auth_login_nonexistent_user(client: AsyncClient, test_db: AsyncSession):
    resp = await client.post(
        "/auth/login",
        data={"username": "ghost@clinic.in", "password": "SomePassword123!"},
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_role_guard_blocks_unauthorized_role(client: AsyncClient, test_db: AsyncSession):
    # Screener user should NOT be able to review screenings (requires CLINICIAN or ADMIN)
    screener = User(
        email="screener2@clinic.in",
        hashed_password=hash_password("Pass123!"),
        role=UserRole.SCREENER,
        is_active=True,
    )
    test_db.add(screener)
    await test_db.commit()

    token = create_access_token(data={"sub": screener.id, "role": "screener"})
    resp = await client.post(
        "/screenings/some-id/review",
        json={"decision": "confirm"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 403
    assert "Operation not permitted" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_role_guard_allows_clinician(client: AsyncClient, test_db: AsyncSession):
    clinician = User(
        email="doctor@hospital.in",
        hashed_password=hash_password("Pass123!"),
        role=UserRole.CLINICIAN,
        is_active=True,
    )
    test_db.add(clinician)
    await test_db.commit()

    token = create_access_token(data={"sub": clinician.id, "role": "clinician"})
    resp = await client.get("/screenings", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


@pytest.mark.asyncio
async def test_admin_can_create_clinician_user(client: AsyncClient, test_db: AsyncSession):
    admin = User(
        email="admin@hospital.in",
        hashed_password=hash_password("AdminPass123!"),
        role=UserRole.ADMIN,
        is_active=True,
    )
    test_db.add(admin)
    await test_db.commit()

    token = create_access_token(data={"sub": admin.id, "role": "admin"})
    resp = await client.post(
        "/auth/users",
        json={
            "email": "new.clinician@hospital.in",
            "password": "SecurePassword123!",
            "role": "clinician",
        },
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["email"] == "new.clinician@hospital.in"
    assert data["role"] == "clinician"
    assert data["is_active"] is True


@pytest.mark.asyncio
async def test_non_admin_cannot_create_user(client: AsyncClient, test_db: AsyncSession):
    screener = User(
        email="screener.create@clinic.in",
        hashed_password=hash_password("Pass123!"),
        role=UserRole.SCREENER,
        is_active=True,
    )
    test_db.add(screener)
    await test_db.commit()

    token = create_access_token(data={"sub": screener.id, "role": "screener"})
    resp = await client.post(
        "/auth/users",
        json={
            "email": "unauthorized@hospital.in",
            "password": "SecurePassword123!",
            "role": "clinician",
        },
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 403



# ---------------------------------------------------------------------------
# Signing secret, endpoint protection and screening ownership
# ---------------------------------------------------------------------------


def test_jwt_secret_required(monkeypatch):
    from retinaguard.auth.jwt import JWTSecretNotConfiguredError, get_jwt_secret

    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    with pytest.raises(JWTSecretNotConfiguredError):
        get_jwt_secret()


def test_jwt_secret_rejects_short_value(monkeypatch):
    from retinaguard.auth.jwt import JWTSecretNotConfiguredError, get_jwt_secret

    monkeypatch.setenv("JWT_SECRET_KEY", "too-short")
    with pytest.raises(JWTSecretNotConfiguredError):
        get_jwt_secret()


@pytest.mark.asyncio
async def test_voice_requires_login_when_anonymous_disabled(client: AsyncClient, monkeypatch):
    monkeypatch.setenv("ALLOW_ANONYMOUS_SCREENING", "false")
    resp = await client.post("/voice", json={"text": "hello", "language": "en"})
    assert resp.status_code == 401


async def _make_user(db: AsyncSession, email: str, role: UserRole) -> tuple[User, dict]:
    user = User(email=email, hashed_password=hash_password("Pass123!"), role=role, is_active=True)
    db.add(user)
    await db.commit()
    token = create_access_token(data={"sub": user.id, "role": role.value})
    return user, {"Authorization": f"Bearer {token}"}


async def _make_screening(db: AsyncSession, created_by_id: str | None):
    from retinaguard.db.models import Screening

    s = Screening(pseudonym_id="a" * 64, result_json="{}", created_by_id=created_by_id)
    db.add(s)
    await db.commit()
    return s


@pytest.mark.asyncio
async def test_screener_sees_only_own_screenings(client: AsyncClient, test_db: AsyncSession):
    alice, alice_h = await _make_user(test_db, "alice@clinic.in", UserRole.SCREENER)
    bob, _ = await _make_user(test_db, "bob@clinic.in", UserRole.SCREENER)
    _, clin_h = await _make_user(test_db, "clin@clinic.in", UserRole.CLINICIAN)
    alice_s = await _make_screening(test_db, alice.id)
    bob_s = await _make_screening(test_db, bob.id)
    anon_s = await _make_screening(test_db, None)

    # Detail: own -> 200, someone else's or anonymous -> 404
    assert (await client.get(f"/screenings/{alice_s.id}", headers=alice_h)).status_code == 200
    assert (await client.get(f"/screenings/{bob_s.id}", headers=alice_h)).status_code == 404
    assert (await client.get(f"/screenings/{anon_s.id}", headers=alice_h)).status_code == 404

    # PDF report follows the same rule
    resp = await client.get(f"/screenings/{bob_s.id}/report.pdf", headers=alice_h)
    assert resp.status_code == 404

    # List: screener sees only their own; clinician sees all
    ids = {s["id"] for s in (await client.get("/screenings", headers=alice_h)).json()}
    assert ids == {alice_s.id}
    ids = {s["id"] for s in (await client.get("/screenings", headers=clin_h)).json()}
    assert {alice_s.id, bob_s.id, anon_s.id} <= ids

    # Clinician can open any screening
    assert (await client.get(f"/screenings/{bob_s.id}", headers=clin_h)).status_code == 200
