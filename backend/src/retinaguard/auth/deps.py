"""FastAPI authentication dependencies and role guards."""

from __future__ import annotations

import os
from typing import Callable, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from retinaguard.auth.jwt import decode_token
from retinaguard.db.models import User, UserRole
from retinaguard.db.session import get_db

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=True)
oauth2_scheme_optional = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    payload = decode_token(token)
    user_id: Optional[str] = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
            headers={"WWW-Authenticate": "Bearer"},
        )

    stmt = select(User).where(User.id == user_id)
    result = await db.execute(stmt)
    user = result.scalar_one_or_none()

    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


async def get_optional_current_user(
    token: Optional[str] = Depends(oauth2_scheme_optional),
    db: AsyncSession = Depends(get_db),
) -> Optional[User]:
    if not token:
        return None
    try:
        payload = decode_token(token)
        user_id = payload.get("sub")
        if not user_id:
            return None
        stmt = select(User).where(User.id == user_id)
        result = await db.execute(stmt)
        user = result.scalar_one_or_none()
        if user and user.is_active:
            return user
        return None
    except Exception:
        return None


def anonymous_screening_allowed() -> bool:
    """True only when local-demo anonymous screening is explicitly enabled."""
    return os.environ.get("ALLOW_ANONYMOUS_SCREENING", "false").lower() in ("true", "1", "yes")


async def get_user_or_anonymous_if_allowed(
    current_user: Optional[User] = Depends(get_optional_current_user),
) -> Optional[User]:
    """Require a login unless ALLOW_ANONYMOUS_SCREENING is enabled.

    Used by endpoints that the anonymous demo flow also needs (e.g. voice).
    """
    if current_user is None and not anonymous_screening_allowed():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please log in.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return current_user


def can_access_screening(user: User, created_by_id: Optional[str]) -> bool:
    """Clinicians and admins see every screening; screeners only their own."""
    if user.role in (UserRole.CLINICIAN, UserRole.ADMIN):
        return True
    return created_by_id is not None and created_by_id == user.id


def require_role(*roles: UserRole) -> Callable[[User], User]:
    def role_checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Operation not permitted for role: {current_user.role.value}",
            )
        return current_user

    return role_checker

