"""Bootstrap Next Egg database schema, initial seed, and scoped MCP key inside HF Space."""

import asyncio
import os
import sys

from sqlalchemy import select, text
from sqlalchemy.orm import selectinload

BACKEND_DIR = os.environ.get("NEXT_EGG_BACKEND_DIR", "/app/next_egg/backend")
MCP_KEY_FILE = os.environ.get("NEXT_EGG_MCP_KEY_FILE", "/app/next_egg_mcp_key.txt")
SERVICE_KEY_NAME = "HF Space Next Egg AI"

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.db.seed import seed_initial_data  # noqa: E402
from app.db.session import AsyncSessionLocal, engine  # noqa: E402
from app.models import Base  # noqa: E402
from app.models.mcp_api_key import McpApiKey  # noqa: E402
from app.models.role import Role  # noqa: E402
from app.models.user import User  # noqa: E402
from app.schemas.mcp_key import McpKeyCreate  # noqa: E402
from app.services.expense_service import ExpenseService  # noqa: E402
from app.services.mcp_key_service import mcp_key_service  # noqa: E402


async def bootstrap() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(
            text(
                "ALTER TABLE users "
                "ADD COLUMN IF NOT EXISTS is_service_account BOOLEAN NOT NULL DEFAULT FALSE;"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE mcp_api_keys "
                "ADD COLUMN IF NOT EXISTS tool_mode VARCHAR(30) NOT NULL DEFAULT 'full';"
            )
        )
        await conn.execute(
            text(
                "ALTER TABLE mcp_api_keys "
                "ADD COLUMN IF NOT EXISTS copied_from_user_id VARCHAR(36);"
            )
        )

    async with AsyncSessionLocal() as db:
        await seed_initial_data(db)
        await ExpenseService().ensure_default_categories(db)

        owner_res = await db.execute(
            select(User)
            .options(selectinload(User.role))
            .join(Role, User.role_id == Role.id)
            .where(Role.code == "owner")
            .order_by(User.created_at.asc())
        )
        owner_user = owner_res.scalars().first()
        if not owner_user:
            raise RuntimeError("Owner user not found after seeding.")

        existing_res = await db.execute(
            select(McpApiKey)
            .where(
                McpApiKey.name == SERVICE_KEY_NAME,
                McpApiKey.revoked_at.is_(None),
                McpApiKey.is_active.is_(True),
            )
            .order_by(McpApiKey.created_at.desc())
        )
        existing_key = existing_res.scalars().first()

        if existing_key is not None and existing_key.expires_at is None:
            key_resp = await mcp_key_service.rotate_key(db, owner_user, existing_key.id)
        else:
            key_resp = await mcp_key_service.create_key(
                db,
                owner_user,
                McpKeyCreate(
                    name=SERVICE_KEY_NAME,
                    description="Auto-provisioned scoped key for Shahariar6566/qwen-chat",
                    preset_code="full_ops_add_only",
                ),
            )

        with open(MCP_KEY_FILE, "w", encoding="utf-8") as kf:
            kf.write(key_resp.raw_api_key + "\n")
        os.chmod(MCP_KEY_FILE, 0o600)

        print(
            f"DB bootstrap complete; MCP key ready (prefix={key_resp.key.key_prefix}, preset={key_resp.key.preset_code})."
        )

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(bootstrap())
