from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from scoped_memory.config import Settings
from scoped_memory.security import TokenService
from scoped_memory.storage.sqlite import SQLiteMemoryRepository


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scoped-memory-api")
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser("serve", help="Start the HTTP API")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8080)

    backup = commands.add_parser("backup", help="Create a consistent SQLite backup")
    backup.add_argument("--output", type=Path, required=True)

    token = commands.add_parser("issue-token", help="Issue a user-bound access token")
    token.add_argument("--user-id", type=int, required=True)
    token.add_argument("--ttl-seconds", type=int, default=900)
    token.add_argument(
        "--scope",
        action="append",
        choices=("memory:read", "memory:write", "memory:delete"),
        dest="scopes",
    )
    return parser


def main() -> None:
    load_dotenv()
    args = _parser().parse_args()
    command = args.command or "serve"
    if command == "serve":
        uvicorn.run(
            "scoped_memory.api:create_app",
            factory=True,
            host=getattr(args, "host", "0.0.0.0"),
            port=getattr(args, "port", 8080),
            proxy_headers=True,
        )
        return
    if command == "backup":
        database_path = Path(
            os.environ.get(
                "SCOPED_MEMORY_DATABASE", "data/scoped_memory.sqlite3"
            )
        )
        repository = SQLiteMemoryRepository(database_path)
        try:
            print(repository.backup_to(args.output))
        finally:
            repository.close()
        return
    if command == "issue-token":
        settings = Settings.from_env()
        if settings.jwt_secret is None:
            raise SystemExit("SCOPED_MEMORY_JWT_SECRET is required")
        service = TokenService(
            secret=settings.jwt_secret,
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
        )
        print(
            service.issue(
                user_id=args.user_id,
                scopes=tuple(args.scopes or ("memory:read", "memory:write")),
                ttl_seconds=args.ttl_seconds,
            )
        )
        return
    sys.exit(f"unsupported command: {command}")
