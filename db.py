"""One place to open the Postgres connection.

Settings come from the environment (standard libpq names), with defaults that
match the local Docker container `sec-pg`:

    PGHOST      localhost      (host.docker.internal from inside a container)
    PGPORT      5432
    PGUSER      postgres
    PGDATABASE  postgres
    PGPASSWORD  required, never defaulted
"""

import os

import pg8000.native


def connect():
    return pg8000.native.Connection(
        user=os.getenv("PGUSER", "postgres"),
        password=os.environ["PGPASSWORD"],
        host=os.getenv("PGHOST", "localhost"),
        port=int(os.getenv("PGPORT", "5432")),
        database=os.getenv("PGDATABASE", "postgres"),
    )
