"""One place to open the Postgres connection.

Settings come from the environment (standard libpq names), with defaults that
match the local Docker container `sec-pg`:

    PGHOST         localhost      (host.docker.internal from inside a container)
    PGPORT         5432
    PGUSER         postgres       (Supabase session pooler: postgres.<project-ref>)
    PGDATABASE     postgres
    PGPASSWORD     required, never defaulted
    PGSSLMODE      disable        disable | require | verify-full
    PGSSLROOTCERT  CA certificate file, needed for verify-full

PGSSLMODE follows libpq: "require" encrypts but does not check who the server
is; "verify-full" also checks the certificate against PGSSLROOTCERT and the
host name, which protects the password from a man-in-the-middle.
"""

import os
import ssl

import pg8000.native


def _ssl_context():
    mode = os.getenv("PGSSLMODE", "disable").strip().lower()
    if mode == "disable":
        return None
    if mode == "require":
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context
    if mode == "verify-full":
        cafile = os.environ.get("PGSSLROOTCERT")
        if not cafile:
            raise RuntimeError("PGSSLMODE=verify-full needs PGSSLROOTCERT (path to the CA certificate)")
        return ssl.create_default_context(cafile=cafile)
    raise RuntimeError(f"Unsupported PGSSLMODE {mode!r}: use disable, require or verify-full")


def connect():
    return pg8000.native.Connection(
        user=os.getenv("PGUSER", "postgres"),
        password=os.environ["PGPASSWORD"],
        host=os.getenv("PGHOST", "localhost"),
        port=int(os.getenv("PGPORT", "5432")),
        database=os.getenv("PGDATABASE", "postgres"),
        ssl_context=_ssl_context(),
    )
