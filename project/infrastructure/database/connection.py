from contextlib import contextmanager
from threading import Lock
from typing import Generator

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from project.config import get_database_url


connection_pool: ConnectionPool | None = None
pool_lock = Lock()     # synchronizes pool initialization and shutdown across threads


def get_connection_pool() -> ConnectionPool:
    global connection_pool

    if connection_pool is None:
        with pool_lock:     # only one thread at a time can initialize the shared pool
            if connection_pool is None:     # recheck: another thread may have initialized the pool while we waited
                pool = ConnectionPool(
                    conninfo=get_database_url(),
                    min_size=1,
                    max_size=10,
                    timeout=30,     # a caller waits up to 30 seconds to obtain a connection from the pool before a timeout exception is raised
                    open=False,     # prevents the pool from opening automatically when the ConnectionPool object is constructed
                    kwargs={"row_factory": dict_row},     # configures connections to return query rows as dictionaries rather than tuples
                )
                pool.open(wait=True)     # starts the connection pool, wait=True waits until the pool has established its minimum required connections before continuing
                connection_pool = pool

    return connection_pool


@contextmanager     # converts a generator into a context manager implementing __enter__() and __exit__()
def get_connection() -> Generator[Connection, None, None]:
    pool = get_connection_pool()

    with pool.connection() as connection:
        yield connection     # temporarily pauses get_connection() and passes the borrowed connection to the caller


def close_connection_pool() -> None:
    global connection_pool

    with pool_lock:
        if connection_pool is not None:
            connection_pool.close()
            connection_pool = None
