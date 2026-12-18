
from sqlalchemy import create_engine, event, text
from pgvector.psycopg import register_vector

DATABASE_URL = (
    "postgresql+psycopg://raguser:ragpassword@localhost:5432/ragdb"
)

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)


@event.listens_for(engine, "connect")
def register_vector_type(connection, connection_record):
    register_vector(connection)


def test_connection():
    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1"))
        return result.scalar()
