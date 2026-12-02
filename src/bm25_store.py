import re
import sqlite3
from pathlib import Path

from src.config import config
from src.schemas import Chunk


class BM25Store:
    """Manage the medical textbook BM25 index using SQLite FTS5."""

    def __init__(self, db_path: Path = config.BM25_DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Streamlit can run reruns on different threads; the connection is
        # serialised by the UI service, so allow cross-thread access.
        self.connection = sqlite3.connect(
            self.db_path, check_same_thread=False
        )
        self.connection.row_factory = sqlite3.Row

        self._create_tables()

    def _create_tables(self) -> None:
        """Create the chunk storage table and FTS5 index."""

        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL
            )
        """)

        self.connection.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
            USING fts5(
                id UNINDEXED,
                text,
                tokenize='unicode61'
            )
        """)

        self.connection.commit()

    
    def _prepare_query(self, query: str) -> str:
        """Convert natural-language input into a safe FTS5 query."""

        terms = re.findall(r"\w+", query.lower())

        if not terms:
            return ""

        # Quote each term to avoid FTS5 syntax interpretation.
        return " OR ".join(f'"{term}"' for term in terms)

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Add chunks to SQLite without inserting duplicate IDs."""

        if not chunks:
            return

        with self.connection:
            for chunk in chunks:
                cursor = self.connection.execute(
                    """
                    INSERT OR IGNORE INTO chunks
                    (id, source, chunk_index, text)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        chunk.id,
                        chunk.source,
                        chunk.chunk_index,
                        chunk.text,
                    ),
                )

                if cursor.rowcount == 1:
                    self.connection.execute(
                        """
                        INSERT INTO chunks_fts (id, text)
                        VALUES (?, ?)
                        """,
                        (chunk.id, chunk.text),
                    )

        print(f"Processed {len(chunks)} chunks.")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Retrieve relevant chunks using SQLite FTS5 BM25."""

        fts_query = self._prepare_query(query)

        if not fts_query:
            return []

        sql = """
            SELECT
                chunks.id,
                chunks.source,
                chunks.chunk_index,
                chunks.text,
                bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks ON chunks.id = chunks_fts.id
            WHERE chunks_fts MATCH ?
            ORDER BY score ASC
            LIMIT ?
        """

        rows = self.connection.execute(
            sql,
            (fts_query, top_k),
        ).fetchall()

        return [dict(row) for row in rows]

    def get_count(self) -> int:
        """Return the number of indexed chunks."""

        row = self.connection.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()

        return row[0]

    def close(self) -> None:
        """Close the SQLite connection."""

        self.connection.close()
