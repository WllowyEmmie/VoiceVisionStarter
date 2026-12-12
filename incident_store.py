"""Local incident catalog. The separate database and media directory do not use legacy records."""
from contextlib import ExitStack, closing, contextmanager
import json
from pathlib import Path
import sqlite3
from uuid import uuid4
from analysis_types import IncidentAnalysis

ROOT = Path(__file__).resolve().parent / 'private_data' / 'incidents'
_SUFFIXES = {'.png', '.jpg', '.jpeg'}


@contextmanager
def _transaction():
    """Hold the store lock through file I/O, commit, and any compensating actions."""
    ROOT.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(ROOT / 'incidents.sqlite3')) as db:
        db.execute('BEGIN IMMEDIATE')
        with ExitStack() as undo:
            db.execute('''CREATE TABLE IF NOT EXISTS incidents (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, suffix TEXT NOT NULL,
                created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, analysis TEXT)''')
            if not any(col[1] == 'analysis' for col in db.execute('PRAGMA table_info(incidents)')):
                db.execute('ALTER TABLE incidents ADD COLUMN analysis TEXT')
            yield db, undo
            db.commit()
            undo.pop_all()
        # Closing the connection rolls back any uncommitted SQL.


def _paths(ident, suffix):
    if len(ident) != 32 or any(ch not in '0123456789abcdef' for ch in ident) or suffix not in _SUFFIXES:
        raise ValueError('Invalid incident media path')
    return ROOT / (ident + '.wav'), ROOT / (ident + suffix)


def _encode_analysis(analysis):
    if analysis is None:
        return None
    if not isinstance(analysis, dict) or set(analysis) != {'vision', 'voice'}:
        raise ValueError('Analysis must contain vision and voice')
    for name, field, kind in (('vision', 'detections', list), ('voice', 'text', str)):
        part = analysis[name]
        if part is not None and not (isinstance(part, dict) and isinstance(part.get('model'), str)
                                     and isinstance(part.get(field), kind)):
            raise ValueError(f'Invalid {name} analysis')
    return json.dumps(analysis, allow_nan=False)


def save(title: str, audio: bytes, image: bytes, suffix: str, *, analysis=None) -> str:
    """Save a titled WAV and image pair with optional analysis. Return its new ID."""
    ident = uuid4().hex
    suffix = suffix.lower()
    paths = _paths(ident, suffix)
    metadata = _encode_analysis(analysis)
    with _transaction() as (db, undo):
        db.execute('INSERT INTO incidents(id,title,suffix,analysis) VALUES(?,?,?,?)',
                   (ident, title, suffix, metadata))
        for path, data in zip(paths, (audio, image)):
            with path.open('xb') as stream:
                undo.callback(path.unlink)
                stream.write(data)
    return ident


def search(query: str = '') -> list[tuple[str, str, str]]:
    """Return (ID, title, UTC timestamp) newest first, matching a literal title substring (ASCII case-insensitive)."""
    with _transaction() as (db, _):
        return db.execute('''SELECT id,title,created_utc FROM incidents
            WHERE instr(lower(title), lower(?)) > 0
            ORDER BY created_utc DESC, rowid DESC''', (query,)).fetchall()


def load(id: str) -> tuple[str, bytes, bytes]:
    """Return (title, WAV bytes, image bytes); raise KeyError for an unknown ID."""
    with _transaction() as (db, _):
        row = db.execute('SELECT title,suffix FROM incidents WHERE id=?', (id,)).fetchone()
        if row is None:
            raise KeyError(id)
        audio, image = _paths(id, row[1])
        return row[0], audio.read_bytes(), image.read_bytes()


def load_analysis(id: str) -> IncidentAnalysis:
    """Return stored vision and voice analysis; raise KeyError for an unknown ID."""
    with _transaction() as (db, _):
        row = db.execute('SELECT analysis FROM incidents WHERE id=?', (id,)).fetchone()
        if row is None:
            raise KeyError(id)
        return json.loads(row[0]) if row[0] is not None else {'vision': None, 'voice': None}


def delete(id: str) -> bool:
    """Remove the record and both media files; return False if the ID is unknown."""
    with _transaction() as (db, undo):
        row = db.execute('SELECT suffix FROM incidents WHERE id=?', (id,)).fetchone()
        if row is None:
            return False
        db.execute('DELETE FROM incidents WHERE id=?', (id,))
        for path in _paths(id, row[0]):
            # Keep a rollback copy until SQLite commits, without leaving temp files.
            data = path.read_bytes()
            path.unlink()
            undo.callback(path.write_bytes, data)
    return True
