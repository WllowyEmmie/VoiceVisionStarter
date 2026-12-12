"""Local media storage and SQLite catalog. No network or background capture."""
import hashlib
from pathlib import Path
import sqlite3
from uuid import uuid4

ROOT = Path(__file__).resolve().parent / 'private_data'


def connect():
    ROOT.mkdir(exist_ok=True)
    db = sqlite3.connect(ROOT / 'catalog.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS media (id TEXT PRIMARY KEY, kind TEXT NOT NULL, filename TEXT UNIQUE NOT NULL, created_utc TEXT DEFAULT CURRENT_TIMESTAMP, sha256 TEXT NOT NULL)')
    return db


def save(db, kind, suffix, data):
    ident = uuid4().hex
    path = ROOT / (ident + suffix)
    with path.open('xb') as stream:
        try:
            stream.write(data)
        except BaseException:
            stream.close()
            path.unlink(missing_ok=True)
            raise
    try:
        with db:
            db.execute('INSERT INTO media(id,kind,filename,sha256) VALUES(?,?,?,?)', (ident, kind, path.name, hashlib.sha256(data).hexdigest()))
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return ident


def list_items(db):
    return db.execute('SELECT id, kind, created_utc FROM media ORDER BY created_utc DESC, rowid DESC')


def delete(db, ident):
    row = db.execute('SELECT filename FROM media WHERE id=?', (ident,)).fetchone()
    if not row:
        return False
    with db:
        (ROOT / Path(row[0]).name).unlink(missing_ok=True)
        db.execute('DELETE FROM media WHERE id=?', (ident,))
    return True
