"""Incident-store integration tests; all catalogs and media live in a temporary directory."""
import datetime
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import incident_store as store
import security_store as legacy


class IncidentStoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.private = Path(tmp.name) / 'private_data'
        self.root = self.private / 'incidents'
        for module, root in ((store, self.root), (legacy, self.private)):
            override = patch.object(module, 'ROOT', root)
            override.start()
            self.addCleanup(override.stop)

    def test_workflow(self):
        with_id = store.save('Front 100%_A', b'\x00voice', b'\xffimage', '.PNG')
        other = store.save('Front steps', b'voice2', b'image2', '.jpeg')
        rows = store.search('FRONT')
        self.assertEqual([r[:2] for r in rows], [(other, 'Front steps'), (with_id, 'Front 100%_A')])
        datetime.datetime.fromisoformat(rows[0][2])
        self.assertEqual(store.search('%_'), rows[1:])
        self.assertEqual(store.load(with_id), ('Front 100%_A', b'\x00voice', b'\xffimage'))
        self.assertTrue(store.delete(with_id))
        self.assertFalse(store.delete(with_id))
        with self.assertRaises(KeyError):
            store.load(with_id)
        self.assertEqual(store.search(), rows[:1])
        self.assertFalse(list(self.root.glob(with_id + '.*')))

    def test_optional_analysis_round_trip_and_delete(self):
        vision = {'model': 'detector', 'detections': [{'label': 'car', 'score': 0.95}]}
        voice = {'model': 'asr', 'text': 'Entrée libre'}
        for v in (None, vision):
            for t in (None, voice):
                analysis = {'vision': v, 'voice': t}
                with self.subTest(analysis=analysis):
                    ident = store.save('test', b'a', b'b', '.png', analysis=analysis)
                    self.assertEqual(store.load_analysis(ident), analysis)
                    self.assertEqual(store.load(ident), ('test', b'a', b'b'))
                    self.assertTrue(store.delete(ident))
                    with self.assertRaises(KeyError):
                        store.load_analysis(ident)

    def test_existing_catalog_without_analysis_column(self):
        self.root.mkdir(parents=True)
        ident = uuid4().hex
        db = sqlite3.connect(self.root / 'incidents.sqlite3')
        try:
            db.execute('''CREATE TABLE incidents (id TEXT PRIMARY KEY, title TEXT NOT NULL,
                suffix TEXT NOT NULL, created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)''')
            db.execute('INSERT INTO incidents(id,title,suffix) VALUES(?,?,?)', (ident, 'old', '.jpg'))
            db.commit()
        finally:
            db.close()
        for suffix in ('.wav', '.jpg'):
            (self.root / (ident + suffix)).write_bytes(b'old')
        self.assertEqual(store.load_analysis(ident), {'vision': None, 'voice': None})
        self.assertEqual(store.load(ident), ('old', b'old', b'old'))
        new = store.save('new', b'a', b'b', '.png')
        self.assertEqual(store.load_analysis(new), {'vision': None, 'voice': None})

    def test_unsafe_suffix(self):
        with self.assertRaises(ValueError):
            store.save('test', b'a', b'b', '/../escape')
        self.assertEqual(store.search(), [])

    def test_save_collision_rolls_back_audio_and_row(self):
        self.root.mkdir(parents=True)
        ident = uuid4()
        image = self.root / (ident.hex + '.jpg')
        image.write_bytes(b'original')
        with patch.object(store, 'uuid4', return_value=ident), self.assertRaises(FileExistsError):
            store.save('test', b'voice', b'new', '.jpg', analysis={'vision': None, 'voice': None})
        with self.assertRaises(KeyError):
            store.load_analysis(ident.hex)
        self.assertFalse(image.with_suffix('.wav').exists())
        self.assertEqual(image.read_bytes(), b'original')
        self.assertEqual(store.search(), [])

    def test_delete_failure_restores_audio_and_row(self):
        analysis = {'vision': None, 'voice': {'model': 'asr', 'text': 'hello'}}
        ident = store.save('test', b'one', b'two', '.png', analysis=analysis)
        unlink = Path.unlink

        def fail_image(path):
            if path.suffix == '.png':
                raise PermissionError('image in use')
            unlink(path)

        with patch.object(Path, 'unlink', fail_image), self.assertRaises(PermissionError):
            store.delete(ident)
        self.assertEqual(store.load(ident), ('test', b'one', b'two'))
        self.assertEqual(store.load_analysis(ident), analysis)

    def test_legacy_records_untouched(self):
        db = legacy.connect()
        self.addCleanup(db.close)
        ident = legacy.save(db, 'voice', '.wav', b'old')
        rows = list(legacy.list_items(db))
        self.assertEqual(store.search(), [])
        self.assertFalse(store.delete(ident))
        store.delete(store.save('new', b'a', b'b', '.jpg'))
        self.assertEqual(list(legacy.list_items(db)), rows)
        self.assertEqual((self.private / (ident + '.wav')).read_bytes(), b'old')


if __name__ == '__main__':
    unittest.main()
