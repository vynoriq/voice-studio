"""python -m unittest discover -s tests   (no GPU, no models, no network)"""
import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

TMP = tempfile.mkdtemp(prefix='voicestudio-test-')
os.environ['VOICESTUDIO_HOME'] = TMP

from voicestudio import store, text, translate, voices  # noqa: E402


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


class TextTests(unittest.TestCase):
    def test_split_joins_short_and_cuts_long(self):
        s = text.split_sentences('Hello there. Ok. ' + 'word, ' * 80 + 'end.')
        self.assertEqual(s[0], 'Hello there. Ok.')
        self.assertTrue(all(len(x) <= 280 for x in s))
        self.assertEqual(text.split_sentences('पहली बात यहाँ है। दूसरी बात यहाँ पर है।'), ['पहली बात यहाँ है।', 'दूसरी बात यहाँ पर है।'])

    def test_sentences_from_chunks(self):
        chunks = [{'s': 0, 'e': 4, 'text': 'First part of'}, {'s': 4, 'e': 6, 'text': 'a sentence. Next one.'}]
        got = text.sentences_from_chunks(chunks)
        self.assertEqual([g['text'] for g in got], ['First part of a sentence.', 'Next one.'])
        self.assertEqual(got[0]['s'], 0)
        self.assertGreater(got[1]['s'], 4)

    def test_place_lines_never_overlaps(self):
        sents = [{'s': 0, 'e': 2}, {'s': 2.2, 'e': 4}, {'s': 4.1, 'e': 6}]
        plan = text.place_lines(sents, [3.0, None, 1.0])
        self.assertEqual([p['i'] for p in plan], [0, 2])
        self.assertEqual(plan[0]['start'], 0)
        self.assertGreaterEqual(plan[1]['start'], 3.0 + 0.45)


class TranslateTests(unittest.TestCase):
    cfg = {'translator': 'ollama', 'translator_url': 'http://x', 'translator_model': 'm'}

    def test_keeps_count_and_falls_back(self):
        answers = iter([{'message': {'content': '{"lines": ["only one"]}'}}] * 2 +
                       [{'message': {'content': 'uno'}}, {'message': {'content': 'dos'}}])
        out = translate.translate_lines(self.cfg, ['one', 'two'], 'es', post=lambda *a, **k: next(answers))
        self.assertEqual(out, ['uno', 'dos'])

    def test_batch_json(self):
        post = lambda url, p, key='', timeout=0: {'message': {'content': '<think>x</think>{"lines": ["a", "b"]}'}}
        self.assertEqual(translate.translate_lines(self.cfg, ['1', '2'], 'fr', post=post), ['a', 'b'])

    def test_off(self):
        with self.assertRaises(RuntimeError):
            translate.ask({**self.cfg, 'translator': 'off'}, 'x')


class StoreTests(unittest.TestCase):
    def test_key_is_not_shown(self):
        store.save_settings({'translator_key': 'sk-test', 'steps': '12', 'evil': 1})
        self.assertEqual(store.settings()['steps'], 12)
        self.assertEqual(store.public_settings()['translator_key'], '__keep__')
        store.save_settings({'translator_key': '__keep__'})
        self.assertEqual(store.settings()['translator_key'], 'sk-test')
        store.save_settings({'translator_key': ''})

    def test_outputs_delete_stays_inside(self):
        (store.home() / 'outputs' / 'a.mp3').write_bytes(b'x')
        store.add_output({'id': 'a', 'files': ['a.mp3', '../settings.json']})
        store.delete_output('a')
        self.assertFalse((store.home() / 'outputs' / 'a.mp3').exists())
        self.assertEqual(store.outputs(), [])


class VoiceTests(unittest.TestCase):
    def test_clone_needs_consent(self):
        with self.assertRaises(ValueError):
            voices.add_clone('Me', store.home() / 'x.wav', consent=False)

    def test_design_voice(self):
        v = voices.add_design('Narrator', 'A deep calm adult narrator voice')
        job = voices.tts_job(v['id'])
        self.assertIn('design', job)
        self.assertFalse(v['id'] in [x['id'] for x in voices.list_voices() if x['ready']])
        voices.delete(v['id'])
        with self.assertRaises(ValueError):
            voices.get(v['id'])

    def test_bad_id(self):
        with self.assertRaises(ValueError):
            voices.get('../../etc')


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from http.server import ThreadingHTTPServer
        from voicestudio.server import Handler
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.base = f'http://127.0.0.1:{cls.httpd.server_address[1]}'
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def post(self, path, body, header=True):
        h = {'Content-Type': 'application/json', **({'X-VoiceStudio': '1'} if header else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers=h)) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b'{}')

    def test_needs_header(self):
        self.assertEqual(self.post('/api/voices/design', {'name': 'x', 'description': 'yyyyyyyyyyyy'}, header=False)[0], 403)

    def test_status_and_errors(self):
        with urllib.request.urlopen(self.base + '/api/status') as r:
            s = json.loads(r.read())
        self.assertIn('languages', s)
        self.assertEqual(self.post('/api/speak', {'text': 'hi there', 'voice': 'nope'})[0], 400)
        self.assertEqual(self.post('/api/dub', {'upload': '../x'})[0], 400)


if __name__ == '__main__':
    unittest.main()
