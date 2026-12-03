"""Gallery integration checks; no Torch, model weights or GPU required."""
from html.parser import HTMLParser
import json
from pathlib import Path
import tempfile
import unittest

import outage_candidates as candidate


class Options(HTMLParser):
    def __init__(self, document):
        super().__init__()
        self.options = []
        self.feed(document)

    def handle_starttag(self, tag, attrs):
        if tag == 'option':
            self.options.append(dict(attrs))


class OutageGalleryTest(unittest.TestCase):
    def test_existing_predictions_get_interactive_links_without_rerendering(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            folder = output / 'dataset & name' / 'scene #1'
            folder.mkdir(parents=True)
            (folder / 'run.json').write_text(json.dumps({'dataset': 'dataset & name', 'scene': '<room>'}))
            assets = ['final.ply', 'preview.mp4', 'preview.jpg', 'view-0.jpg', 'view-1.jpg', 'view-2.jpg']
            for name in assets:
                (folder / name).write_bytes(b'existing predictions')
            candidate.gallery(output)
            document = (output / 'index.html').read_text()
            self.assertIn('&lt;room&gt;', document)
            self.assertNotIn('<room>', document)
            option = Options(document).options[1]
            self.assertEqual(option['value'], 'dataset%20%26%20name/scene%20%231')
            self.assertEqual(option['data-dataset'], 'dataset & name')
            for name in ['cloud', 'video', 'preview', 'views']:
                self.assertEqual(option[f'data-{name}'], 'true')
            self.assertEqual((output / 'outage_viewer.js').read_bytes(), (candidate.HERE / 'outage_viewer.js').read_bytes())
            for name in assets:
                self.assertEqual((folder / name).read_bytes(), b'existing predictions')

    def test_incomplete_and_failed_scenes_remain_reviewable(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            folder = output / 'dataset' / 'incomplete'
            folder.mkdir(parents=True)
            (folder / 'run.json').write_text(json.dumps({'dataset': 'dataset', 'scene': 'incomplete'}))
            (folder / 'error.json').write_text(json.dumps({'error': 'Missing <input>'}))
            candidate.gallery(output)
            document = (output / 'index.html').read_text()
            option = Options(document).options[1]
            for name in ['cloud', 'video', 'preview', 'views']:
                self.assertEqual(option[f'data-{name}'], 'false')
            self.assertIn('Unavailable or failed (1)', document)
            self.assertIn('Missing &lt;input&gt;', document)

    def test_empty_output_still_has_viewer_and_navigation(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            candidate.gallery(output)
            document = (output / 'index.html').read_text()
            self.assertEqual(len(Options(document).options), 1)  # All datasets.
            self.assertIn('id="scene"', document)
            self.assertNotIn('__SCENE_OPTIONS__', document)
            self.assertNotIn('__ERRORS__', document)


if __name__ == '__main__':
    unittest.main()
