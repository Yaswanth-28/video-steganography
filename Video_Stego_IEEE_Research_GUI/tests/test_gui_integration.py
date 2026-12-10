"""Small end-to-end FFV1 and HEVC smoke test (requires FFmpeg + x265)."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark import synthetic_scene
from gui_engine import embed_text, extract_text
from mccaqim.videoio import write_ffv1


@unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg required')
class GuiEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='stego_integration_')
        cls.root = Path(cls.tmp.name)
        cover = synthetic_scene('pan',16,96,96)
        uv = np.full((16,96*96//2),128,np.uint8)
        cls.source = cls.root / 'cover.mkv'
        write_ffv1(str(cls.source),cover,uv,24)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_baseline_legacy_sidecar(self):
        r = embed_text(str(self.source),'Hi','research-key',str(self.root),
                       frames=16,size=96,bpf=20,step=256,
                       interleaver='random',decoder='majority')
        meta = Path(r['metadata'])
        data = json.loads(meta.read_text(encoding='utf-8'))
        data.pop('interleaver')
        data.pop('decoder')
        meta.write_text(json.dumps(data))
        received = extract_text(r['lossless_video'],str(meta),'research-key')
        self.assertTrue(received['crc_ok'])
        self.assertEqual(received['text'],'Hi')

    def test_new_method_lossless_and_compressed(self):
        r = embed_text(str(self.source),'Hi','research-key',str(self.root),
                       frames=16,size=96,bpf=20,step=256,
                       codec='libx265',crf=25,
                       interleaver='frame_diverse',decoder='confidence')
        self.assertTrue(r['lossless_crc_ok'])
        expected = extract_text(r['lossless_video'],r['metadata'],'research-key')
        self.assertTrue(expected['crc_ok'])
        self.assertEqual(expected['text'],'Hi')
        attacked = extract_text(r['compressed_video'],
                                str(Path(r['compressed_video']).with_suffix('.json')),
                                'research-key')
        self.assertIn('crc_ok',attacked)
        self.assertIn('compressed_crc_ok',r)


if __name__ == '__main__':
    unittest.main()
