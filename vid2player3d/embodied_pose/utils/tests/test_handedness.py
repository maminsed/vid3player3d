"""Metadata preservation without simulation, detection, or motion rewrites."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np

from embodied_pose.utils.handedness import (
    attach_metadata, compact_record, merge_metadata, sequence_record, hand_selection,
)


def library(*names):
    return SimpleNamespace(_motion_seq_names=list(names), num_motions=lambda: len(names))


class HandednessTests(unittest.TestCase):
    def test_sidecar_embedded_and_legacy_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = root/'match_vs._other-scene000'; (clip/'handedness').mkdir(parents=True)
            report = clip/'handedness/handedness.json'
            report.write_text(json.dumps(dict(sequence='0-'+clip.name, handedness='left',
                                             reason='accepted', agreement=.9, events=['large data'])))
            source = library('0-'+clip.name)
            records = attach_metadata(source, clip/'mlib_part_0.pth', root)
            self.assertEqual(records[0]['handedness'], 'left')
            self.assertNotIn('events', records[0])
            target = library('0-'+clip.name)
            target._motion_handedness = copy.deepcopy(records)
            # Embedded metadata works even when no source report is available.
            report.unlink()
            self.assertEqual(attach_metadata(target), records)
            legacy = library('unlabelled')
            merged = merge_metadata([target, legacy])
            self.assertEqual([r['handedness'] for r in merged], ['left', 'unknown'])
            self.assertEqual(merged[1]['status'], 'missing')
            merged[0]['handedness'] = 'right'
            self.assertEqual(target._motion_handedness[0]['handedness'], 'left')

    def test_external_root_and_retarget_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'clip/handedness').mkdir(parents=True)
            (root/'clip/handedness/handedness.json').write_text(json.dumps(dict(sequence='0-clip', handedness='unknown')))
            records = attach_metadata(library('0-clip'), root/'other/mlib_part_0.pth', root)
            self.assertEqual(records[0]['status'], 'detected')
            out = root/'retarget'; out.mkdir()
            (out/'handedness.json').write_text(json.dumps(dict(sequences={'clip': records[0]})))
            self.assertEqual(attach_metadata(library('0-clip'), out/'mlib_part_0.pth'), records)
            with self.assertRaises(ValueError):
                attach_metadata(library('different'), root/'clip/mlib_part_0.pth')
            invalid = library('clip'); invalid._motion_handedness = []
            with self.assertRaises(ValueError):
                attach_metadata(invalid)

    def test_selections_and_overrides(self):
        self.assertEqual(hand_selection(['right', 'unknown']), {'right', 'unknown'})
        self.assertEqual(hand_selection('left'), {'left'})
        self.assertIsNone(hand_selection(None))
        for invalid in ([], ['lef'], 'right,unknown'):
            with self.assertRaises(ValueError):
                hand_selection(invalid)
        record = sequence_record(dict(handedness_metadata=compact_record(dict(handedness='left'))), 'right')
        self.assertEqual((record['handedness'], record['status']), ('right', 'overridden'))

    def test_export_to_converter_to_vae_combinations(self):
        from vid2player.motion_vae import convert_export_dataset as converter
        from vid2player.motion_vae.dataset import Video3DPoseDataset
        from vid2player.motion_vae.tests.options import motion_options
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sequences = {}
            for i, hand in enumerate(('left', 'right', 'unknown', None)):
                data = dict(pose_aa=np.zeros((16, 72)), trans_orig=np.zeros((16, 3)), fps=30)
                if hand is not None:
                    data['handedness_metadata'] = compact_record(dict(handedness=hand, reason='test', agreement=.9))
                sequences['clip'+str(i)] = data
            joblib.dump(sequences, root/'motion.pk')
            (root/'input.yaml').write_text('- file: motion.pk\n')
            def fk(**kwargs):
                n = len(kwargs['pose_aa'])
                return np.zeros((n, 72)), np.zeros((n, 24, 3)), np.tile(np.eye(3), (n, 24, 1, 1))
            argv = ['convert', '--input-yaml', str(root/'input.yaml'), '--out-dir', str(root/'dataset')]
            with patch('sys.argv', argv), patch.object(converter, 'compute_joint_arrays', side_effect=fk):
                converter.main()
            manifest = json.loads((root/'dataset/manifest.json').read_text())
            records = [v['sequences']['fg'][0] for v in manifest]
            self.assertEqual([r['handness'] for r in records], ['left', 'right', 'unknown', 'unknown'])
            self.assertEqual(records[-1]['handedness_metadata']['status'], 'missing')
            self.assertEqual(records[-2]['handedness_metadata']['status'], 'detected')
            for selection, expected in ((None, 4), (['right', 'unknown'], 3), (['left'], 1), ('right', 1)):
                opt = motion_options(); opt.dataset_dir = str(root/'dataset'); opt.player_handness = selection
                dataset = Video3DPoseDataset(opt)
                self.assertEqual(len(dataset.sequences), expected)
                self.assertEqual(dataset.joint_pos_arr.shape, (64, 72))
            # Legacy manifests have no label at all.
            for video in manifest:
                seq = video['sequences']['fg'][0]
                seq.pop('handness'); seq.pop('handedness_metadata')
            (root/'dataset/manifest.json').write_text(json.dumps(manifest))
            opt.player_handness = ['unknown']
            self.assertEqual(len(Video3DPoseDataset(opt).sequences), 4)
            override_argv = argv.copy()
            override_argv[override_argv.index('--out-dir') + 1] = str(root/'override')
            override_argv += ['--handness', 'left']
            with patch('sys.argv', override_argv), patch.object(converter, 'compute_joint_arrays', side_effect=fk):
                converter.main()
            overridden = json.loads((root/'override/manifest.json').read_text())
            for video in overridden:
                seq = video['sequences']['fg'][0]
                self.assertEqual(seq['handness'], 'left')
                self.assertEqual(seq['handedness_metadata']['status'], 'overridden')
