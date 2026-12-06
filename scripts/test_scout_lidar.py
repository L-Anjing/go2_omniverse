#!/usr/bin/env python3
"""Regression checks for the Isaac 4.5 RTX scan timestamp boundary."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.scout_lidar import world_scan


class WorldScanTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[1., 2., 3.], [4., 5., 6.]], dtype=np.float32)

    def test_corrupt_rtx_timestamps_do_not_replace_render_acquisition_time(self):
        scan = dict(data=self.xyz, timestamp=np.array(
            [14157628379741420000, np.iinfo(np.uint64).max], dtype=np.uint64))
        result = world_scan(scan, -1., .32, render_time=.22)
        self.assertEqual(result['time'], .22)
        self.assertEqual(result['frame_id'], 'odom')
        np.testing.assert_array_equal(result['data'], self.xyz)
        self.xyz[:] = 0
        self.assertEqual(result['data'][0, 0], 1.)

    def test_timestamp_buffer_is_not_required(self):
        result = world_scan(dict(data=self.xyz), -1., .32, render_time=.22)
        self.assertEqual(result['time'], .22)
        self.assertEqual(result['data'].dtype, np.float32)

    def test_repeated_and_zero_time_scans_are_not_republished(self):
        for acquisition in (0., .12, .22):
            with self.subTest(acquisition=acquisition):
                self.assertIsNone(world_scan(dict(data=self.xyz), .22, .42,
                                             render_time=acquisition))

    def test_invalid_render_time_fails_instead_of_using_physics_time(self):
        for acquisition in (None, float('nan'), float('inf'), -.1, .5):
            with self.subTest(acquisition=acquisition):
                with self.assertRaises(ValueError):
                    world_scan(dict(data=self.xyz), -1., .32,
                               render_time=acquisition)

    def test_empty_scans_during_startup(self):
        for scan in (None, {}, dict(data=np.empty((0, 3)))):
            self.assertIsNone(world_scan(scan, -1., .32, render_time=None))

    def test_reset_allows_new_epoch_acquisition_time(self):
        result = world_scan(dict(data=self.xyz), -1., .32, render_time=.22)
        self.assertEqual(result['time'], .22)

    def test_structured_xyz_and_invalid_shape(self):
        xyz = np.array([(1., 2., 3.)], dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
        result = world_scan(dict(data=xyz), -1., .32, render_time=.22)
        np.testing.assert_array_equal(result['data'], [[1., 2., 3.]])
        with self.assertRaises(ValueError):
            world_scan(dict(data=np.ones((2, 4))), -1., .32, render_time=.22)


if __name__ == '__main__':
    unittest.main()
