from __future__ import annotations

import unittest

from backend.merge import drop_contained_fragments, is_cut, stitch_fragments


class MergeTests(unittest.TestCase):
    def test_long_duct_across_three_tiles_is_one(self):
        parts = [((0, 100, 640, 130), 0.8), ((480, 101, 1120, 131), 0.9), ((960, 100, 1400, 130), 0.7)]
        self.assertEqual(stitch_fragments(parts), [((0, 100, 1400, 131), 0.9)])

    def test_parallel_ducts_stay_separate(self):
        parts = [((0, 100, 640, 130), 0.8), ((480, 200, 1120, 230), 0.9)]
        self.assertEqual(len(stitch_fragments(parts)), 2)

    def test_crossing_ducts_stay_separate(self):
        parts = [((0, 300, 640, 330), 0.8), ((300, 0, 330, 640), 0.9)]
        self.assertEqual(len(stitch_fragments(parts)), 2)

    def test_image_edge_is_not_a_cut(self):
        self.assertFalse(is_cut((0, 10, 50, 40), (0, 0, 640, 640), 1600, 1400))
        self.assertTrue(is_cut((600, 10, 640, 40), (0, 0, 640, 640), 1600, 1400))

    def test_non_overlapping_aligned_ducts_stay_separate(self):
        parts = [((0, 100, 400, 130), 0.8), ((500, 100, 900, 130), 0.85)]
        self.assertEqual(len(stitch_fragments(parts)), 2)

    def test_zero_size_box_does_not_raise(self):
        parts = [((100, 100, 100, 130), 0.5), ((100, 100, 200, 130), 0.8)]
        self.assertEqual(len(stitch_fragments(parts)), 2)

    def test_drop_contained_stitched_fragment(self):
        stitched = [((200, 102, 500, 128), 0.75), ((900, 100, 1200, 130), 0.85)]
        direct = [(0, 100, 800, 130)]
        kept = drop_contained_fragments(stitched, direct, contain=0.7)
        self.assertEqual(kept, [((900, 100, 1200, 130), 0.85)])

    def test_drop_contained_ignores_similar_or_slightly_overlapping_boxes(self):
        stitched = [((0, 100, 400, 130), 0.8)]
        direct = [(300, 100, 750, 130)]
        kept = drop_contained_fragments(stitched, direct, contain=0.7)
        self.assertEqual(kept, stitched)


if __name__ == "__main__":
    unittest.main()
