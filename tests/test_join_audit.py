"""Review carried history using only data available before each cut."""

import unittest
from pathlib import Path
from unittest.mock import patch

from shortcast.audit import _join, audit_joins


def tracks(visible=((0, 150),), texture=(), missing=()):
    return {"hero": dict(visible=visible, source_texture=texture, insufficient_texture=missing)}


class JoinTests(unittest.TestCase):
    def test_crops_spanning_events_and_skips_future_and_unrelated_actor(self):
        data = tracks(texture=[[24, 76], [79, 95], [125, 127]])
        flags = [
            dict(actor="hero", reason="missing", start=74, end=77),
            dict(actor="hero", reason="missing", start=81, end=150),
            dict(actor="other", reason="missing", start=71, end=84),
        ]
        r = _join(76, 81, data, flags)["actors"]["hero"]
        self.assertTrue(r["review"])
        self.assertEqual(r["source_texture"], [[79, 81]])
        self.assertEqual(r["placement"], [dict(span=[76, 77], reason="missing")])

    def test_one_frame_is_enough(self):
        r = _join(80, 81, tracks(texture=[[80, 81]]), [])
        self.assertTrue(r["actors"]["hero"]["review"])
        self.assertEqual(r["history"], [80, 81])

    def test_no_track_or_missing_evidence_unknown(self):
        for data in [tracks(visible=[]), tracks(missing=[[76, 77]])]:
            self.assertIsNone(_join(76, 81, data, [])["actors"]["hero"]["review"])
        self.assertFalse(_join(76, 81, tracks(missing=[[81, 90]]), [])["actors"]["hero"]["review"])

    def test_early_entry_label_does_not_depend_on_future_frames(self):
        f = dict(actor="hero", start=73, end=95)
        a, b = [
            _join(76, 81, tracks(visible=[]), [dict(f, reason=k)])
            for k in ("unexpected", "early_entry")
        ]
        self.assertTrue(a["actors"]["hero"]["review"])
        self.assertEqual(a, b)


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.manifest = dict(
            width=640,
            height=352,
            frames=225,
            windows=[
                dict(start=0, overlap=0),
                dict(start=76, overlap=5),
                dict(start=156, overlap=1),
            ],
        )

        def stub(name, value):
            p = patch("shortcast." + name, return_value=value)
            self.addCleanup(p.stop)
            return p.start()

        stub("pipeline.inspect_job", self.manifest)
        stub("graph.build_graph", {})
        self.probe = stub("audit.probe", (640, 352, 15, 81))
        self.verified = stub("audit.check_clip", None)
        self.scan = stub("audit.scan", tracks())
        self.colors = stub("audit.review_clip", dict(flags=[], warnings=[]))
        stub("audit.digest", "verified")
        self.job = Path("job")
        self.video = Path("earlier.mp4")

    def test_prefix_checks_only_reached_cuts(self):
        result = audit_joins(self.job, self.video)
        self.assertEqual([j["cut"] for j in result["joins"]], [81])
        self.verified.assert_called_once_with(self.video, 81, 640, 352)
        self.assertEqual(self.scan.call_args.kwargs["video"], self.video)
        self.assertEqual(self.colors.call_args.args[-1]["frames"], 81)
        self.assertEqual(self.manifest["frames"], 225)

    def test_rejects_incomplete_or_padded_prefix(self):
        for n in (80, 82, 156, 225, 229):
            self.probe.return_value = (640, 352, 15, n)
            with self.assertRaisesRegex(ValueError, "prefix"):
                audit_joins(self.job, self.video)
        self.scan.assert_not_called()

    def test_full_video_does_not_require_prefix(self):
        result = audit_joins(self.job)
        self.assertEqual([j["history"] for j in result["joins"]], [[76, 81], [156, 157]])
        self.verified.assert_called_once_with(self.job / "result.mp4", 225, 640, 352)

    def test_trimmed_decoder_history_cannot_be_recovered_from_export(self):
        self.manifest["windows"] = [
            dict(start=0, length=81, overlap=0),
            dict(start=76, length=9, overlap=5),
            dict(start=80, length=81, overlap=5),
        ]
        self.manifest["frames"] = 161
        with self.assertRaisesRegex(ValueError, "discarded decoder"):
            audit_joins(self.job)
        self.scan.assert_not_called()
        self.assertEqual(audit_joins(self.job, self.video)["joins"][0]["cut"], 81)

    def test_skips_no_history_control(self):
        self.manifest["carry_history"] = False
        with self.assertRaisesRegex(ValueError, "No carried"):
            audit_joins(self.job)
        self.scan.assert_not_called()
