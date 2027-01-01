"""CPU regression tests for exact semantic voxel-count accumulation."""
import importlib.util
from pathlib import Path
import unittest
import torch

_spec = importlib.util.spec_from_file_location(
    "ssc_metric", Path(__file__).resolve().parents[1] / "ssc_pl/evaluation/ssc_metric.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SSCMetrics = _mod.SSCMetrics


def update(metric, pred, truth):
    pred = torch.as_tensor(pred, dtype=torch.int64).reshape(1, -1)
    truth = torch.as_tensor(truth, dtype=torch.int64).reshape(1, -1)
    logits = torch.nn.functional.one_hot(pred, metric.num_classes).movedim(-1, 1)
    metric.update({"ssc_logits": logits}, {"target": truth})


class TestExactCounts(unittest.TestCase):
    def test_large_stream_is_partition_invariant(self):
        # Float32 cannot represent successive integer counts above 2**24.
        # Reuse the same reasonably sized CPU tensor to reach this precisely.
        large = 2**20
        metrics = [SSCMetrics(2), SSCMetrics(2)]
        pred = torch.ones(large, dtype=torch.int64)
        for metric in metrics:
            for _ in range(16):
                update(metric, pred, pred)
        update(metrics[0], [1], [1])
        update(metrics[0], [1], [1])
        update(metrics[1], [1, 1], [1, 1])
        expected = 16 * large + 2
        for m in metrics:
            self.assertEqual(m.tp_sc.item(), expected)
            self.assertEqual(m.tps_ssc[1].item(), expected)
            self.assertEqual(m.fps_ssc[1].item(), 0)
            self.assertEqual(m.fns_ssc[1].item(), 0)
        self.assertEqual(metrics[0].tps_ssc.tolist(), metrics[1].tps_ssc.tolist())

    def test_all_semantic_counter_dtypes(self):
        m = SSCMetrics(3)
        for state in (m.tps_ssc, m.fps_ssc, m.fns_ssc):
            self.assertEqual(state.dtype, torch.int64)
        pred = torch.tensor([[0, 2, 1]])
        truth = torch.tensor([[1, 2, 0]])
        for count in m._calculate_ssc_scores(pred, truth):
            self.assertEqual(count.dtype, torch.int64)

    def test_all_class_counts_and_metrics(self):
        # Include empty voxels, confusion between occupied classes, and ignore.
        preds = [0, 1, 2, 1, 0, 2, 2, 1]
        truth = [0, 2, 2, 1, 1, 0, 255, 0]
        reference = [[0, 0, 0] for _ in range(3)]
        occupancy = [0, 0, 0]
        for p, t in zip(preds, truth):
            if t == 255:
                continue
            occupancy[0] += int(p > 0 and t > 0)
            occupancy[1] += int(p > 0 and t == 0)
            occupancy[2] += int(p == 0 and t > 0)
            for c in range(3):
                reference[c][0] += int(p == c and t == c)
                reference[c][1] += int(p == c and t != c)
                reference[c][2] += int(p != c and t == c)
        for chunk in [1, 3, len(truth)]:
            m = SSCMetrics(3)
            for i in range(0, len(truth), chunk):
                update(m, preds[i:i+chunk], truth[i:i+chunk])
            self.assertEqual([m.tp_sc.item(), m.fp_sc.item(), m.fn_sc.item()], occupancy)
            for j, state in enumerate((m.tps_ssc, m.fps_ssc, m.fns_ssc)):
                self.assertEqual(state.tolist(), [counts[j] for counts in reference])
            tp, fp, fn = occupancy
            out = m.compute()
            self.assertAlmostEqual(out["IoU"].item(), tp/(tp+fp+fn), places=6)
            ious = [tp/(tp+fp+fn+1e-6) for tp, fp, fn in reference]
            for value, expected in zip(out["iou_per_class"].tolist(), ious):
                self.assertAlmostEqual(value, expected, places=6)
            self.assertAlmostEqual(out["mIoU"].item(), sum(ious[1:])/2, places=6)
            m.reset()
            self.assertEqual(m.tps_ssc.tolist(), [0, 0, 0])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
