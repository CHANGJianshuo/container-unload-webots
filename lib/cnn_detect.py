"""Mask R-CNN carton detector (reuses the parcel_detection project).

The model was trained on real warehouse imagery (SCD, segm AP 90.7) and
transfers directly to Webots renders of CardboardBox — no fine-tuning.
"""
import sys

import numpy as np

WEIGHTS = "/home/chang/parcel_detection/outputs/finetune_mask_rcnn/model_0014999.pth"


class CartonDetector:
    def __init__(self, weights=WEIGHTS, score_thresh=0.5):
        sys.path.insert(0, "/home/chang/parcel_detection")
        from scripts.infer import build_predictor, predict_cartons
        self._predict = predict_cartons
        self.predictor = build_predictor(weights, score_thresh=score_thresh,
                                         device="cuda")
        print("[cnn] Mask R-CNN loaded")

    def detect(self, bgr):
        """BGR image -> list of (mask HxW bool, centroid (u,v), score)."""
        out = []
        for inst in self._predict(self.predictor, bgr):
            m = inst.mask.astype(bool)
            ys, xs = np.where(m)
            if len(xs) < 80:
                continue
            out.append((m, (float(xs.mean()), float(ys.mean())), float(inst.score)))
        return out


def draw(bgr, detections):
    """Overlay masks + scores for the demo video."""
    import cv2
    vis = bgr.copy()
    for i, (m, (u, v), score) in enumerate(detections):
        color = np.array([(0, 200, 0), (200, 120, 0), (0, 120, 220)][i % 3])
        vis[m] = (vis[m] * 0.55 + color * 0.45).astype(np.uint8)
        cv2.putText(vis, f"{score:.2f}", (int(u) - 16, int(v)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(vis, f"Mask R-CNN: {len(detections)} cartons", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return vis
