"""Small, camera-only geometry baseline for separated items on a level table."""

import cv2
import numpy as np


def tabletop(rgb, depth, camera):
    # Project RGB-D to the already calibrated robot frame. Group in the table plane,
    # so items that overlap in the image can still become separate proposals.
    d = np.asarray(depth).squeeze()
    k, t = camera["K"], camera["T_frame_cam"]
    v, u = np.indices(d.shape)
    xyz = np.stack(((u - k[0, 2]) / k[0, 0] * d, (v - k[1, 2]) / k[1, 1] * d, d), -1)
    cloud = xyz @ t[:3, :3].T + t[:3, 3]
    x, y, z = cloud.transpose(2, 0, 1)
    mask = (x > 0.15) & (x < 0.92) & (np.abs(y) < 0.50) & (z > 0.009) & (z < 0.22)
    cells = np.zeros((600, 600), np.uint8)
    rows = np.rint(500 * x[mask]).astype(int)
    cols = 300 + np.rint(500 * y[mask]).astype(int)
    cells[rows, cols] = 1
    count, labels, _stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(cells, np.ones((5, 5), np.uint8))
    )
    objects = []
    points, us, vs = cloud[mask], u[mask], v[mask]
    clusters = labels[rows, cols]
    for idx in range(1, count):
        sel = clusters == idx
        if sel.sum() < 90:
            continue
        p, px, py = points[sel], us[sel], vs[sel]
        cap = p[p[:, 2] > np.quantile(p[:, 2], 0.94) - 0.014]
        lo, hi = np.quantile(cap, [0.01, 0.99], axis=0)
        size = np.quantile(p, 0.99, axis=0) - np.quantile(p, 0.01, axis=0)
        obj = {
            "x": float((hi[0] + lo[0]) / 2),
            "y": float((lo[1] + hi[1]) / 2),
            "top": float(hi[2]),
            "dx": float(size[0]),
            "dy": float(size[1]),
        }
        objects.append(
            {
                **{k: round(v, 4) for k, v in obj.items()},
                "box": list(map(int, (px.min(), py.min(), px.max() + 1, py.max() + 1))),
            }
        )
    objects.sort(key=lambda item: (item["box"][0], item["box"][1]))
    for i, obj in enumerate(objects, 1):
        obj["id"] = i
    return objects


def annotated(rgb, objs):
    # Model sees both the unmodified full view and a strip of indexed RGB crops.
    w = rgb.shape[1]
    per_row = 5
    side = w // per_row
    strip = np.full((((len(objs) + per_row - 1) // per_row) * side, w, 3), 238, np.uint8)
    for i, obj in enumerate(objs):
        x, y, r, b = obj["box"]
        patch = rgb[y:b, x:r]
        ratio = (side - 12) / max(patch.shape[:2])
        patch = cv2.resize(patch, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_CUBIC)
        a, c = patch.shape[:2]
        ox = (i % per_row) * side + (side - c) // 2
        oy = (i // per_row) * side + (side - a) // 2
        strip[oy : oy + a, ox : ox + c] = patch
        ox, oy = (i % per_row) * side, (i // per_row) * side
        cv2.rectangle(strip, (ox, oy), (ox + 28, oy + 27), (18, 18, 18), -1)
        cv2.putText(
            strip,
            str(obj["id"]),
            (ox + 6, oy + 21),
            cv2.FONT_HERSHEY_DUPLEX,
            0.72,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return np.vstack((rgb, strip))


class RGBD:
    perception_mode = "tabletop_rgbd_local"

    def extract_3d_and_som(self, obs, task_instruction=None):
        rgb = obs["agentview_rgb"]
        objects = tabletop(rgb, obs["agentview_depth"], obs["cameras"]["third_person"])
        return objects, {"third_person": annotated(rgb, objects), "full_view": rgb}


def short_list(items, kind):
    """Limit this experiment to one or two plausible products and a single basket."""
    sources, baskets = [], []
    for item in items:
        w = min(item["dx"], item["dy"])
        if w >= 0.085:
            baskets.append(item)
        elif 0 < w <= 0.078:
            ratio = item["top"] / max(item["dx"], item["dy"])
            if ("flat" if ratio < 0.5 else "tall" if ratio > 1.9 else "can") == kind:
                sources.append(item)
    if len(sources) not in (1, 2) or len(baskets) != 1:
        raise ValueError(
            f"pair requires 1-2 matching products and 1 basket, saw {len(sources)}, {len(baskets)}"
        )
    return sources, baskets[0]


def pair_image(rgb, sources):
    crops = []
    for obj in sources:
        x, y, r, b = obj["box"]
        crops.append(cv2.resize(rgb[y:b, x:r], (192, 240), interpolation=cv2.INTER_CUBIC))
    if len(crops) == 1:
        return crops[0]
    return np.concatenate([crops[0], np.full((240, 20, 3), 255, np.uint8), crops[1]], axis=1)
