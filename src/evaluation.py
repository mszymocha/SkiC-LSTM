def get_segments(labels):
    if len(labels) == 0:
        return []
    segments = []
    start = 0
    curr_lbl = labels[0]
    for i in range(1, len(labels)):
        if labels[i] != curr_lbl:
            segments.append((start, i - 1, curr_lbl))
            start = i
            curr_lbl = labels[i]
    segments.append((start, len(labels) - 1, curr_lbl))
    return segments


def calculate_metrics_strict(gt_segs, pred_segs, margin):
    matched_gt, matched_pred = set(), set()
    for p_idx, (p_start, p_end, p_lbl) in enumerate(pred_segs):
        for g_idx, (g_start, g_end, g_lbl) in enumerate(gt_segs):
            if p_lbl != g_lbl:
                continue
            if p_start <= (g_end + margin) and p_end >= (g_start - margin):
                matched_gt.add(g_idx)
                matched_pred.add(p_idx)
    tp = len(matched_gt)
    fn = len(gt_segs) - len(matched_gt)
    fp = len(pred_segs) - len(matched_pred)
    return tp, fn, fp

