"""Fixed-GT distances plus 2D in-image and 3D final-candidate output rates.

Errors retain their original unbounded definitions. Only in-image 2D outputs
enter 2D distance statistics; output-rate denominators remain fixed by GT.
C4 native heatmaps do not supply a final 3D candidate.
"""
from collections import Counter
import numpy as np


def vector(value, size):
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return a if a.shape == (size,) and np.isfinite(a).all() else None


def distribution(values):
    a = np.asarray([x for x in values if x is not None], np.float64)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite values must be recorded as failures')
    return dict(count=len(a), mean=float(a.mean()) if len(a) else None,
                median=float(np.median(a)) if len(a) else None,
                p90=float(np.percentile(a, 90)) if len(a) else None)


def score_view(view, point=None, prediction=None):
    """Score this GT camera; off-image coordinates do not enter 2D errors."""
    gt = vector(view['gt_uv'], 2)
    size = vector(view['size'], 2)
    if gt is None or size is None or (size <= 0).any() or not ((gt>=0)&(gt<size)).all():
        raise ValueError('Invalid frozen 2D GT')
    uv, status = None, 'missing_prediction'
    if prediction is not None:
        # A failed record may not be resurrected by a stale UV field.
        status = prediction.get('status', 'ok')
        if status in ('ok', 'valid', 'prediction_outside_image'):
            uv = vector(prediction.get('uv_px'), 2)
            if uv is None:
                status = 'nonfinite_or_invalid_uv'
    elif point is not None:
        p = vector(point, 3)
        if p is None:
            status = 'nonfinite_or_invalid_3d'
        else:
            q = np.asarray(view['T'], np.float64)[:3] @ np.r_[p, 1.]
            if not np.isfinite(q).all():
                status = 'nonfinite_projection'
            elif q[2] <= 0:
                status = 'prediction_behind_camera'
            else:
                h = np.asarray(view['K'], np.float64) @ q
                with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                    uv = vector(h[:2] / h[2], 2)
                if uv is None:
                    status = 'nonfinite_projection'
    distance = pixels = None
    if uv is not None:
        with np.errstate(over='ignore', invalid='ignore'):
            delta = uv - gt
            distance = float(np.hypot(*(delta / size)))
            pixels = float(np.hypot(*delta))
        if not np.isfinite(distance) or not np.isfinite(pixels):
            distance = pixels = None
            status = 'nonfinite_projection_error'
        else:
            status = 'valid' if ((uv >= 0) & (uv < size)).all() else 'prediction_outside_image'
    in_image = status == 'valid'
    return dict(view=view['view'], status=status,
                relative_2d_mvgt=distance if in_image else None,
                absolute_2d_px=pixels if in_image else None,
                computable=distance is not None, failed=distance is None,
                in_image=in_image, scored_2d=in_image,
                uv_px=uv.tolist() if uv is not None and distance is not None else None)


def final_candidate(point_record):
    """Validate the actual final selection; never recover a stale failed output."""
    if point_record is None:
        return None, 'missing_final_point'
    if point_record.get('status', 'ok') not in ('ok', 'ready', 'valid'):
        return None, point_record['status']
    count = point_record.get('candidate_count')
    selected = point_record.get('selected_candidate')
    if count is not None and (not isinstance(count, (int, np.integer)) or count <= 0):
        return None, 'empty_or_invalid_candidate_set'
    if point_record.get('selection_succeeded') is False:
        return None, 'no_selected_candidate'
    if selected is not None:
        if isinstance(selected, bool) or not isinstance(selected, (int, np.integer)) or selected < 0:
            return None, 'invalid_selected_candidate'
        if count is not None and selected >= count:
            return None, 'invalid_selected_candidate'
    elif count is not None:
        return None, 'no_selected_candidate'
    point = vector(point_record.get('pred_vehicle'), 3)
    if point is None:
        return None, 'nonfinite_or_missing_final_point'
    return point, 'valid_final_candidate'


def score_task(task, point_record=None, view_records=None, supports_3d=True):
    target = vector(task['target_vehicle'], 3)
    gt_range = float(task['gt_range_m'])
    if target is None or not np.isfinite(gt_range) or gt_range <= 0:
        raise ValueError('Invalid GT is a protocol error, not a method failure')
    point, selection_status = final_candidate(point_record) if supports_3d else (None, 'native_3d_not_applicable')
    abs3 = rel3 = angle = None
    if point is not None:
        with np.errstate(over='ignore', invalid='ignore'):
            abs3 = float(np.hypot.reduce(point - target))
            rel3 = abs3 / gt_range
        if not np.isfinite(rel3):
            abs3 = rel3 = None
        origin = vector(task.get('origin'), 3)
        gt = vector(task.get('gt_direction'), 3)
        if origin is not None and gt is not None:
            direction = point - origin
            norm = float(np.hypot.reduce(direction))
            if np.isfinite(norm) and norm > 1e-12 and np.linalg.norm(gt) > 1e-12:
                direction /= norm
                gt = gt / np.linalg.norm(gt)
                angle = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(direction, gt)), direction @ gt)))
    views = []
    direct = view_records or {}
    for view in task['views']:
        if supports_3d:
            scored = score_view(view, point=point)
            if point is None:
                scored['status'] = selection_status
        else:
            # Native heatmap coordinates can have an in-image 2D output without
            # supplying a selected 3D candidate.
            scored = score_view(view, prediction=direct.get(view['view']))
        views.append(scored)
    finite2 = [v['relative_2d_mvgt'] for v in views if v['scored_2d']]
    inside2 = sum(v['in_image'] for v in views)
    return dict(key=task['key'], pair_id=task['pair_id'], group=task['group'],
                subject=task['subject'], category=task.get('category'),
                expected_views=len(views),
                available_views=sum(v['computable'] for v in views),
                scored_views=len(finite2), views=views,
                in_image_views=inside2,
                relative_2d_mvgt=float(np.mean(finite2)) if finite2 else None,
                in_image_2d=float(inside2/len(views)) if views else None,
                absolute_3d_m=abs3, relative_3d=rel3, gaze_angle_deg=angle,
                has_3d_output=point is not None if supports_3d else None,
                selection_status=selection_status)


def summarize(records, supports_3d=True):
    eligible = [r for r in records if r['expected_views']]
    views = [v for r in eligible for v in r['views']]
    output_count = sum(r['has_3d_output'] for r in records) if supports_3d else None
    result = dict(tasks=len(records), tasks_with_2d_GT=len(eligible),
        no_2d_GT_tasks=len(records)-len(eligible), expected_views=len(views),
        available_views=sum(v['computable'] for v in views),
        scored_views=sum(v['scored_2d'] for v in views),
        in_image_views=sum(v['in_image'] for v in views),
        out_of_image_views=sum(v['status']=='prediction_outside_image' for v in views),
        relative_2d_mvgt=distribution([r['relative_2d_mvgt'] for r in eligible]),
        absolute_3d_m=distribution([r['absolute_3d_m'] for r in records]) if supports_3d else None,
        relative_3d=distribution([r['relative_3d'] for r in records]) if supports_3d else None,
        gaze_angle_deg=distribution([r['gaze_angle_deg'] for r in records]) if supports_3d else None,
        in_image_2d_rate=float(np.mean([r['in_image_2d'] for r in eligible])) if eligible else None,
        in_image_2d_tasks=sum(r['in_image_views']==r['expected_views'] for r in eligible),
        no_in_image_output_tasks=sum(r['in_image_views']==0 for r in eligible),
        partial_in_image_output_tasks=sum(0<r['in_image_views']<r['expected_views'] for r in eligible),
        output_3d_rate=output_count/len(records) if records and supports_3d else None,
        output_3d_count=output_count,
        failure_3d_count=len(records)-output_count if supports_3d else None,
        missing_all_views_tasks=sum(not r['available_views'] for r in eligible),
        partial_view_failure_tasks=sum(0 < r['available_views'] < r['expected_views'] for r in eligible),
        native_2d_coordinate_rate=float(np.mean([r['available_views']/r['expected_views'] for r in eligible])) if eligible and not supports_3d else None,
        view_status_counts=dict(Counter(v['status'] for v in views)),
        selection_status_counts=dict(Counter(r['selection_status'] for r in records)) if supports_3d else None,
        native_3d_applicable=supports_3d)
    result['pck_2d_all_views_required'] = {str(t): sum(
        r['scored_views'] == r['expected_views'] and r['relative_2d_mvgt'] <= t
        for r in eligible)/len(eligible) if eligible else None for t in (.025, .05, .1, .2)}
    return result


def evaluate(tasks, point_predictions=(), view_predictions=(), supports_3d=True,
             protocol_sha256=None):
    """All supplied predictions must be out-of-fold and use this frozen protocol."""
    expected = {t['key']: t for t in tasks}
    if len(expected) != len(tasks):
        raise ValueError('Duplicate GT task')
    points, per_view = {}, {}
    for rows, kind in ((point_predictions, 'point'), (view_predictions, 'view')):
        for p in rows:
            key = p['key']
            if key not in expected:
                raise ValueError('Unexpected prediction task: '+key)
            if p.get('heldout_group') != expected[key]['group']:
                raise ValueError('Prediction is not from its held-out fold')
            if protocol_sha256 is not None and p.get('protocol_sha256') != protocol_sha256:
                raise ValueError('Prediction protocol mismatch')
            if kind == 'point':
                if key in points:
                    raise ValueError('Duplicate point prediction')
                points[key] = p
            else:
                if p['view'] not in {v['view'] for v in expected[key]['views']}:
                    raise ValueError('Prediction camera is not in the fixed GT list')
                index = (key, p['view'])
                if index in per_view:
                    raise ValueError('Duplicate camera prediction')
                per_view[index] = p
    records = [score_task(t, points.get(t['key']),
        {v['view']: per_view.get((t['key'], v['view'])) for v in t['views']}, supports_3d)
        for t in tasks]
    return dict(protocol_sha256=protocol_sha256, metrics=summarize(records, supports_3d),
        folds={g:summarize([r for r in records if r['group']==g], supports_3d)
               for g in sorted({r['group'] for r in records})}, records=records)
