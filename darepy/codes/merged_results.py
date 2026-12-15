"""Saved merge provenance and read-only results, independent of the GUI."""
import json
from pathlib import Path
import numpy as np


def merge_audit(sample, export, starts, ends, automatic):
    """Track original 1-based input bins removed by cleaning or clipping."""
    inputs = []
    ranges = {item['detector_m']: item for item in export.get('automatic_selection', {}).get('ranges', [])}
    for i, distance in enumerate(sample['det']):
        data = np.column_stack([sample[key][i] for key in ('q', 'I', 'error', 'dq')])
        q = data[:, 0]
        valid = np.isfinite(data[:, :3]).all(axis=1) & (q > 0)
        valid &= data[:, 2] > 0 if automatic else data[:, 1] > 0
        reasons = np.full(len(q), '', dtype=object)
        if automatic:
            interval = ranges.get(float(distance), {})
            low, high = interval.get('qmin'), interval.get('qmax')
            if low is None or high is None:
                reasons[:] = 'no retained region'
            else:
                reasons[q < low] = 'automatic low-q clipping'
                reasons[q > high] = 'automatic high-q clipping'
        else:
            reasons[:int(starts.get(distance, 0))] = 'manual start clipping'
            end = int(ends.get(distance, 0))
            if end:
                reasons[max(0, len(q)-end):] = 'manual end clipping'
        reasons[~valid] = 'invalid q / intensity / uncertainty'
        skipped = [dict(point=int(j+1), q=float(q[j]) if np.isfinite(q[j]) else None, reason=str(reasons[j]))
                   for j in np.flatnonzero(reasons != '')]
        inputs.append(dict(detector_m=float(distance), scan=sample.get('scan', [None]*len(sample['det']))[i],
                           frame=sample.get('frame', [None]*len(sample['det']))[i],
                           file=sample.get('file', [None]*len(sample['det']))[i],
                           input_points=len(q), retained_points=int(np.count_nonzero(reasons == '')), skipped=skipped))
    return dict(version=1, mode='automatic' if automatic else 'manual', point_numbering='1-based original input rows',
                inputs=inputs, scaling=export.get('scaling_records', []),
                transitions=export.get('automatic_selection', {}).get('transitions', []))


def read_merged(filename):
    """Read existing .dat curves and their embedded processing report."""
    filename = Path(filename)
    headers, audit, automatic = [], None, None
    with filename.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.startswith('#'):
                break
            text = line[1:].strip()
            headers.append(text)
            if text.startswith('Merge audit: '):
                audit = json.loads(text.split(': ', 1)[1])
            elif text.startswith('Automatic overlap selection: '):
                automatic = json.loads(text.split(': ', 1)[1])
    data = np.genfromtxt(filename, delimiter=',', comments='#', ndmin=2)
    if data.shape[1] < 3:
        raise ValueError(f'{filename.name}: expected q, intensity and uncertainty columns.')
    return dict(sample=filename.stem.removesuffix('_merged'), file=filename, data=data,
                headers=headers, audit=audit, automatic=automatic)


def audit_text(result):
    """Human-readable exact clipping and scaling details for the selected file."""
    audit = result['audit']
    if audit is None:
        old = result.get('automatic')
        message = 'This older merged file has no exact point audit. Rerun merging to record original skipped bins.'
        return message, json.dumps(old, indent=2) if old else 'Scaling regions were not recorded in this older file.'
    skipped = [f"{audit['mode'].capitalize()} merging. Point numbers are original input rows (starting at 1)."]
    for source in audit['inputs']:
        skipped.append(f"\n{source['detector_m']:g} m · scan {source['scan']} · frame {source['frame']}"
                       f" · {len(source['skipped'])}/{source['input_points']} skipped")
        if source.get('file'):
            skipped.append(source['file'])
        skipped.extend(f"  Point {point['point']}: q={point['q'] if point['q'] is not None else 'NaN'} · {point['reason']}"
                       for point in source['skipped'])
        if not source['skipped']:
            skipped.append('  No points skipped.')
    scaling = ['The shortest usable detector distance is the fixed reference. q is in Å⁻¹.']
    for record in audit['scaling']:
        scaling.append(f"\n{record['detector_m']:g} m → {record['reference_m']:g} m: {record['status']}")
        if 'scans' in record:
            scaling.append(f"  Scans {record['scans']} / frames {record['frames']} → "
                           f"reference scans {record['reference_scans']} / frames {record['reference_frames']}")
        elif 'scan' in record:
            scaling.append(f"  Scan {record['scan']} / frame {record['frame']} → "
                           f"reference scan {record['reference_scan']} / frame {record['reference_frame']}")
        scaling.append(f"  Method: {record['method']}; scale = {record['scale']:.8g}")
        if record.get('qmin') is not None:
            scaling.append(f"  Fitted q region: {record['qmin']:.8g} to {record['qmax']:.8g}")
        if record.get('offset') is not None:
            scaling.append(f"  Background subtracted before scaling: {record['offset']:.8g} cm⁻¹ (input units)")
        if record.get('reason'):
            scaling.append(f"  {record['reason']}")
    if not audit['scaling']:
        scaling.append('\nSingle distance; no relative scaling required.')
    for item in audit['transitions']:
        if item.get('switch_q') is not None:
            scaling.append(f"\nTransition {item['detector_m']:g}/{item['reference_m']:g} m: q={item['switch_q']:.8g}")
    return '\n'.join(skipped), '\n'.join(scaling)
