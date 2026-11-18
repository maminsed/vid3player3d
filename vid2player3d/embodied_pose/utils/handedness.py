"""Small, CPU-only anatomical-hand metadata shared by motion pipeline stages."""
import copy
import json
from collections import Counter
from pathlib import Path

HANDS = ('left', 'right', 'unknown')


def compact_record(value=None, report_path=None):
    if value is None:
        return dict(handedness='unknown', status='missing', reason=None,
                    agreement=None, report_path=None)
    hand = value.get('handedness', value.get('handness', 'unknown'))
    if hand not in HANDS:
        raise ValueError('Invalid anatomical handedness: {!r}'.format(hand))
    status = value.get('status', 'detected')
    if status not in ('detected', 'missing', 'overridden'):
        raise ValueError('Invalid handedness annotation status: ' + str(status))
    return dict(handedness=hand, status=status, reason=value.get('reason'),
                agreement=value.get('agreement'),
                report_path=str(report_path) if report_path else value.get('report_path'))


def sequence_name(value):
    name = Path(str(value)).name
    if Path(name).suffix.lower() in ('.pk', '.pkl', '.npy', '.npz', '.pt', '.pth'):
        name = name[:name.rfind('.')]
    # MotionLib producers prefix sequence names with their subject index.
    return name[2:] if name.startswith('0-') else name


def attach_metadata(library, motion_path=None, handedness_root=None):
    """Prefer embedded records; otherwise resolve exact sequence sidecars."""
    count = library.num_motions()
    embedded = getattr(library, '_motion_handedness', None)
    if embedded is not None:
        if len(embedded) != count:
            raise ValueError('Handedness metadata does not match motion count')
        library._motion_handedness = [compact_record(r) for r in embedded]
        return library._motion_handedness
    names = getattr(library, '_motion_seq_names', None)
    if names is None or len(names) != count:
        names = getattr(library, '_motion_files', None)
    records = []
    folder = Path(motion_path).parent if motion_path is not None else None
    for i in range(count):
        name = sequence_name(names[i]) if names is not None and len(names) == count else None
        candidates = []
        if folder is not None:
            candidates += [folder / 'handedness' / 'handedness.json', folder / 'handedness.json']
        if handedness_root is not None and name is not None:
            root = Path(handedness_root)
            candidates += [root / name / 'handedness' / 'handedness.json', root / name / 'handedness.json']
        matches = []
        for path in dict.fromkeys(path.resolve() for path in candidates):
            if not path.is_file():
                continue
            data = json.loads(path.read_text())
            if 'sequences' in data:
                if name in data['sequences']:
                    matches.append(compact_record(data['sequences'][name]))
            elif name is not None and sequence_name(data.get('sequence', '')) == name:
                matches.append(compact_record(data, path.resolve()))
            else:
                raise ValueError('Handedness report sequence mismatch: ' + str(path))
        if len(matches) > 1:
            raise ValueError('Ambiguous handedness reports for ' + str(name))
        records.append(matches[0] if matches else compact_record())
    library._motion_handedness = records
    return records


def merge_metadata(libraries):
    return [copy.deepcopy(record) for library in libraries for record in attach_metadata(library)]


def sequence_record(sequence, override=None):
    record = compact_record(sequence.get('handedness_metadata'))
    legacy = sequence.get('handness')
    if 'handedness_metadata' not in sequence and legacy is not None:
        record = compact_record({'handedness': legacy})
    if override is not None:
        record = dict(record, handedness=override, status='overridden',
                      reason='Explicit handness override', agreement=None)
    return compact_record(record)


def hand_selection(value):
    if value is None:
        return None
    values = [value] if isinstance(value, str) else list(value)
    if not values or any(hand not in HANDS for hand in values):
        raise ValueError('player_handness must select left, right, and/or unknown')
    return set(values)


def counts(records):
    records = list(records)
    result = dict.fromkeys(HANDS, 0)
    result.update(Counter(r['handedness'] for r in records))
    result['missing'] = sum(r['status'] == 'missing' for r in records)
    return result
