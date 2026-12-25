"""Pull helix and strand spans out of an mmCIF, in author numbering.

    python extract_ss.py pdb2/6ZGE.cif.gz A spike_ss.json

Reads the _struct_conf and _struct_sheet_range loops, which carry the
depositor's secondary structure, so no DSSP or structural-biology library
is needed. Author numbering is used because that is what the rate track's
x axis is: for SARS-CoV-2 spike it is Wuhan-Hu-1 numbering, which can be
checked against D614, K417 and N501.
"""
import gzip
import json
import sys


def _loop(text, prefix):
    """Rows of the loop whose columns start with `prefix`, as dicts."""
    i = text.find(prefix)
    if i < 0:
        return []
    start = text.rfind('loop_', 0, i)
    body = text[start + 5:]
    cols, pos = [], 0
    for line in body.split('\n'):
        pos += len(line) + 1
        s = line.strip()
        if s.startswith('_'):
            cols.append(s.split('.')[1])
        elif s:
            break
    rows = []
    for line in body[pos - len(line) - 1:].split('\n'):
        s = line.strip()
        if not s or s.startswith(('#', 'loop_', '_')):
            break
        f = s.split()
        if len(f) != len(cols):
            continue
        rows.append(dict(zip(cols, f)))
    return rows


def spans(path, chain):
    text = (gzip.open(path, 'rt', errors='replace') if path.endswith('.gz')
            else open(path, errors='replace')).read()
    out = []
    for prefix, kind, first in (('_struct_conf.conf_type_id', 'helix', True),
                                ('_struct_sheet_range.sheet_id', 'strand',
                                 False)):
        for r in _loop(text, prefix):
            if r.get('beg_auth_asym_id') != chain:
                continue
            if first and not r.get('conf_type_id', '').startswith('HELX'):
                continue
            try:
                a = int(r['beg_auth_seq_id'])
                b = int(r['end_auth_seq_id'])
            except (KeyError, ValueError):
                continue
            if b >= a:
                out.append({'kind': kind, 'beg': a, 'end': b})
    out.sort(key=lambda d: d['beg'])
    return out


if __name__ == '__main__':
    path, chain, out = sys.argv[1], sys.argv[2], sys.argv[3]
    s = spans(path, chain)
    json.dump(s, open(out, 'w'), indent=1)
    h = sum(1 for d in s if d['kind'] == 'helix')
    print(f'{out}: {h} helices, {len(s) - h} strands, '
          f'residues {min(d["beg"] for d in s)}-{max(d["end"] for d in s)}')
