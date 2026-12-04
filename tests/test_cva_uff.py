"""UFF records: dataset 58 time histories in text and binary form."""
import numpy as np
import pytest

from cva_record import default_spec, load_signals, sniff_record
from cva_uff import looks_like_uff, uff_record

FS, N = 1024.0, 600


def _head(name, node, dirn, kind, units, n, dx, otype=2, ftype=1):
    """The eleven header lines of a dataset 58."""
    return [name, 'NONE', '01-Jan-26 00:00:00', 'NONE', 'NONE',
            f'{ftype:5d}{0:10d}{0:5d}{0:10d} {"NONE":<10s}{node:10d}'
            f'{dirn:4d} {"NONE":<10s}{0:10d}{0:4d}',
            f'{otype:10d}{n:10d}{1:10d}{0.0:13.5E}{dx:13.5E}{0.0:13.5E}',
            f'{17:10d}{0:5d}{0:5d}{0:5d} {"Time":<20s} {"s":<20s}',
            f'{kind:10d}{0:5d}{0:5d}{0:5d} {"NONE":<20s} {units:<20s}',
            f'{0:10d}{0:5d}{0:5d}{0:5d} {"NONE":<20s} {"NONE":<20s}',
            f'{0:10d}{0:5d}{0:5d}{0:5d} {"NONE":<20s} {"NONE":<20s}']


def _text(name, node, dirn, kind, units, y, dx, ftype=1, otype=2):
    lines = ['    -1', '    58'] + _head(name, node, dirn, kind, units,
                                          len(y) // (2 if otype == 5 else 1),
                                          dx, otype, ftype)
    for i in range(0, len(y), 6):
        lines.append(''.join(f'{v:13.5E}' for v in y[i:i + 6]))
    return '\r\n'.join(lines + ['    -1']) + '\r\n'


def _binary(name, node, dirn, kind, units, y, dx):
    raw = np.asarray(y, '<f8').tobytes()
    head = _head(name, node, dirn, kind, units, len(y), dx, otype=4)
    top = (f'    -1\n    58b{1:6d}{2:6d}{11:12d}{len(raw):12d}'
           f'{0:6d}{0:6d}{0:12d}{0:12d}\n')
    return (top + '\n'.join(head) + '\n').encode() + raw + b'\n    -1\n'


def _signals():
    t = np.arange(N) / FS
    force = np.sin(2 * np.pi * 30 * t)
    acc = 0.5 * np.sin(2 * np.pi * 30 * t - 0.3)
    return force, acc


def test_text_uff_gives_the_time_histories_and_skips_a_spectrum(tmp_path):
    force, acc = _signals()
    p = tmp_path / 'rec.unv'
    p.write_text(_text('acc', 3, 2, 12, 'g', acc, 1 / FS)
                 + _text('spec', 3, 2, 12, 'g', np.ones(20), 0.5,
                         ftype=12, otype=5)
                 + _text('force', 7, -3, 13, 'lbf', force, 1 / FS))
    info = sniff_record(p)
    assert info.fmt == 'uff' and info.n_col == 2 and info.n_samp == N
    assert info.fs == FS                       # 9.76563E-04 -> 1024 Hz
    assert info.names == ['3Y+', '7Z-'] and info.units == ['g', 'lbf']
    assert '1 other dataset' in info.note
    spec = default_spec(info)
    assert spec.in_cols == [1] and spec.out_cols == [0]
    t, u, y, meta = load_signals(spec, verbose=False)
    assert np.allclose(u[:, 0], force, atol=1e-5)
    assert np.allclose(y[:, 0], acc, atol=1e-5)


def test_binary_uff_and_a_file_with_no_extension(tmp_path):
    force, acc = _signals()
    p = tmp_path / 'K160T'
    p.write_bytes(_binary('force', 1, 1, 13, 'N', force, 1 / FS)
                  + _binary('acc', 2, 1, 12, 'g', acc, 1 / FS))
    assert looks_like_uff(p)
    rec = uff_record(p)
    assert rec['data'].shape == (N, 2) and rec['inputs'] == [0]
    assert np.array_equal(rec['data'][:, 1], acc)
    assert sniff_record(p).fs == FS


def test_a_force_file_paired_by_hand_with_a_response_file(tmp_path):
    force, acc = _signals()
    f = tmp_path / 'hit(+1Y_TIME).uff'
    r = tmp_path / 'hit(+2Y_TIME).uff'
    f.write_text(_text('force', 1, 2, 0, 'LBF', force, 1 / FS))
    r.write_text(_text('acc', 2, 2, 0, 'gn', acc, 1 / FS))
    spec = default_spec(sniff_record(f), pair_info=sniff_record(r))
    assert spec.paired and spec.in_cols == [0] and spec.out_cols == [0]
    t, u, y, meta = load_signals(spec, verbose=False)
    assert u.shape == y.shape == (N, 1)


def test_a_file_of_frequency_responses_only_is_refused(tmp_path):
    p = tmp_path / 'frf.uff'
    p.write_text(_text('frf', 1, 1, 12, 'g', np.ones(40), 0.5,
                       ftype=4, otype=5))
    with pytest.raises(ValueError, match='no time histories'):
        sniff_record(p)


def test_a_column_of_numbers_starting_at_minus_one_is_not_uff(tmp_path):
    p = tmp_path / 'pulse'
    p.write_text('-1\n0\n1\n2\n')
    assert not looks_like_uff(p)
