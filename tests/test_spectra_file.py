"""Reading a spectra file, guessing which variable is what, and running
the spectra-only analysis from it."""
import numpy as np
import pytest
import scipy.io as sio
from scipy.signal import csd, lfilter

from cva_spectra import analyze_record
from cva_spectra_file import (analyze_file, candidates, check_roles,
                              guess_roles, load_arrays)

FS, NSEG = 2000.0, 512


@pytest.fixture(scope='module')
def spectra(tmp_path_factory):
    """A .mat file laid out like a real one: matrices with frequency last,
    a check copy, eigenvalue spectra that look like spectral densities,
    and a cell array of channel names."""
    rng = np.random.default_rng(5)
    n = 60000
    u = rng.standard_normal((n, 2))
    y = np.empty((n, 3))
    y[:, 0] = lfilter([1.0], [1, -1.5, 0.9], u[:, 0]) + 0.5 * u[:, 1]
    y[:, 1] = lfilter([1.0], [1, -0.6, 0.8], u[:, 1])
    y[:, 2] = u[:, 0] - u[:, 1] + 1.5 * u[:, 0] ** 2
    kw = dict(fs=FS, nperseg=NSEG, noverlap=NSEG // 2, window='hann')
    X = np.hstack([u - u.mean(0), y - y.mean(0)])
    f, _ = csd(X[:, 0], X[:, 0], **kw)
    C = np.zeros((5, 5, len(f)), complex)
    for i in range(5):
        for j in range(5):
            C[i, j] = csd(X[:, j], X[:, i], **kw)[1]
    Cu, Cy, Cyu = C[:2, :2], C[2:, 2:], C[2:, :2]
    H = np.stack([Cyu[:, :, k] @ np.linalg.inv(Cu[:, :, k])
                  for k in range(len(f))], axis=2)
    ref = analyze_record(u, y, FS, nperseg=NSEG)
    eig = np.stack([np.linalg.eigvalsh(Cy[:, :, k])[::-1]
                    for k in range(len(f))])
    names = np.empty((3, 2), dtype=object)
    for i, nm in enumerate(('A1-X', 'A1-Y', 'A1-Z')):
        names[i, 0], names[i, 1] = np.array([[i + 1]]), np.array([nm])
    path = tmp_path_factory.mktemp('sp') / 'test_Spectra.mat'
    sio.savemat(path, dict(f=f[:, None], Cinp=Cu, Crsp=Cy, Crsp_chk=Cy,
                           S_rsp=eig, Hrsp=H, Mcoh_rsp=ref.coh,
                           crsp=names, SampleRate=FS))
    return path, ref


def test_roles_are_guessed_and_the_analysis_matches(spectra):
    path, ref = spectra
    arrays, texts = load_arrays(path)
    assert 'crsp' in texts and 'Crsp' in arrays
    roles = guess_roles(arrays, texts)
    assert roles['freq'] == 'f'
    assert roles['H'] == 'Hrsp' and roles['c_in'] == 'Cinp'
    assert roles['c_resp'] == 'Crsp'               # not the check copy
    assert roles['s_resp'] is None                 # not the eigenvalues
    assert roles['coherence'] == 'Mcoh_rsp'
    assert roles['names'] == 'crsp'
    assert check_roles(roles) is None
    res = analyze_file(arrays, roles, texts, n_avg=233, label='t')
    assert res.names == ['A1-X', 'A1-Y', 'A1-Z']
    np.testing.assert_allclose(res.frac_noncoherent, ref.frac_noncoherent,
                               atol=0.003)
    assert 'agrees with the chosen coherence' in res.route_note
    # every role offers only variables of a fitting shape
    F = arrays['f'].size
    assert set(candidates(arrays, 'freq')) == {'f'}
    assert 'SampleRate' not in candidates(arrays, 's_resp', F)
    assert {'Cinp', 'Crsp', 'Crsp_chk'} <= set(candidates(arrays, 'c_in', F))


def test_coherence_alone_and_a_wrong_choice(spectra):
    path, ref = spectra
    arrays, texts = load_arrays(path)
    roles = dict.fromkeys(guess_roles(arrays), None)
    roles.update(freq='f', c_resp='Crsp', coherence='Mcoh_rsp', c_in='Cinp')
    res = analyze_file(arrays, roles)
    np.testing.assert_allclose(res.frac_noncoherent, ref.frac_noncoherent,
                               atol=0.003)
    assert 'as it stands' in res.route_note
    # the eigenvalue spectra in place of the response matrix: the
    # cross-spectra no longer fit, and the chosen coherence is used
    bad = dict(roles, c_resp=None, s_resp='S_rsp', H='Hrsp')
    res = analyze_file(arrays, bad)
    assert 'the chosen coherence is used' in res.route_note
    # nothing to compare the frequency responses with
    assert 'coherent part' in check_roles(
        dict(roles, coherence=None, c_in=None, s_in='S_rsp', H='Hrsp'))
    with pytest.raises(ValueError):
        analyze_file(arrays, dict(roles, c_resp=None))


def test_npz_file(spectra, tmp_path):
    path, ref = spectra
    arrays, _ = load_arrays(path)
    p = tmp_path / 's.npz'
    np.savez(p, freq=arrays['f'].ravel(), psd_out=ref.s_tot,
             coh=ref.coh, psd_inp=ref.s_in,
             names=np.array(['a', 'b', 'c']))
    arrays, texts = load_arrays(p)
    roles = guess_roles(arrays, texts)
    assert (roles['freq'], roles['s_resp'], roles['coherence'],
            roles['s_in'], roles['names']) == (
        'freq', 'psd_out', 'coh', 'psd_inp', 'names')
    res = analyze_file(arrays, roles, texts)
    assert res.names == ['a', 'b', 'c']
    np.testing.assert_allclose(res.frac_noncoherent, ref.frac_noncoherent,
                               atol=0.003)
