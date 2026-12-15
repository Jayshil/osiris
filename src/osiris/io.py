"""Text files in juliet's formats.

Data files (:func:`write_data_file`, :func:`read_data_file`): one point per
line, ``time value error instrument`` (``lc.txt``, ``rvs.txt``; juliet's
``lc.dat``, ``rvs.dat``). Extra columns after the instrument are linear
regressors, as juliet reads them; osiris writes those to a separate file.
Regressor files (:func:`write_regressor_file`, :func:`read_regressor_file`):
``x1 [x2 ...] instrument`` per line (``GP_lc_regressors.txt``,
``LM_lc_regressors.txt`` and the ``_rv`` ones; juliet's ``GPlceparamfile``
and ``LMlceparamfile``). osiris writes every number with as many digits as
it takes to read back the same float, so that ``osiris.load(input_folder=...)``
rebuilds the same dataset (juliet writes ten decimals).

:func:`posteriors_to_text` gives juliet's ``posteriors.dat`` table
(``posteriors.txt``).

:func:`read_prior_file` reads a juliet prior file: one parameter per line,
``name  distribution  hyperparameters [starting point]``, with the
hyperparameters separated by commas (``P_p1 normal 4.05,0.001``), a single
value for ``fixed`` and ``exponential``, four for ``truncatednormal``. Lines
starting with ``#`` and blank lines are skipped. As in juliet, the old name
``sigma_w_rv_<instrument>`` is read as ``sigma_w_<instrument>``.

The readers follow ``juliet.utils.readpriors``, ``read_data`` and
``readGPeparams``, and :func:`posteriors_to_text` follows
``juliet.utils.writepp`` (juliet 2.2.10, MIT licence, copyright Nestor
Espinoza).
"""
import numpy as np

__all__ = ['read_prior_file', 'write_prior_file', 'write_data_file', 'read_data_file',
           'write_regressor_file', 'read_regressor_file', 'posteriors_to_text']


def _num(x):
    """Shortest text that reads back as the same float."""
    return repr(float(x))


def write_data_file(path, data):
    """Write ``{instrument: (t, value, error)}`` as ``t value error instrument`` lines."""
    with open(path, 'w') as f:
        for inst, (t, y, e) in data.items():
            for a, b, c in zip(np.asarray(t, float), np.asarray(y, float), np.asarray(e, float)):
                f.write(f'{_num(a)} {_num(b)} {_num(c)} {inst}\n')


def read_data_file(path):
    """Read a juliet data file (``lc.dat``, ``rvs.dat``, ``lc.txt``, ...).

    Returns ``(t, y, err, lm)``: dicts by instrument in the order of their first
    appearance; ``lm`` holds the ``(n, k)`` linear regressors of the instruments
    whose lines have extra columns.
    """
    rows = {}
    with open(path) as f:
        for num, line in enumerate(f, 1):
            parts = line.split()
            if not parts or parts[0][0] == '#':
                continue
            if len(parts) < 4:
                raise ValueError(f'{path}, line {num}: expected "time value error instrument '
                                 f'[regressors]", got {line.strip()!r}.')
            rows.setdefault(parts[3], []).append([float(v) for v in parts[:3] + parts[4:]])
    t, y, e, lm = {}, {}, {}, {}
    for inst, r in rows.items():
        if len({len(x) for x in r}) != 1:
            raise ValueError(f'{path}: the lines of {inst} have different numbers of columns.')
        a = np.asarray(r, float)
        t[inst], y[inst], e[inst] = a[:, 0], a[:, 1], a[:, 2]
        if a.shape[1] > 3:
            lm[inst] = a[:, 3:]
    return t, y, e, lm


def write_regressor_file(path, regressors):
    """Write ``{instrument: (n,) or (n, k) array}`` as ``x1 [x2 ...] instrument`` lines."""
    with open(path, 'w') as f:
        for inst, X in regressors.items():
            X = np.asarray(X, float)
            X = X[:, None] if X.ndim == 1 else X
            for row in X:
                f.write(' '.join(_num(v) for v in row) + f' {inst}\n')


def read_regressor_file(path, squeeze=True):
    """Read a juliet regressor file: ``{instrument: array}``, ``(n,)`` for one column
    (``squeeze``) or ``(n, k)``."""
    rows = {}
    with open(path) as f:
        for num, line in enumerate(f, 1):
            parts = line.split()
            if not parts or parts[0][0] == '#':
                continue
            if len(parts) < 2:
                raise ValueError(f'{path}, line {num}: expected "x1 [x2 ...] instrument", got '
                                 f'{line.strip()!r}.')
            rows.setdefault(parts[-1], []).append([float(v) for v in parts[:-1]])
    out = {}
    for inst, r in rows.items():
        if len({len(x) for x in r}) != 1:
            raise ValueError(f'{path}: the lines of {inst} have different numbers of columns.')
        a = np.asarray(r, float)
        out[inst] = a[:, 0] if squeeze and a.shape[1] == 1 else a
    return out


def write_prior_file(path, priors, header=True):
    """Write priors (juliet's dict form) as a juliet prior file that reads back exactly."""
    with open(path, 'w') as f:
        if header:
            f.write(f'# {"Parameter":<26s} {"Distribution":<14s} Hyperparameters\n')
        for k, v in priors.items():
            hs = ','.join(_num(x) for x in np.atleast_1d(np.asarray(v['hyperparameters'], float)))
            f.write(f'{k:<28s} {str(v["distribution"]).lower():<14s} {hs}\n')


_G = 6.67408e-11          # juliet's value


def _row(name, x):
    from .utils import get_quantiles
    val, up, down = get_quantiles(np.asarray(x, float))
    return '{0:18} \t \t {1:.10f} \t \t {2:.10f} \t \t {3:.10f}'.format(name, val, up - val, val - down)


def _value(post, priors, name):
    if name in post:
        return np.asarray(post[name], float)
    p = priors.get(name)
    if p is not None and str(p['distribution']).lower() == 'fixed':
        return float(np.atleast_1d(p['hyperparameters'])[0])
    return None


def _ecc_omega(post, priors, planet):
    """Eccentricity and omega (radians) of a planet in any parametrisation (0, 90 deg
    when there is none)."""
    for c, s, power in (('ecosomega', 'esinomega', 1), ('secosomega', 'sesinomega', 2)):
        cv, sv = _value(post, priors, f'{c}_{planet}'), _value(post, priors, f'{s}_{planet}')
        if cv is not None and sv is not None:
            return _ecc(cv, sv, power), np.arctan2(sv, cv)
    ecc, om = _value(post, priors, f'ecc_{planet}'), _value(post, priors, f'omega_{planet}')
    return (0. if ecc is None else ecc), np.radians(90. if om is None else om)


def _ecc(c, s, power):
    """Eccentricity from ``(s)ecosomega`` and ``(s)esinomega`` (juliet's expressions)."""
    return np.sqrt(c ** 2 + s ** 2) if power == 1 else c ** 2 + s ** 2


def _semi_major_axis(post, priors, planet):
    per = _value(post, priors, f'P_{planet}')
    rho = _value(post, priors, 'rho')
    if rho is not None and per is not None:
        return ((rho * _G * (per * 24. * 3600.) ** 2) / (3. * np.pi)) ** (1. / 3.)
    return _value(post, priors, f'a_{planet}')


def posteriors_to_text(post, priors, pl=0., pu=1.):
    """juliet's ``posteriors.dat`` table: name, median and the upper and lower 68%
    credible intervals of every free parameter (juliet's order statistics,
    :func:`osiris.utils.get_quantiles`), with juliet's derived rows: ``p_`` and
    ``b_`` from ``r1``/``r2`` (``pl``, ``pu``: its radius-ratio limits), ``inc_``
    (degrees) after the impact parameter, ``a_`` from ``rho`` after ``P_``, and
    ``ecc_``, ``omega_`` (degrees) from ``(s)ecosomega``/``(s)esinomega``.

    Differences from juliet: ``inc_`` is also given for the ``b_``
    parametrisation, and the inclination uses omega in radians everywhere (juliet
    takes a fixed omega in degrees as radians there). With too few draws for the
    order statistics, the free parameters alone, from percentiles.
    """
    post = {k: v for k, v in post.items() if k not in ('unnamed', 'loglike')}
    head = '# {0:18} \t \t {1:12} \t \t {2:12} \t \t {3:12}'.format(
        'Parameter Name', 'Median', 'Upper 68 CI', 'Lower 68 CI')
    try:
        lines = [head]
        for name, x in post.items():
            lines.append(_row(name, x))
            parts = name.split('_')
            if len(parts) != 2:
                continue
            par, planet = parts
            b = None
            if par == 'r2' and f'r1_{planet}' in post:
                from .models.orbit import reverse_bp
                b, p = (np.asarray(v, float) for v in reverse_bp(np.asarray(post[f'r1_{planet}'], float),
                                                                  np.asarray(x, float), float(pl), float(pu)))
                lines += [_row('p_' + planet, p), _row('b_' + planet, b)]
            elif par == 'b':
                b = np.asarray(x, float)
            if b is not None:
                a = _semi_major_axis(post, priors, planet)
                if a is not None:
                    ecc, om = _ecc_omega(post, priors, planet)
                    f = (1. + ecc * np.sin(om)) / (1. - ecc ** 2)
                    inc = np.degrees(np.arccos(np.clip(b / a * f, -1., 1.)))
                    lines.append(_row('inc_' + planet, inc * np.ones_like(b)))
            if par == 'P' and 'rho' in post:
                lines.append(_row('a_' + planet, _semi_major_axis(post, priors, planet)))
            if par in ('ecosomega', 'secosomega'):
                s = _value(post, priors, ('esinomega_' if par == 'ecosomega' else 'sesinomega_') + planet)
                if s is not None:
                    power = 1 if par == 'ecosomega' else 2
                    x = np.asarray(x, float)
                    lines.append(_row('ecc_' + planet, _ecc(x, s, power)))
                    lines.append(_row('omega_' + planet, np.arctan2(s, x) * (180 / np.pi) * np.ones_like(x)))
        return '\n'.join(lines) + '\n'
    except IndexError:                        # too few draws for the order statistics
        pass
    lines = [head]
    for k, v in post.items():
        lo, md, hi = np.percentile(np.asarray(v, float), [15.865, 50., 84.135])
        lines.append('{0:18} \t \t {1:.10f} \t \t {2:.10f} \t \t {3:.10f}'.format(k, md, hi - md, md - lo))
    return '\n'.join(lines) + '\n'



def read_prior_file(path, starting_point=False):
    """Priors of a juliet prior file as ``{name: {'distribution', 'hyperparameters'}}``.

    Parameters
    ----------
    path : str or path-like
    starting_point : bool
        Also return ``{name: value}`` of the optional fourth column (None
        when no line has one).
    """
    priors, start = {}, {}
    with open(path) as f:
        for num, line in enumerate(f, 1):
            if not line.strip() or line.lstrip()[0] == '#':
                continue
            parts = line.split()
            if len(parts) not in (3, 4):
                raise ValueError(f'{path}, line {num}: expected "name distribution '
                                 f'hyperparameters [starting point]", got {line.strip()!r}.')
            name, dist, vals = parts[:3]
            if name[:10] == 'sigma_w_rv':          # juliet's old name of RV jitters
                name = 'sigma_w_' + name.split('_')[-1]
            dist = dist.lower()
            if len(parts) == 4:
                start[name] = float(parts[3])
            v = [float(x) for x in vals.split(',')]
            expected = 4 if dist == 'truncatednormal' else (1 if dist in ('fixed', 'exponential') else 2)
            if len(v) != expected:
                raise ValueError(f'{path}, line {num}: a {dist} prior takes {expected} '
                                 f'hyperparameter(s), got {vals!r}.')
            if dist == 'fixed':
                h = np.double(v[0])
            else:
                h = [np.double(x) for x in v]
            if name in priors:
                raise ValueError(f'{path}, line {num}: parameter {name} is given twice.')
            priors[name] = {'distribution': dist, 'hyperparameters': h}
    if starting_point:
        return priors, (start or None)
    return priors
