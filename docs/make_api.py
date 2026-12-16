"""Write docs/api.md from the docstrings of osiris's public classes and functions.

Run from the repository: python docs/make_api.py
"""
import inspect
import os
import textwrap

import osiris
from osiris import batch
from osiris.evaluate import LCModel, RVModel
from osiris.maps import MapPosterior
from osiris.models import phasecurves as pcm
from osiris.utils import curve_quantities
from osiris.plots import Plots

# (heading, object, members: None = all public methods defined on the class)
SECTIONS = [
    ('Inputs', [(osiris.load, ['fit', 'model', 'fingerprint']),
                (osiris.MissingPriorError, [])]),
    ('Results', [(osiris.fit, None),
                 (LCModel, ['evaluate']),
                 (RVModel, ['evaluate'])]),
    ('Many fits', [(osiris.fit_many, None), (batch.structure, None), (batch.run_batch, None),
                   (batch.default_batch, None)]),
    ('Plots', [(Plots, None)]),
    ('Phase curves', [(f, None) for f in (pcm.phase_angle, pcm.lambertian, pcm.homogeneous_reflection,
                                          pcm.inhomogeneous_reflection, pcm.kelp_thermal_grid,
                                          pcm.band_planck_table, pcm.hu_profile, pcm.hu_reflection_phase,
                                          pcm.hu_phase_integral, pcm.hu_boundaries, pcm.hu_thermal_grid,
                                          pcm.periodic_interp, curve_quantities)]),
    ('Eclipse maps', [(osiris.EclipseMap, []), (osiris.EigenMap, []),
                      (MapPosterior, None), (osiris.scale_map_priors, None),
                      (osiris.lognormal_prior, None)]),
    ('Lower level', [(osiris.JaxModel, ['log_likelihood', 'log_density', 'params', 'components',
                                        'rv_components', 'planet_model', 'planet_phase_curve',
                                        'phase_curve_parameters', 'geometry', 'derived_samples']),
                     (osiris.PriorSet, []),
                     (osiris.run_sampler, None),
                     (osiris.JaxResults, ['posteriors', 'flat', 'diagnostics', 'report', 'save', 'load'])]),
]


def _doc(obj):
    d = inspect.getdoc(obj) or '(no docstring)'
    # numpydoc section underlines read as headings in Markdown: keep them as plain text
    return '```text\n' + d + '\n```'


def _signature(name, obj):
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig = ''
    return f'{name}{sig}'


def _members(cls, names):
    if names is None:
        names = []
        for c in reversed([c for c in cls.__mro__ if c.__module__.startswith('osiris')]):
            for k, v in vars(c).items():
                if not k.startswith('_') and k not in names and (
                        callable(v) or isinstance(v, (property, classmethod, staticmethod))):
                    names.append(k)
    return names


def main():
    out = ['# API reference', '',
           f'Generated from the docstrings of osiris {osiris.__version__} by `docs/make_api.py`.',
           'See the [user guide](guide/README.md) for how the pieces fit together.', '']
    for head, items in SECTIONS:
        out += [f'## {head}', '']
        for obj, members in items:
            qual = f'{obj.__module__}.{obj.__qualname__}'.replace('osiris.load.load', 'osiris.load') \
                .replace('osiris.fit.fit', 'osiris.fit').replace('osiris.many.fit_many', 'osiris.fit_many')
            if inspect.isclass(obj):
                init = obj.__init__ if '__init__' in vars(obj) else None
                out += [f'### `{_signature(qual, init) if init else qual}`', '', _doc(obj), '']
                for m in _members(obj, members):
                    v = inspect.getattr_static(obj, m)
                    if isinstance(v, property):
                        out += [f'#### `{obj.__name__}.{m}` (property)', '', _doc(v), '']
                    else:
                        f = getattr(obj, m)
                        out += [f'#### `{_signature(obj.__name__ + "." + m, f)}`', '', _doc(f), '']
            else:
                out += [f'### `{_signature(qual, obj)}`', '', _doc(obj), '']
    text = '\n'.join(out).replace('(self, ', '(').replace('(self)', '()')
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'api.md')
    with open(path, 'w') as f:
        f.write(textwrap.dedent(text))
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
