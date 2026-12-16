"""Sphinx configuration of the osiris documentation.

Build locally from the repository root:

    pip install -e ".[docs]"
    sphinx-build -b html docs docs/_build/html

The tutorials are Jupyter notebooks stored with their outputs; they are not
executed when the documentation is built (see docs/tutorials/README.md).
"""
import os
import sys
from importlib.metadata import PackageNotFoundError, version as _version

sys.path.insert(0, os.path.abspath(os.path.join('..', 'src')))

project = 'osiris'
author = 'Jayshil A. Patel'
copyright = '2026, Jayshil A. Patel'
try:
    release = _version('osiris-exo')
except PackageNotFoundError:
    release = '0.1.0.dev0'
version = '.'.join(release.split('.')[:2])

extensions = [
    'myst_nb',                       # Markdown (MyST) pages and Jupyter notebooks
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',           # numpydoc docstrings
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx_copybutton',
    'sphinx_design',
]

exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'notes.md', 'osiris_plan.md',
                    'tutorials/README.md', 'tutorials/fits', '**.ipynb_checkpoints']
html_static_path = ['_static']

# ---- MyST and notebooks ---------------------------------------------------------
myst_enable_extensions = ['colon_fence', 'deflist', 'dollarmath', 'amsmath', 'substitution',
                          'attrs_inline']
myst_heading_anchors = 3
nb_execution_mode = 'off'            # notebooks are stored with their outputs
nb_merge_streams = True
nb_render_markdown_format = 'myst'

# ---- API ------------------------------------------------------------------------
autodoc_member_order = 'bysource'
autodoc_typehints = 'none'
autodoc_default_options = {'members': True, 'show-inheritance': False}
autoclass_content = 'class'
autosummary_generate = False
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False
napoleon_use_ivar = True            # 'Attributes' as a field list (no duplicates of documented properties)
napoleon_custom_sections = [('Main methods', 'params_style')]
add_module_names = False

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'astropy': ('https://docs.astropy.org/en/stable/', None),
    'jax': ('https://docs.jax.dev/en/latest/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
}

# ---- HTML -----------------------------------------------------------------------
html_theme = 'furo'
html_title = f'osiris {release}'
html_css_files = ['custom.css']
html_theme_options = {
    'source_repository': 'https://github.com/Jayshil/osiris',
    'source_branch': 'main',
    'source_directory': 'docs/',
    'navigation_with_keys': True,
}
copybutton_prompt_text = r'>>> |\.\.\. |\$ '
copybutton_prompt_is_regexp = True
