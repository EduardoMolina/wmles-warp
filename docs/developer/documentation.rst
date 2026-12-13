These manuals
=============

The manuals are in ``docs/`` as reStructuredText and are built with Sphinx. Large parts are read from the repository at build time, so they cannot
fall behind the code.

Live preview
------------

.. code-block:: bash

   pip install sphinx pydata-sphinx-theme sphinxcontrib-bibtex markdown-it-py   # the docs extra of pyproject.toml
   python docs/serve.py            # http://127.0.0.1:8000, rebuilds and reloads when anything changes
   python docs/serve.py --build    # build once into docs/_build/html, warnings are errors
   python docs/serve.py --tests    # run the tests first and show their outcome in the catalogue

A build takes a few seconds and compiles no kernels. Formulas need MathJax from its CDN; on a machine without internet, set ``MATHJAX_PATH`` to a local
copy.

What is generated
-----------------

.. list-table::
   :widths: 34 30 36
   :header-rows: 1

   * - Content
     - Directive
     - Source
   * - :doc:`Configuration reference </user/reference_config>`
     - ``live-config``
     - Dataclasses, comments and checks in :src:`config.py`
   * - :doc:`Command line reference </user/reference_cli>`
     - ``live-cli``
     - :src:`cli.py:build_parser`
   * - :doc:`Case catalogue </user/reference_cases>`
     - ``live-cases``
     - Headers of ``cases/**/*.yaml``
   * - :doc:`Module map <modules>`
     - ``live-modules``
     - Module docstrings
   * - Model constants
     - ``live-constants``
     - Module-level numbers
   * - :doc:`Test catalogue </verification/tests>`
     - ``live-tests``
     - Docstrings of ``tests/``, last recorded run
   * - :doc:`Script catalogue </verification/scripts>`
     - ``live-scripts``
     - Docstrings of ``verification/``
   * - :doc:`Results </verification/results>`, roadmaps
     - ``live-markdown``
     - ``verification/README.md``, ``docs/plan.md``, ``docs/plan_rans.md``
   * - Charts
     - ``live-chart``
     - ``verification/results/``, tables of the README

The directives are in :src:`docs/_ext/live.py`, the charts in :src:`docs/_ext/charts.py`.

Links that are checked
----------------------

* ``:src:`numerics/sa.py:sa_kernels``` links to a file and symbol on GitHub. The line number is looked up at build time.
* ``:cfg:`rans.cfl_max``` links to the configuration reference.

A file, symbol or key that no longer exists is a warning, and :src:`tests/test_docs.py` fails on warnings. The same test loads every YAML example of the user manual
with the solver's own configuration reader, and checks that constants quoted in the theory equal those in the code.

Writing
-------

* Change the docstring or comment, not the manual, when the generated text is wrong.
* Put numbers into ``verification/README.md`` or a result file and show them from there. Quote a number in the text only when the sentence needs it.
* Describe what the code does now. History belongs to the :doc:`findings </verification/findings>`.
