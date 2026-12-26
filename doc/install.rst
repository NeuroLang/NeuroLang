Installing NeuroLang
====================

NeuroLang requires **Python ≥ 3.12**. The recommended way to install it is
with `uv <https://github.com/astral-sh/uv>`_ — a fast Python package manager —
or with standard ``pip``.

NeuroLang is four packages, each built on the ones before it:

``nl-expr``
   the expression engine: typed expressions, pattern-matching walkers and
   first-order logic;
``nl-core``
   relational algebra, Datalog and probabilistic Datalog;
``neurolang``
   the Datalog language, the frontends
   (:class:`~neurolang.NeurolangDL`, :class:`~neurolang.NeurolangPDL`) and
   brain regions;
``neurolang-apps``
   the ``neurolang-query`` command line, its interactive mode, the query
   assistant and the engines of predefined data.

``neurolang[apps]`` installs them all; ``neurolang`` alone installs the
library without the applications.

.. note::

   ``pip install "neurolang[apps]"`` installs the latest release published
   on PyPI. The commands below install the current ``master`` branch from GitHub
   instead, with the changes listed as *Unreleased* in the :doc:`changelog`.

.. tab-set::

   .. tab-item:: Windows

      **1. Install uv**

      Open PowerShell and run:

      .. code-block:: powershell

         powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

      Or use pip directly if you already have Python installed:

      .. code-block:: text

         pip install uv

      **2. Install NeuroLang**

      .. code-block:: text

         uv pip install "neurolang[apps] @ git+https://github.com/NeuroLang/NeuroLang.git#subdirectory=packages/neurolang"

      **3. Verify**

      Open a new terminal and run:

      .. code-block:: text

         python -c "import neurolang; print('NeuroLang installed OK')"

   .. tab-item:: macOS

      **1. Install uv**

      .. code-block:: bash

         curl -LsSf https://astral.sh/uv/install.sh | sh

      **2. Install NeuroLang**

      .. code-block:: bash

         uv pip install "neurolang[apps] @ git+https://github.com/NeuroLang/NeuroLang.git#subdirectory=packages/neurolang"

      **3. Verify**

      .. code-block:: bash

         python -c "import neurolang; print('NeuroLang installed OK')"

   .. tab-item:: Linux

      **1. Install uv**

      .. code-block:: bash

         curl -LsSf https://astral.sh/uv/install.sh | sh

      **2. Install NeuroLang**

      .. code-block:: bash

         uv pip install "neurolang[apps] @ git+https://github.com/NeuroLang/NeuroLang.git#subdirectory=packages/neurolang"

      **3. Verify**

      .. code-block:: bash

         python -c "import neurolang; print('NeuroLang installed OK')"

   .. tab-item:: From source

      Clone the repository and install its four packages in editable mode,
      in the environment ``.venv`` of the clone, with all extras and the
      development and documentation tools:

      .. code-block:: bash

         git clone https://github.com/NeuroLang/NeuroLang.git
         cd NeuroLang
         uv sync --all-packages --all-extras --no-extra embeddings

      To update your local copy:

      .. code-block:: bash

         git pull
         uv sync --all-packages --all-extras --no-extra embeddings

      Run Python in that environment with ``uv run`` or by activating it
      (``source .venv/bin/activate``).

      Verify:

      .. code-block:: bash

         python -c "import neurolang; print('NeuroLang installed OK')"


Using pip without uv
---------------------

If you prefer plain pip, which does not know that the packages come from
the same repository, name the four of them:

.. code-block:: bash

   pip install \
     "nl-expr @ git+https://github.com/NeuroLang/NeuroLang.git#subdirectory=packages/nl_expr" \
     "nl-core @ git+https://github.com/NeuroLang/NeuroLang.git#subdirectory=packages/nl_core" \
     "neurolang @ git+https://github.com/NeuroLang/NeuroLang.git#subdirectory=packages/neurolang" \
     "neurolang-apps @ git+https://github.com/NeuroLang/NeuroLang.git#subdirectory=packages/neurolang_apps"


Dependencies
------------

NeuroLang requires the following libraries (installed automatically):

* `NumPy <https://numpy.org>`_, `SciPy <https://scipy.org>`_ and
  `pandas <https://pandas.pydata.org>`_
* `nibabel <https://nipy.org/nibabel/>`_ and
  `nilearn <https://nilearn.github.io>`_ for neuroimaging data
* `PySDD <https://github.com/wannesm/PySDD>`_ for probabilistic inference
  through knowledge compilation
* `Lark <https://github.com/lark-parser/lark>`_ for the Datalog
  parser
* `rdflib <https://rdflib.readthedocs.io>`_ for ontologies
* ``typing_inspect``
* for the applications, `scikit-learn <https://scikit-learn.org>`_,
  `matplotlib <https://matplotlib.org>`_, `PyYAML <https://pyyaml.org>`_
  and `pyarrow <https://arrow.apache.org/docs/python/>`_ (for the parquet
  files of the ``neurostore`` engine)

Optional extras
---------------

.. list-table::
   :header-rows: 1

   * - Extra
     - Installs
     - Use it to
   * - ``apps``
     - ``neurolang-apps`` and the ``tui`` extra
     - use the ``neurolang-query`` command line, its interactive mode and
       the engines
   * - ``tui``
     - ``prompt-toolkit``, ``rich``, ``httpx``
     - use the interactive mode of ``neurolang-query``
   * - ``llm``
     - ``httpx``, already in ``tui``
     - use the query assistant, ``neurolang-query --ask`` and ``.ask``
       (see :ref:`install-llm`)
   * - ``mcp``
     - ``mcp``, ``httpx``, ``prompt-toolkit``, ``rich``
     - serve the interactive mode to an MCP client, ``neurolang-query
       --mcp`` (see :ref:`assistant-mcp`)
   * - ``ras-polars``
     - ``polars``, ``pyarrow``
     - use the Polars relational-algebra backend (see :doc:`performance`)
   * - ``dev``
     - ``pytest``, ``problog``
     - run the test suite

For instance, from a clone of the repository:

.. code-block:: bash

   uv sync --all-packages --extra ras-polars


.. _install-llm:

Configure an LLM for NeuroLang
------------------------------

To ask a question in English from your own machine, the assistant needs a
model to talk to, and a model is a service that most often asks for a key.
The client is ``httpx``, which the ``apps`` extra already installs, so the
configuration is a YAML file that names the provider and the environment
variable holding its key. Without that file, the example shipped with
NeuroLang is read, which names Albert, the French State's LLM service, and the
variable ``ALBERT_API_KEY``. Hence a first question needs one exported key.

.. code-block:: bash

   pip install "neurolang[apps]"
   export ALBERT_API_KEY=...        # the key of the provider you chose
   neurolang-query -i --engine neurosynth
   # then, at the prompt:  .ask Which studies mention pain?

To use another provider, copy the example of the repository, ``llm.example.yaml``
in ``packages/neurolang_apps/neurolang_apps/utils/llm``, to
``~/.config/neurolang/llm.yaml``, or point ``$NEUROLANG_LLM_CONFIG`` or
``--llm-config`` to your copy. Then set ``default_provider`` to the provider
you add or edit. A service that speaks the OpenAI API, such as OpenRouter,
needs a ``base_url``, a ``model`` and the name of its key variable, and a model
on your own machine, served by Ollama or vLLM, needs no key at all.

.. code-block:: yaml

   default_provider: openrouter
   providers:
     openrouter:
       api: openai
       base_url: https://openrouter.ai/api/v1
       api_key_env: OPENROUTER_API_KEY
       model: anthropic/claude-sonnet-5.5
       tool_calling: native
     local:
       api: openai
       base_url: http://localhost:11434/v1   # Ollama
       model: the-name-your-server-lists
       tool_calling: text

``tool_calling: native`` suits a model trained for tool calls, and ``text``
any chat model, through a Thought, Action and Observation protocol in plain text. With a Claude Code
sign-in on your machine, ``pip install "neurolang[claude]"`` and a provider
with ``api: claude-code`` and ``model: sonnet`` need no key, for your own use.

The key is never written in the file, which refuses an inline key. To check
what was read, type ``.llm`` at the prompt. The question, the descriptions of
the predicates and the rows the agent looks at go to the provider you chose,
so a model on your own machine keeps them there. The full file, the other
kinds of provider and the options of the assistant are in
:ref:`llm-configuration`.


Alternative backend
-------------------

By default NeuroLang stores relations in pandas data frames. One
alternative backend is available:

``polars``
   Backed by `Polars <https://pola.rs>`_ lazy frames. Install the
   ``ras-polars`` extra. It is experimental: for now it is neither tested nor
   benchmarked. It is usually faster on relations holding numbers
   and strings; see :doc:`performance` for details.

The former ``dask`` (dask-sql) backend has been removed; selecting it raises
a ``ValueError`` that lists the available backends.

To select a backend, either edit the ``[RAS] backend`` entry of
``packages/nl_expr/nl_expr/config/config.ini``, or call

.. code-block:: python

   from neurolang.config import config
   config.set_query_backend("polars")  # "pandas" or "polars"

**at the top of your script, before importing other NeuroLang modules.**
