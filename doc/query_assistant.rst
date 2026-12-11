.. _neurolang-query-assistant:

LLM Query Assistant
===================

The query assistant writes a NeuroLang Datalog query
that answers a question asked in natural language. It uses a large
language model (LLM). In the interactive mode, ``.ask`` puts the query
in the prompt, where it can be read, edited and run:

.. code-block:: text

    nl(neurosynth)> .ask Which voxels are reported by studies about decision-making?
    Asking claude-agent (sonnet, react)...
      I need to check how the term for decision-making is stored.
      → search_values(predicate='term', column='term', pattern='decision')
        Values of term.term matching 'decision': 'decision', 'decisions',
        'decision task', 'decision making', 'lexical decision'
      The term is stored as 'decision making' (with a space), so I'll use that
      constant and check the query.
      → check_query(query="ans(i, j, k) :- reports(s, i, j, k),
        mentions(s, 'decision making')")
        The query is valid.
      → run_query(query="ans(i, j, k) :- reports(s, i, j, k),
        mentions(s, 'decision making')")
        14926 rows; columns i, j, k (+11 lines)
      → final_answer(query="ans(i, j, k) :- reports(s, i, j, k), ...", ...)
        Accepted.
    ╭───────────────────────────── DATALOG query ────────────────────────────╮
    │ ans(i, j, k) :- reports(s, i, j, k), mentions(s, 'decision making')    │
    ╰────────────────────────────────────────────────────────────────────────╯
    4 LLM calls
    ... the 14926 rows of the result, as a query prints them ...
    The query is in the prompt: edit it to run it again, or press Enter to see its result again.
    nl(neurosynth)> ans(i, j, k) :- reports(s, i, j, k), mentions(s, 'decision making')
    The assistant ran this query: its result, not run again.

The ReAct agent runs its final query to accept it (``run_query`` is how it
tries one, ``final_answer`` runs the one it gives), and keeps the whole result:
it is printed right after the query, in the terminal and in the page, and
Enter on the query as it is shows it again, without running the query a
second time. Any edit, or any other input first, runs the query as usual, and
so does a result larger than 5 million cells, or ``.scope off``, which
keeps a query's rules in the session. The ICL strategy does not run its query:
Enter runs it.

From the command line, ``--ask`` prints the query, and ``--run`` also
runs it. ``--save PATH`` and ``--view`` run it too, and save its result
as a table or a NIfTI image, or show its image in the viewer (see "Saving
and viewing the results" in the Datalog tutorial):

.. code-block:: bash

    neurolang-query --engine neurosynth --ask "Which studies mention pain?" --run

While it works, a line per step is printed on the standard error: the
tool called and the start of its result. ``-v`` prints the steps in
full: the model's reasoning, the tool called with its arguments and the
first lines of its result. ``-vv`` prints the conversation with the
model instead: each request, with the messages added since the previous
one (the system prompt and the question first, then the model's last
reply and the result of its action), and each reply with its time and
tokens.

.. code-block:: text

    $ neurolang-query --engine neurosynth --ask "Which studies mention pain?" -v
      thought: The question asks for studies that mention the term 'pain'. I can use the `mentions` predicate which relates studies to terms they mention.
      → final_answer(query="ans(s) :- mentions(s, 'pain')", explanation="This query retrieves all studies that mention the term 'pain' using the mentions predicate.")
        Accepted.
    -- This query retrieves all studies that mention the term 'pain' using the mentions predicate.
    ans(s) :- mentions(s, 'pain')

The assistant needs the ``llm`` extra: ``pip install "neurolang[llm]"``.

Logic notation
--------------

The queries are written in Datalog, which is what the prompt holds and
what runs. ``.logic on`` in the REPL, or ``--logic`` with ``--ask``, also
shows each answer in logic notation: a rule reads ``head ← body``, its
variables universally quantified, with the conjuncts of the body aligned
one per line under the first; negation, disjunction and comparisons read
``¬``, ``∨``, ``≠``, ``≤``, ``≥``, a disjunction too long for a line, or of
conjunctions, one disjunct per line. A rule computing a probability,
``p(t, PROB) :- A // B``, reads ``p(t, P[A | B])``, and ``PROB`` without a
condition ``P[A]``; a probability too long for a line has ``| B`` on the
next one, under ``[``. ``PROB[A // B] = p`` (or ``MARG``) in a body, which
NeuroLang compiles into a rule of a new predicate, reads ``p = P[A | B]``
where it is used, and ``.datalog`` shows it as ``PROB[A | B] = p``:

.. code-block:: text

    ╭──────────────────────── DATALOG query ────────────────────────╮
    │ close(q, s) :- similar_study(q, s), selected_study(s)         │
    │ p(t, PROB) :- (close(q, s) & term(t, s)) // selected_study(s) │
    ╰───────────────────────────────────────────────────────────────╯
    ╭────────────────────── in logic notation ──────────────────────╮
    │ close(q, s) ← similar_study(q, s)                             │
    │             ∧ selected_study(s)                               │
    │ p(t, P[close(q, s) ∧ term(t, s) | selected_study(s)])         │
    ╰───────────────────────────────────────────────────────────────╯

``--logic`` prints the logic notation on the standard error, the
standard output keeping the Datalog query. In the REPL, ``.logic``
alone shows the assistant's last answer, or the last query run if it is
newer, in logic notation, and ``.logic on`` lists the rules of ``.idb``
and ``.datalog`` in it as well. Wherever a query is highlighted, at the
prompt, in the assistant's answers and steps, and in these listings, the
probabilistic choices of the engine, such as ``selected_study``, are in
bold red and its probabilistic facts in yellow.

Strategies
----------

Two strategies are offered. They follow the techniques of text-to-SQL
and text-to-SPARQL systems.

``icl`` (in-context learning)
    The prompt holds a reference of the language's syntax, the
    predicates of the engine and a few example questions with their
    queries. The predicates are given with their columns, their
    description in the engine configuration and their size (schema
    linking). A predicate documented in the program with a ``%%``
    block (see :ref:`datalog-doc-comments`) is given with its
    description and the names and sorts of its arguments,
    ``uncinate(x: streamline, h: hemisphere) — The uncinate
    fasciculus…``, which win over those of the configuration: the first
    paragraph of the description in the prompt and ``list_predicates``,
    all of it in ``describe_predicate``. The examples are those
    closest to the question, chosen by
    BM25 from a bank of checked examples, the ``assistant_examples`` of
    the engine's configuration, kept in
    ``packages/neurolang_apps/neurolang_apps/utils/engines/<engine>/examples.yaml``
    (see :ref:`neurolang-engine-registry`).
    An engine inherits the banks of the engines it ``extends``: the
    ``neurosynth`` and ``neurostore`` engines share that of
    ``coordinate_meta_analysis``; ``neurosynth/examples.yaml`` adds
    questions whose queries Sonnet 5.5 wrote, kept when DeepSeek gave the
    same rows or a judge accepted them, and checked on the engine; and
    ``neurostore/examples.yaml`` adds questions on its concepts, domains
    and abstracts. The guidance of the
    prompt, ``assistant_guidance``, is in ``<engine>/guidance.yaml``.

    The columns of an answer are named by the variables of its ``ans``:
    the prompt asks for names that say what they hold,
    ``ans(region, probability)`` rather than ``ans(l, p)``, and the
    examples are written so (a test checks it). When the answer is
    computed over entities the question names, such as the regions at the
    ends of a tract, these are given too, as an answer of their own: one
    named query ``ans[name](...)`` per kind of rows, as in the example of
    the ``neurosynth_iit`` bank on the cognitive tasks of the studies
    activating the regions at both ends of the left uncinate fasciculus,
    which answers ``ans[uf_end_regions](region_1, region_2, streamlines)``
    and ``ans[task_specificity](task, bayes_factor)``.

    The query the model writes is then validated on the engine. It is
    parsed, then dry-run; unknown predicates and wrong numbers of
    arguments are reported. When it fails, the formatted error is sent
    back to the model for a correction, up to ``max_repairs`` times.

``react`` (ReAct agent)
    The model reasons and calls tools:

    - ``list_predicates`` and ``describe_predicate``, which shows a few
      rows of a predicate;
    - ``search_values``, to write constants as the engine stores them,
      e.g. ``'decision making'`` for "decision-making" (entity
      resolution);
    - ``check_query``;
    - ``run_query``, which shows the number of rows and the first ones;
    - ``final_answer``, accepted only if the query passes the checks;
      given an explanation only, it answers with the query run last, which
      the model need not write again.

    The tools are called with the provider's native tool calls, or with a
    Thought / Action / Observation text protocol that any chat model can
    follow.

    The final answer is then verified by back-translation. In a request
    of its own, which does not show the question, the model says in
    English what the query returns, from the predicates, the query and
    the first rows of its answer. In another request, it judges whether
    that answers the question, as the engine's ``assistant_guidance``
    asks it to be answered. A ``no`` rejects the final answer: the
    agent gets the English reading and the reason as the observation of
    its ``final_answer``, and corrects its query. ``verify_rounds`` (1 by
    default, 0 to turn the check off) is the number of answers the check
    may reject; after them, the answer is kept with a warning. The REPL
    and ``neurolang-query --ask`` show the English reading of the query.
    With ``verify_provider: NAME``, a provider of the file, the two
    requests of the check go to that provider: a smaller model checks
    faster than the one writing the query.

    A query naming an entity by its identifier or IRI, when the entity
    has a label in a stored relation, gets a note, with the checks and
    runs of the agent, asking to name it by its label, so that the
    reader can check the query by reading it. The predicates (entity,
    label) of the labels are ``label_predicates`` (``neurolang:label``,
    ``rdf-schema:label``, ``rdfs:label`` and ``rdfs_label``, those of the
    ontologies, by default); rules are not run to find them.

With ``samples`` above 1, either strategy answers that many times, at a
temperature of at least 0.7, and the answer whose rows most of them give
is kept (self-consistency). With ``fallback_provider: NAME``, a provider
of the file, that provider answers once instead when no result is given
by more than half of the answers, or when none is valid (a single sample
asks it only when its answer fails): e.g. three DeepSeek answers, and
Sonnet when they disagree. The fallback is a step of the answer, with
the query the vote kept (``voted``), and its requests count in the usage.

The rules of the queries the assistant checks or runs are defined in a
scope that is discarded afterwards. They never stay in the session.
When you run the query put in the prompt, its rules are local to it as
well: in the REPL, the rules of a submission with a query (``ans`` or
``obtain``) are discarded after it, so that the next query can define
rules of the same names (``active``, ``seed``…) without adding to
these. ``.scope off`` keeps them in the session; rules submitted
without a query are kept in any case.

Once a query is accepted, one more request asks the model for a line
explaining each of its rules, which is written above the rule as a
comment. The query itself is the one that was checked: the model only
writes the comments, and a reply without one line per rule leaves the
query without them. The comments are ``%`` lines, which the
parser ignores, so the commented query is the one put in the prompt or
printed, and it runs as it is.
``comment_rules: false`` in the configuration leaves out this request:

.. code-block:: text

    $ neurolang-query --engine neurosynth --steps 12 --ask "Which pairs of Schaefer regions are co-activated by studies about reading?"
    % Identifies Schaefer regions activated in selected studies.
    active(l, s) :- schaefer_activated(l, s), selected_study(s)
    % Finds pairs of regions activated within the same study.
    co_active(l1, l2, s) :- active(l1, s), active(l2, s)
    % Selects the studies closest to a text.
    close(q, s) :- similar_study(q, s), selected_study(s)
    % The probability of co-activation given a study close to the text.
    p_co_active_given_close(q, l1, l2, PROB) :- co_active(l1, l2, s) // close(q, s)
    % The pairs co-activated by the studies about reading, by its Cognitive Atlas definition.
    ans(l1, l2, p) :- (l1 < l2), cogat_definition('reading', d), p_co_active_given_close(d, l1, l2, p)

Questions given as a description or a cognitive concept
-------------------------------------------------------

On the ``neurosynth`` and ``neurostore`` engines, a topic given as a
description, or a cognitive process, task or concept, is matched to the
studies by the similarity of their title and abstract to a text
(:doc:`tutorial_text_embeddings`). ``similar_study(q, s)`` holds for the
5% of the studies closest to the text ``q``, ``study_title(s, t)`` gives
their titles, and ``cogat_definition(t, d)`` the definition ``d`` of a
Cognitive Atlas concept by its lower-case label ``t``.  A question naming
a cognitive concept ("studies about working memory", "the n-back task")
without saying mention, term or word is answered with the concept's
Cognitive Atlas definition when ``cogat_term`` has its label, else with
the question's own words; ``mentions(s, t)`` is kept for the questions
about mentions, terms or words, and for the topics that are no cognitive
concept (anatomy, disorders, populations, stimuli).  Both strategies
know this from the engines' examples and guidance:

.. code-block:: text

    $ neurolang-query --engine neurosynth --ask "Which studies are about the Cognitive Atlas concept response inhibition, with their titles?"
    ans(s, title) :- cogat_definition('response inhibition', d), similar_study(d, s), study_title(s, title)

The label must be the Cognitive Atlas one: ICL writes it from the
question, and finds nothing for a concept the atlas does not have (it has
*Emotional regulation task*, a task, but no *emotion regulation*), while
the ReAct agent can look it up with ``search_values`` over ``cogat_term``.

The definition is joined in the queried rule itself, as here, or passed
to a rule taking the text as its first argument (``close(q, s) :-
similar_study(q, s), selected_study(s)``): a text joined inside another
rule is not passed on, and the query fails with an
:class:`~neurolang.exceptions.UnboundVariablesError`.  The similarities
come from the engine's text encoder, SPECTER2 by default; ``similar_study``
keeps a share of the studies rather than a threshold, so the queries do
not depend on it.

Configuration
-------------

The providers are configured in a YAML file. It is searched for in this
order:

1. the path given by ``--llm-config``;
2. ``$NEUROLANG_LLM_CONFIG``;
3. ``~/.config/neurolang/llm.yaml``;
4. the example shipped in ``packages/neurolang_apps/neurolang_apps/utils/llm/llm.example.yaml``.

.. code-block:: yaml

    default_provider: albert
    providers:
      albert:                         # Albert, the French State's LLM API
        api: openai
        base_url: https://albert.api.etalab.gouv.fr/v1
        api_key_env: ALBERT_API_KEY
        model: gemma-4-31b-it
        tool_calling: text
        requests_per_minute: 24       # the key's rate limit
      openrouter:
        api: openai
        base_url: https://openrouter.ai/api/v1
        api_key_env: OPENROUTER_API_KEY
        model: anthropic/claude-sonnet-5.5
        tool_calling: native
      anthropic:
        api: anthropic
        base_url: https://api.anthropic.com/v1
        api_key_env: ANTHROPIC_API_KEY
        model: claude-sonnet-5-5
        tool_calling: native
      claude-agent:                   # Claude Code, with its own login
        api: claude-code
        model: sonnet
    assistant:
      strategy: react        # or icl
      language: auto         # auto or datalog
      max_steps: 16
      max_repairs: 3
      few_shot_k: 6
      samples: 1
      # fallback_provider: anthropic
      temperature: 0.0
      timeout: 60
      # max_calls: 40        # the most requests to the model of a question
      preview_rows: 10
      verify_rounds: 1       # ReAct: answers back-translation may reject
      label_predicates: ["neurolang:label", "rdf-schema:label", "rdfs:label", "rdfs_label"]
      # verify_provider: anthropic   # the provider of that check
      comment_rules: true    # a comment line on each rule of the query

The ``api`` of a provider is one of:

``openai``
    The OpenAI chat completions API, spoken by OpenRouter, Albert, vLLM,
    Ollama and most open services. OpenRouter caches the prompts of
    DeepSeek and OpenAI models by itself, and those of Claude (``anthropic/``
    models) because the assistant asks it to.
``anthropic``
    The Anthropic messages API, with prompt caching: each request of the
    assistant repeats the system prompt and the conversation so far, which
    the API then reads from its cache, for five minutes, at a tenth of the
    price of input tokens or less. The line after the query counts the
    tokens read from the cache (``5 LLM calls, 40213 tokens, 31876 read
    from the cache``).  It ends with the answer's dollars, ``$0.0412``:
    those the provider tells (OpenRouter), else its tokens at the
    provider's ``price`` or at the model's at its provider in ``prices`` of
    :file:`defaults.yaml`, which are Anthropic's list prices; a cache read
    is counted at the full price, so it is an estimate.
``command``
    A local command that reads the conversation on its standard input
    and writes the reply on its standard output. ``{system}`` in its
    arguments is replaced by the system prompt.
``claude-code``
    Claude Code runs the agent, through the Claude Agent SDK (``pip install
    "neurolang[claude]"``, and Claude Code, ``claude``, installed): one
    conversation per question, with native tool calls on the engine's
    tools, which run in the REPL's process, on its engine; Claude Code's
    own tools and its settings (``CLAUDE.md``, hooks) are off. It needs
    ``model`` (an alias such as ``sonnet``, or a model name) and uses the
    sign-in you made with ``claude`` on this machine: no API key, and no
    ``api_key_env``. NeuroLang has no login of its own, run ``claude`` in a
    terminal to sign in. The CLI is run without ``ANTHROPIC_API_KEY`` and
    ``ANTHROPIC_AUTH_TOKEN``, which it would use before your sign-in, and a
    sign-in that is an API key is refused. It is for your own use, on your
    machine: Anthropic does not allow a product to offer claude.ai sign-in
    without its approval, so ``neurolang-repl-serve --users`` refuses it
    (use an API key provider there).

    It replaces the ``claude-code`` entry of the example configuration, an
    ``api: command`` provider running ``claude -p``, which is deprecated: it
    starts a process for each step, sends the whole conversation again each
    time and only speaks the text tool protocol. (``api: command`` itself,
    for any local command, stays.)

    With ``default_provider: claude-agent`` in ``llm.yaml``, the page of
    ``neurolang-repl-serve --local`` uses it too, as it uses the machine's
    configuration. The ``icl`` strategy, the comments on the rules and the
    check of the answers make one request of the same provider each.

Any provider may set ``effort``, how hard the model thinks: ``low``,
``medium``, ``high``, ``xhigh`` or ``max`` (none for ``api: command``). Left
out, the model's own default applies and nothing is sent. For ``api:
anthropic`` it is ``output_config.effort``, which only some models accept
(a model without it answers with an error); for ``api: openai``,
``reasoning_effort``, whose levels depend on the server and the model
(OpenAI's are ``low``, ``medium`` and ``high``; a Qwen behind a LiteLLM
proxy took ``xhigh``, a Mistral only ``high``) and which a server may
refuse: it says so in its error; for ``api: claude-code``, Claude Code's
own effort. ``.llm effort LEVEL`` changes it for the session.

API keys are only read from the environment variable that
``api_key_env`` names: the file rejects an inline key.

The example configuration also has ``albert-deepseek`` (DeepSeek V4
Flash on Albert), and ``openrouter-gemma`` and ``openrouter-deepseek``
(Gemma 4 31B and DeepSeek V4 Flash on OpenRouter, without Albert's daily
quotas). DeepSeek writes longer replies: its entries set
``max_tokens: 4096``.

In the REPL, ``.llm`` shows the configuration. ``.llm provider NAME``,
``.llm strategy icl|react``, ``.llm steps N`` and ``.llm effort LEVEL``
switch the provider, the strategy, the most steps of the ReAct agent
(``max_steps``) and how hard the model thinks (``.llm effort default``
gives the provider's back), and ``.llm reload`` reads the file again. ``.ask --datalog``,
``--icl``, ``--react`` and ``--steps N`` choose the language, the
strategy and the most steps for one question, as ``--steps N`` does on
the command line. Out of steps, the agent answers with the most detailed
query it ran that gave rows.

``.llm QUESTION`` is the shortcut for ``.ask --react --datalog QUESTION``:
it always writes Datalog with the ReAct agent, whatever ``.mode``, ``.llm
strategy`` and the ``strategy`` and ``language`` of the configuration, and
puts the query in the next prompt, switching the session to Datalog.
``.llm --steps N QUESTION`` gives it at most N steps. A question cannot
start with ``provider``, ``strategy``, ``steps`` or ``reload``, which
change the settings:

.. code-block:: text

    nl(neurosynth)> .llm --steps 12 Which pairs of Schaefer regions are co-activated by studies about reading?

**Refining a query.** ``.ask --refine QUESTION`` (also ``.llm --refine
QUESTION``) changes the last query for a new or extended question instead of
starting afresh. The model is given the previous question, if the assistant
was asked one, the previous query, and what happened to it: the error it
failed with, the first rows it gave, or that it gave none, and the notes of the
engine (such as a predicate with no facts or rules). It is asked to keep what is
right, correct what the outcome shows is wrong, and start again only if the new
question has nothing to do with the query. The query is the last that ran, if
one ran after the assistant's last answer (the answer, or the visitor's
correction of it); otherwise it is the assistant's last attempt, even one that
failed. Without either, the command says that there is nothing to refine. In
the browser, the *Refine* button next to *Ask* does the same. The technique is
that of the multi-turn text-to-SQL and the execution-feedback literature: an
edit of the previous query (Chain-of-Editions, CoE-SQL, arXiv 2405.02712) with
the feedback of its execution (as the refiner of MAC-SQL), which are
more reliable than a model re-reading its own answer without running it
(Huang et al., arXiv 2310.01798).

``.explain`` reads the last query that ran, whoever wrote it, in English: the
model is given the query, in its language, with the engine's predicates,
and answers with a sentence or two, printed after ``Reads as:``. It takes
no argument, and does not run the query again.

.. note::

   The question, the description of the engine's predicates, some of
   their rows and the results of the queries the agent runs are sent to
   the provider.

In the browser
--------------

The `REPL in the browser <_static/repl/index.html>`_ runs the assistant with
your own API key, which you give in the page: Anthropic, OpenAI, OpenRouter
or any server speaking the OpenAI API at the address you give (it must
accept calls from web pages). The key stays in the tab, or on the device if
you ask, and is sent to the provider and nowhere else. ``.ask`` and ``.llm``
work as in a terminal; the query they write is put in the input of the page.

The section *Assistant steps*, under the question, shows the work of the
assistant as it happens, one line per call to the model and per tool call of
the ReAct agent with the queries it tries and what they gave back, as the
terminal prints them; it is closed until you open it. A step appears when its
model reply arrives (replies are not streamed word by word), the tool call
before its result.

The code box colours the query as the terminal does, with the same
tokenizer (``query_highlight``).

.. _assistant-mcp:

From an MCP client
------------------

``neurolang-query --mcp`` serves a session of the interactive REPL to an
MCP client, such as Claude Code or Claude Desktop, over its standard input
and output. The client's model answers questions as the assistant does,
with the ReAct agent's instructions and tools (see *Strategies*), in
Datalog: the server pays for no model, and no ``llm.yaml`` provider is
needed. It needs the ``mcp`` extra (see :doc:`install`). The engine is built
while the client starts, and the first tool call waits for it; a query
given as argument or with ``--file`` runs first, in the session.

``ask``
    starts answering a question: it returns the assistant's prompt for it,
    with the Datalog syntax, the guidance of the engine and the examples
    closest to the question. The predicates are left to
    ``list_predicates``: with them, the prompt would be longer than what
    clients take of a tool's result (80,000 characters on ``neurosynth``).
    With ``brief=true`` it returns only the examples closest to the question
    and the task, for a client that has the full reply of an earlier ask in its
    context; without ``brief`` it returns it all, whatever was asked before.
    With ``refine`` set to the id of an answer (``a1``, ``a2``, ...) the task
    is to change that answer for the new question, from its query and the rows
    it gave (an answer of an earlier session too, by the id ``list_answers``
    gives); with ``refine`` set to ``last``, it is the last query run, such as
    one the user corrected and ran with ``repl``, as ``.ask --refine`` does.
``list_predicates``, ``describe_predicate``, ``search_values``, ``check_query``, ``run_query``
    are the tools of the ReAct agent. A ``check_query`` or ``run_query``
    that fails, like a ``repl`` that fails and a ``final_answer`` that is
    rejected, is a tool error (``isError``), which clients show to the model
    to correct itself; the problems of a failed ``check_query``, or of a
    ``run_query`` whose query fails the check, are also its structured content,
    ``{"problems": [{"message", "line", "column"}]}`` (the position is null
    when unknown).
``inspect``
    works as a proof assistant's goal state. It takes a query that gives no
    rows or unexpected ones and tells, for each rule in order, the rows it
    gives and, for a rule giving none, the first atom that empties its body
    (the atoms ordered so that each shares variables with the earlier
    ones): the rows of the atoms before it and the variables they share
    with it, as text and as structured content, ``{"rules": [{"rule",
    "head", "rows", "empty_at", "prefix_rows", "shared"}]}``. Comparisons,
    negations and aggregations are not cut at. It runs at most
    ``inspect_probes`` queries, within ``probe_budget`` seconds in all (the
    ``mcp:`` section of ``llm/defaults.yaml``): the first to fail or be
    stopped ends them, and the rule is said not counted, with why. It is an
    error if the query fails its check or no rule is counted.
``why``
    takes a query and one row of its result, typed as the columns of
    ``ans`` are (``["alice", 3]``, not ``["alice", "3"]``), and gives its
    derivation as an indented tree, one atom per line, with the rule
    (``rule N``, numbered as in ``inspect``, or ``rule of the engine``)
    that gives it, and below it the atoms of its body as the row fixes
    them. Answer ids are not accepted, only queries. A node beyond
    ``why_depth`` levels of rules, or once ``why_probes`` queries or the
    ``probe_budget`` are spent, or probabilistic, is ``unexplored`` and
    says why. A row not in the result is an error.
``final_answer``
    takes the query, a one-sentence explanation, a comment for each rule of
    the query and the question it answers (``question``), which
    heads the answer. It checks the answer as the agent's final answer is
    checked: a query that fails, gives no rows or has constants not in the
    data is sent back once, and comments that are not one per rule are sent
    back before the query runs. The answer is in Markdown, for the client
    to render: a heading with the question, the link to the viewer, the
    commented query in a ``datalog`` block, each result as a table, the
    links to the files and the references. An accepted answer gets an id
    and is shown
    in the session from the rows its check gave, without running again; a
    result of more than 20 million cells (a whole-brain map at 1 mm is 7
    million) is sent back to be restricted. The client receives:

    - the explanation and the query with a ``%`` comment above each rule;
    - the first 20 rows of each result, by its value (its last column of
      decimal numbers, a probability or a lift), highest first, as the
      table's heading says;
    - a glass brain (PNG) of each of its first two images, for a result of
      voxels or of regions with a value, as an image and as a file
      (``glass-brain.png``), as a client may show its model the image but
      not its user;
    - as structured content (``structuredContent``), its id, the same
      Markdown, which some clients, such as Claude Code, give their model in
      place of the text, its links and its numbers of rows;
    - the links to its files, the viewer's first, in the text, in the
      structured content and as MCP resource links, which clients may show
      as links of their own; the instructions ask the client's model to
      always give them to the user. They are kept in a folder of
      ``--results-dir`` (``~/.cache/neurolang/mcp`` by default): the
      interactive viewer of
      ``.view`` (``view.html``), the images (``result.nii.gz``), all the
      rows (``rows.csv``), the query (``query.dl``), its graph
      (``graph.html``, as ``.graph``), and the page of all the answers of
      the session, with their glass brains (``index.html``); each answer is
      kept there too (``answer.json``), for a later session to list and
      refine it. They are the user's only (as the
      ``--log`` file), and the folders of the sessions older than
      ``--keep-results`` days (7 by default; 0 keeps them) are removed when
      the server starts.
    - the references to cite NeuroLang (the sources of the engine's data
      are those of ``.credits``).
``list_answers``
    lists the answers of the session and of the earlier ones still kept,
    latest first, with their questions and viewers: after a reconnection,
    ``ask`` refines one by the id it gives (``SESSION/a1``).
``examples``
    gives the topics of the assistant's example questions on the engine,
    or the questions of one, for a user who does not know what to ask.
``status``
    tells the engine, its grid, its data, where the answers' files go,
    whether the statements are confined, and whether the engine is built
    yet (it takes a minute when the server starts).
``repl``
    runs what is typed at the prompt, statements and dot-commands, and
    returns the output and the first rows of each result (50 by default,
    500 at most), tab-separated. A query runs within the same limits of
    time and memory as the tools', in a process of its own, then is shown
    from the rows it gave. The relations and the rules it defines alone
    stay in the session (those given with a query are local to it, see
    ``.scope``).

The statements of the session are confined, as those of the users of the
REPL server: they read the engine's data and the answers' files only
(``--data-dir``, ``--results-dir``) and write no file, so that what the
client's model is led to run, by a text of the data for instance, reaches
no other file of the machine. ``--allow-dir DIR`` adds a folder they may
read, to ``.load`` or ``.image`` files of one's own, such as a map to
decode; ``--unconfined`` lifts it all. ``repl`` refuses ``.ask``, ``.llm``,
``.explain``, ``.rate`` and ``.refine``: they would run the assistant of
the machine's ``llm.yaml``, the client's model being the assistant.

The tools are annotated for the client as read-only, but ``final_answer``
and ``repl``, and as open-world if the session may reach the network.

The time and memory a query may take are those of the ``assistant``
settings of ``llm.yaml`` (``query_timeout``, ``query_memory_mb``): a query
of every voxel of the brain may need more than their default 4 GB.

The engine's MNI grid is of 2 mm unless ``--resolution`` gives another,
as the REPL server's: at its native 1 mm, ``neurosynth`` takes 12 GB instead
of 3, and a whole-brain map 76 s to answer instead of 9.

The data directory is ``~/neurolang_data`` unless ``--data-dir`` gives
another: not relative to the folder the client starts the server in,
where it would build the engine anew. The options of the server may be
kept in ``~/.config/neurolang/mcp.yaml`` (or the file of
``NEUROLANG_MCP_CONFIG``), named as the options with underscores, which
those of the command line win over; a change takes effect when the client
reconnects (``/mcp``, *Reconnect* in Claude Code), with no new
registration::

    engine: neurostore
    resolution: 2
    log: ~/neurolang-mcp.log
    allow_dir: [~/maps]

The limits of the server are written in the ``mcp:`` section of
:file:`neurolang_apps/utils/llm/defaults.yaml`, and ``mcp.yaml`` may set
any of them over it, by the same names (``max_repl_rows: 100``):
``max_rows`` and ``max_repl_rows``, the rows of each result ``repl``
returns by default and at most; ``max_cells``, the cells of a result the
session keeps; ``list_answers``, the answers ``list_answers`` gives;
``answer_rows`` and ``answer_images``, the rows and glass brains of an
answer; ``inspect_probes`` and ``probe_budget``, those of ``inspect``;
``why_depth``, ``why_probes`` and ``why_indent``, those of ``why``; and
``max_output_chars``, the characters of the text of a ``repl`` or
tool result, a longer one being cut with a note on how to narrow it (fewer
columns, a smaller ``max_rows``, ``describe_predicate``): a full
``list_predicates`` of ``neurosynth`` is not cut, and Claude Code's limit
is 25,000 tokens.

``--print-mcp-command`` prints the command that adds the server to Claude
Code, with absolute paths and the options given, and exits::

    neurolang-query --mcp --engine neurosynth --print-mcp-command

The engine is built when the server starts, so that it is ready at the
first call; ``--build-on-first-call`` builds it at the first tool call
instead, which then waits for it. ``--log FILE`` writes what the server
does to *FILE*, to follow with ``tail -f`` (MCP clients do not show what a
server prints): the build of the engine, with its time, and each tool call,
with its arguments, time and outcome, such as an answer rejected and why or
accepted with its rows, images and folder::

    12:16:40 engine neurosynth: built in 56.3 s; the answers' files in ...
    12:16:54 final_answer query=active(l, s) :- ... -> accepted a1 (ans: 400 rows; 1 images) in file:///.../a1 (13.7 s)

The `MCP Inspector <https://github.com/modelcontextprotocol/inspector>`_
runs the server and calls its tools by hand, in the browser:
``npx @modelcontextprotocol/inspector neurolang-query --mcp --engine
neurosynth``.

For Claude Code, from the clone of the repository:

.. code-block:: bash

   claude mcp add neurolang -- \
       uv run --directory "$PWD" --extra mcp \
       neurolang-query --mcp --engine neurosynth

or in the ``mcpServers`` of the client's configuration:

.. code-block:: json

   {
     "neurolang": {
       "command": "neurolang-query",
       "args": ["--mcp", "--engine", "neurosynth"]
     }
   }

.. _assistant-feedback:

Rating and correcting the answers
---------------------------------

The assistant can share its questions and answers with a feedback server,
where people mark them correct, incorrect or unsure and correct their query.
The answers, their ratings and the corrected queries are exported to train
or distil models and to grow the banks of examples.

Sharing is off by default. Turn it on in ``llm.yaml``:

.. code-block:: yaml

    feedback:
      enabled: true
      url: https://feedback.example.org   # a neurolang-feedback-server
      user: Ada                           # optional: your name on the ratings

or by setting ``NEUROLANG_LLM_FEEDBACK_URL`` to the address of the server.
The first answer of a session says that the answers are shared, and with
whom. If the server cannot be reached, a warning is printed once and the
assistant works as before.

**What is sent.** For each answer of ``.ask``, ``.llm`` or
``neurolang-query --ask``, including those without a valid query or that
failed for an error of the provider: the question; the query, its explanation, and
whether it is valid or why not; the steps of the agent (thought, tool,
arguments, and the first 1000 characters of what the tool returned); the
rows the agent saw when it ran the final query; the engine's name; the
provider's name and model; the strategy; the time, the number of LLM calls
and the tokens; the version of NeuroLang; and the optional ``user``. API
keys, the provider's address and headers, and the paths of the
configuration and the data are never sent, and the home directory is
written ``~``. The rows come from the engine, so do not share answers on
private data.

**In the REPL.** After a shared answer, its id is printed. Then:

``.rate good|bad|unsure [COMMENT]``
    Rate the last answer: correct, incorrect or unsure.
``.rate ID good|bad|unsure [COMMENT]``
    Rate the answer ID.
``.refine``
    Put the last answer's query in the prompt. Correct it and run it with
    Enter.
``.refine submit [COMMENT]``
    Check the query you last ran on the engine, preview its rows, and share
    it as the corrected query of the last answer. It is rated incorrect.
    A query that fails the check is not shared.

Without sharing, ``.refine`` still puts the last answer's query in the
prompt, and ``.rate`` appends the rating of the last answer (its question,
query, verdict and comment) as a line of JSON to :file:`ratings.jsonl`,
beside the user's :file:`llm.yaml` (``ratings`` in :file:`defaults.yaml`);
the other forms need a server.

``.help feedback`` recalls these commands. In the browser, the REPL shares an
answer only when its visitor rates it, in a Grist document (see below).

**In a Grist document.** Instead of a server, the answers can be rows of a
`Grist <https://www.getgrist.com>`_ document:

.. code-block:: yaml

    feedback:
      enabled: true
      url: https://grist.numerique.gouv.fr   # the Grist instance
      grist_doc: YOUR_DOC_ID                 # in the document's address
      api_key_env: GRIST_API_KEY             # the default
      user: Ada

The API key (in Grist, *Profile settings*, *API*) is read from the
environment variable ``api_key_env`` only; without it, a warning is printed
once and nothing is shared. The document needs a table ``Answers`` with the
columns ``time`` (date and time), ``question``, ``query``, ``valid``
(toggle), ``error``, ``explanation``, ``engine``, ``provider``, ``model``,
``strategy``, ``language``, ``rows``, ``steps`` (JSON text), ``seconds``,
``calls``, ``tokens``, ``user`` and ``client_version``, plus the review
columns ``verdict`` (choice: good, bad or unsure), ``comment`` and
``corrected_query``. Each answer is a row, its id the row's number. Flag the
rows in Grist by setting their ``verdict``, or with ``.rate`` (``good`` or
``bad`` set the ``verdict``) and ``.refine submit`` (``bad`` and the
``corrected_query``).

**Rating an answer in the browser.** After an answer of the assistant, and
after a query typed in the page, the page asks "Did this query do what you
wanted?", between the output and the result:
*Yes* sends it as ``good``, *No* asks what was wrong and sends it as ``bad``.
Nothing is sent unless it is rated. An answer is sent as the terminal shares
it; a typed query with its first rows or its error, and an empty
``question``. Either is one new row of the table ``Answers`` with its
``verdict`` and ``comment`` set. The page has no API key: Grist does not accept the
``Authorization`` header of another origin, and a key in a page is public.
The document is the one of ``feedback.json`` next to the page (``url`` and
``doc``; without a ``doc``, the page does not ask), and must let anyone add
rows, and do nothing else, in its access rules (*Access rules*, then the
table ``Answers``: for *Everyone*, create only, no read, update or delete),
so that a visitor can neither read nor change what others sent. Two rules
for the table, in this order: the condition ``user.Access == OWNER`` gives
all permissions, and a rule without a condition gives ``+C-RUD``. A visitor
who reads, changes or deletes a row is then answered "Blocked by table ...
access rules", and adding a row works.

**Running a server.** ``neurolang-feedback-server`` comes with
``neurolang-apps[llm]`` and adds no dependency: it runs on ``http.server`` and
SQLite.

.. code-block:: console

    $ export NEUROLANG_FEEDBACK_ADMIN_TOKEN=$(openssl rand -hex 16)
    $ neurolang-feedback-server --db feedback.sqlite --host 0.0.0.0 --port 8765

Its page at ``/`` lists the answers, filtered by status (``unrated`` or the
majority verdict) and engine. On the page you can rate an answer and correct
its query. A query corrected on the page is marked unchecked, because it was
not run on the engine. The API is:

* ``POST /api/answers``: post an answer;
* ``POST /api/answers/ID/feedback``: post a rating;
* ``GET /api/answers?status=&engine=&limit=&offset=``: list the answers;
* ``GET /api/export.jsonl``: export everything. It needs the header
  ``Authorization: Bearer TOKEN``, and is disabled when no token is set.

Anyone who can reach the server can post answers and ratings: there is no
login. Requests are limited in size (``--max-bytes``, 1 MB) and in rate per
address (``--rate``, 60 posts a minute). ``--cors-origin`` restricts the web
pages that may post. Put the server behind a reverse proxy with HTTPS to
publish it.

**Exporting.** Read the database directly:

.. code-block:: console

    $ neurolang-feedback-server export --db feedback.sqlite > answers.jsonl
    $ neurolang-feedback-server export --db feedback.sqlite --format examples \
          --engine neurosynth -o neurosynth_feedback.yaml

The JSON lines hold each answer with its steps and ratings, plus a
``training`` pair. That pair is the question with its best query: the latest
corrected query that was checked on the engine, or else the answer's own query
when most ratings say it is correct. ``--format examples`` writes these pairs
as a bank of examples (``assistant_examples``), one per question, ready to be
reviewed and added to an engine's ``<engine>/examples.yaml``.

Evaluation
----------

The `neurolang-text2query-bench
<https://github.com/NeuroLang/neurolang-text2query-bench>`_ repository
benchmarks the assistant in the manner of the `TEXT2SPARQL challenge
<https://text2sparql.aksw.org/latest/>`_. It asks questions on the
``neurosynth`` engine in English and French, and scores the rows of the
generated queries against those of gold queries with precision, recall
and F1.
