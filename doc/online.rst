.. _online:

NeuroLang Online, as a Guest
============================

On a NeuroLang server that admits guests and gives them an assistant, such as
the public one, a question in English is enough to query the data of an
engine, and no account, installation or key is needed.
This page follows a guest from the login page to an answer that they can read,
edit and check, and says what a guest is limited to. The public server is
https://neurolang.inria.fr, and :doc:`repl_server` tells how to run one.

.. contents:: On this page
   :local:
   :depth: 1


Coming in
---------

To start, a visitor presses *Continue as a guest* on the login page, which
shows the welcome text of the server, if it has one, above its form. The guest
comes in under a name of their own, with a session for each tab of their
browser, and, if the server offers several engines, picks one at the top of
the page, such as Neurosynth for the studies of the literature. Hence the
first question needs only an engine and the words of the question.


Asking
------

To ask, the guest writes the question in the box *Ask in English*, above the
code, and presses *Ask*, or ``Enter`` (``Shift`` and ``Enter`` add a line). The
questions and their queries are then shown as a chat, where a reply, such as
*only in the left hemisphere*, refines the query, and *New question* starts
over. The server answers with the assistant that its operator gave the guests,
and the guest gives no key; on a server that gave them none, the guest gives a
key of their own in the page. The assistant is an agent, not a translator of
sentences: it reasons about the question, calls its tools on the engine, and
hands in a query only after it has run it.

The steps of a question are shown in *Assistant steps*, under the question.
The agent looks up how a term is stored in the data, as ``search_values`` does
for ``decision making``, writes a query, checks it with ``check_query``, and
runs it with ``run_query``. It then hands the query in with ``final_answer``,
and the page puts the query in the code box and prints
its result. The steps are those of :doc:`query_assistant`, which shows a whole
run in a terminal. Hence a guest can read how the agent reached the query
before trusting it.


Reading and editing the answer
------------------------------

An answer is a Datalog query, and it is the thing to check, not the table
below it. ``.explain`` reads the last query that ran in English, whoever wrote
it. The query stays in the code box to edit and run again, and *Past questions* keeps
each question with the query it gave.

To read the query itself, the first walkthrough of :doc:`tutorial` is the place to start, and :doc:`tutorial_datalog`
covers the language. Hence a guest who asked in English can leave knowing a
query that they can run again, in a terminal or in Python, as
:doc:`tutorial_python` shows.


What a guest is limited to
--------------------------

To keep one shared server fast for everyone, a guest is limited in a few ways,
whose values the operator of the server sets: :ref:`repl-server-guests` lists
them, and :doc:`query_assistant` the time and memory of the agent's queries.
A guest has two tabs at most by default and no account page, and the login
ends when they log out, after some days, and when the server restarts, so that
a guest who comes back is a new guest. Where the server admits sign-in with ORCID, a guest who has asked a few
questions finds under each answer a link to sign in and ask for an account.

To use an agent of one's own, see :ref:`repl-server-mcp-clients`.
