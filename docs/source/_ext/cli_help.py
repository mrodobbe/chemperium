"""Sphinx directive that inserts the ``--help`` text of a command at build time.

Two forms::

    .. cli-help:: chemperium.cli:predict_cli
       :prog: chemperium-predict

calls the entry point with ``sys.argv = [prog, "--help"]`` and captures what it prints, and::

    .. cli-help:: chemperium.inp:ArgParser
       :prog: chemperium-train
       :parser: parser

instantiates the object and formats the help of its ``parser`` attribute. ``:args:`` replaces
``--help`` with other arguments (e.g. ``score --help`` for a sub-command).
"""

import contextlib
import importlib
import io
import shlex
import sys

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective


class CliHelp(SphinxDirective):
    required_arguments = 1
    option_spec = {
        "prog": directives.unchanged_required,
        "parser": directives.unchanged_required,
        "args": directives.unchanged,
    }

    def run(self):
        module, _, name = self.arguments[0].partition(":")
        target = getattr(importlib.import_module(module), name)
        prog = self.options.get("prog", name)
        if "parser" in self.options:
            parser = getattr(target(), self.options["parser"])
            parser.prog = prog
            text = parser.format_help()
        else:
            args = shlex.split(self.options.get("args", "--help"))
            out, saved = io.StringIO(), sys.argv
            sys.argv = [prog, *args]
            try:
                with contextlib.redirect_stdout(out):
                    target()
            except SystemExit:
                pass
            finally:
                sys.argv = saved
            text = out.getvalue()
        if not text.strip():
            raise self.error(f"{self.arguments[0]} printed no help text")
        node = nodes.literal_block(text, text)
        node["language"] = "text"
        return [node]


class ConfigDefaults(SphinxDirective):
    """Table of the attributes (and default values) of a configuration object, built at build time::

        .. config-defaults:: chemperium.data.load_test_data:TestInputArguments
           :exclude: dir gmm_file
    """

    required_arguments = 1
    option_spec = {"exclude": directives.unchanged}

    def run(self):
        module, _, name = self.arguments[0].partition(":")
        obj = getattr(importlib.import_module(module), name)()
        exclude = set(self.options.get("exclude", "").split())
        rows = [(k, repr(v)) for k, v in vars(obj).items() if k not in exclude and not k.startswith("_")]

        table = nodes.table()
        group = nodes.tgroup(cols=2)
        table += group
        for width in (40, 60):
            group += nodes.colspec(colwidth=width)
        head = nodes.thead()
        group += head
        body = nodes.tbody()
        group += body
        for cells, section in ([("Key", "Default")], head), (rows, body):
            for key, value in cells:
                row = nodes.row()
                for text in (key, value):
                    entry = nodes.entry()
                    entry += nodes.paragraph("", "", nodes.literal(text, text) if section is body else nodes.Text(text))
                    row += entry
                section += row
        return [table]


def setup(app):
    app.add_directive("cli-help", CliHelp)
    app.add_directive("config-defaults", ConfigDefaults)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
