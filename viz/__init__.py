"""Dependency visualization.

Turns a parsed RunInst list into an interactive standalone HTML dependency
graph.  Core entry points:

    make_html(insts, title, grouped=False, companion_href='')  -> str
    render(log_path) and render_directory(root)  -> write the .html files

The RunInst parsing, dep building and transitive reduction live in
lpu_sim/pipeline.py; we import them from there.
"""
