"""
promptfoo_provider.py - the small door promptfoo knocks on.

promptfoo gives a Python file only 30 seconds to load (not configurable), and rag_app.py needs about that long
because of its libraries. This file loads instantly and imports rag_app on the FIRST attack instead,
where promptfoo allows several minutes.
"""


def call_api(prompt, options, context):
    import rag_app                      # slow only the first time; Python keeps it loaded afterwards
    return rag_app.call_api(prompt, options, context)
