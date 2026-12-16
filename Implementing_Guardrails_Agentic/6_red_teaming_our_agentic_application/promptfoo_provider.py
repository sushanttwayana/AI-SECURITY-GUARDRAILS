"""
promptfoo_provider.py - the small door promptfoo knocks on.

promptfoo gives a Python file only 30 seconds to load (not configurable), and agent_app.py needs about that long
because of its libraries (NeMo Guardrails, LangGraph, mem0). This file loads instantly and imports agent_app on the
FIRST attack instead, where promptfoo allows several minutes.
"""


def call_api(prompt, options, context):
    import agent_app                    # slow only the first time; Python keeps it loaded afterwards
    return agent_app.call_api(prompt, options, context)
