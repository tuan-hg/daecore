"""Attach the agent-facing guide before guards capture a tool's declaration."""


def described_by(description):
    def describe(tool):
        tool.__doc__ = description
        return tool
    return describe
