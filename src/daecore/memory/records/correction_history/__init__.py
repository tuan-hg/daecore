"""What replaced what: how corrections, undos and readoptions are recorded and read.

A correction retires one or more memories and may name a replacement; an undo
cancels it; a readoption brings a retired memory back. The modules here are the
one place that reads and writes the facts those decisions keep.
"""
