"""Tamper detection and cryptographic assurance proofs.

Import each owner directly. Reading the breach sentinel must not initialize
proof construction while another startup worker is importing that owner.
"""
