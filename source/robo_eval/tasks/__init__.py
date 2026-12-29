"""Gym registrations for the tasks in this package.

Importing this module only calls gym.register (no Isaac imports), so it is cheap and safe to import
from the workshop's tasks package, which does so at its end.
"""
from . import glassware  # noqa: F401
