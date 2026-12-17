"""Tests use their own collection prefix, so they never touch the real data."""
import os

os.environ["COLLECTION"] = "pytest"
