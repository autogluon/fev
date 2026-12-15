# We cannot store __version__ in fev/__init__.py since that will introduce circular dependencies
# The version is derived from git tags at build time (hatch-vcs) and read from the installed package metadata
from importlib import metadata

try:
    __version__ = metadata.version("fev")
except metadata.PackageNotFoundError:  # imported from a source tree that was never installed
    __version__ = "0+unknown"
