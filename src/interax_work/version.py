import importlib.metadata

try:
    __version__ = importlib.metadata.version("interax-openai")
except importlib.metadata.PackageNotFoundError:
    # Fallback if running from source without being installed
    __version__ = "0.3.0"
