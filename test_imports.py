"""Quick import test to verify the project structure is correct."""
import sys
sys.path.insert(0, '.')

# Test all imports
from src import (
    agent,
    knowledge_indexer,
    pipeline,
    response_formatter,
    tool_registry,
)
import main

print("All imports successful!")
print("Project structure is valid.")