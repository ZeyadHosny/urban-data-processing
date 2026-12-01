# Contributing

## Structure

- Each feature is a package in `pipeline/`:
  - `__init__.py`: re-exports the public names, one import statement per module:
    `from .implementation.<module> import <name>`.
  - `implementation/`: one module per task; no `__init__.py`.
  - `testing/`: empty `__init__.py` and one `test_<module>.py` per module.
- `pipeline/__init__.py` stays empty. In feature `__init__.py` files, list dependencies first; no circular imports.
- Config files sit in the feature folder that uses them.
- Parameters are set at the top of `run.py`.

## Code

- Import project names from feature packages only: `from pipeline.cleaning import dedupe_311_exact`.
- Never modify inputs; return new tables. Keep column and row order.
- Comments: short, clear and precise; one short line above each important step (no period), never at line ends.
- One `# Function to ...` line above each function and test helper, then this docstring:

```python
# Function to <purpose>
def name(argument):
    """
    Description:
    - <what it does>.

    Input arguments:
        argument (type): <meaning>, e.g. <example>.

    Return:
        type: <meaning> (raises ValueError if <condition>).
    """
```

## Tests

- `unittest.TestCase` classes with synthetic data only.
- One-line docstring per test: `"""<input> -> <expected result>."""`
- Run `python -m pytest` before each commit.

## Data and results

- Never commit files in `data/` (only the `.gitkeep` placeholders).
- Never commit files in `results/` (only the `.gitkeep` placeholders): `run.py` generates them locally.
