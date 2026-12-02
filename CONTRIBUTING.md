# Contributing to Chemperium

Thank you for your interest in contributing to Chemperium! This document provides guidelines and instructions for contributing.

## Getting Started

### Development Setup

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/chemperium.git
   cd chemperium
   ```

3. Create a virtual environment:
   ```bash
   conda create -n chemperium-dev python=3.11
   conda activate chemperium-dev
   ```

4. Install in development mode with test dependencies:
   ```bash
   pip install -e ".[test]"
   ```

5. Install pre-commit hooks (optional but recommended):
   ```bash
   pip install pre-commit
   pre-commit install
   ```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src/chemperium --cov-report=term-missing

# Run specific test file
pytest tests/test_core.py -v
```

### Code Style

We use [ruff](https://github.com/astral-sh/ruff) for linting and formatting:

```bash
# Check for issues
ruff check src/

# Format code
ruff format src/

# Fix auto-fixable issues
ruff check --fix src/
```

We use [mypy](https://mypy.readthedocs.io/) for type checking:

```bash
mypy src/
```

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in [Issues](https://github.com/mrodobbe/chemperium/issues)
2. If not, create a new issue with:
   - A clear, descriptive title
   - Steps to reproduce the bug
   - Expected vs actual behavior
   - Python version and OS
   - Relevant error messages or logs

### Suggesting Features

1. Check existing issues for similar suggestions
2. Create a new issue describing:
   - The problem you're trying to solve
   - Your proposed solution
   - Any alternatives you've considered

### Submitting Pull Requests

1. Create a new branch from `master`:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes:
   - Follow the existing code style
   - Add tests for new functionality
   - Update documentation as needed
   - Add docstrings with type hints

3. Run tests and linting:
   ```bash
   pytest tests/ -v
   ruff check src/
   mypy src/
   ```

4. Commit your changes:
   ```bash
   git commit -m "Add feature: description of changes"
   ```

5. Push to your fork:
   ```bash
   git push origin feature/your-feature-name
   ```

6. Open a Pull Request on GitHub

### Pull Request Guidelines

- Keep PRs focused on a single feature or fix
- Include tests for new functionality
- Update CHANGELOG.md under `[Unreleased]`
- Ensure CI passes before requesting review
- Write clear commit messages

## Code Guidelines

### Python Style

- Follow [PEP 8](https://pep8.org/) conventions
- Use type hints for function arguments and return values
- Write docstrings in [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)
- Keep functions focused and under 50 lines when possible

### Documentation

- Add docstrings to all public functions and classes
- Include examples in docstrings for complex functions
- Update README.md for user-facing changes

### Testing

- Write tests for all new functionality
- Aim for high coverage on critical paths
- Use pytest fixtures for shared test setup
- Name tests descriptively: `test_function_name_condition_expected_result`

## Questions?

Feel free to open an issue for any questions about contributing.
