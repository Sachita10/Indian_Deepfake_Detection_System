# Contributing to Indian Deepfake Detection System

Thank you for your interest in contributing to the **Indian Deepfake Detection System**! We welcome contributions from researchers, machine learning engineers, developers, and open-source enthusiasts.

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Table of Contents

1. [Code of Conduct](#code-of-conduct)
2. [How Can I Contribute?](#how-can-i-contribute)
3. [Development Workflow](#development-workflow)
4. [Branching Strategy](#branching-strategy)
5. [Commit Message Guidelines](#commit-message-guidelines)
6. [Coding Standards & Formatting](#coding-standards--formatting)
7. [Pull Request Process](#pull-request-process)
8. [Reporting Issues](#reporting-issues)

---

## Code of Conduct

This project and everyone participating in it is governed by the [Indian Deepfake Detection System Code of Conduct](CODE_OF_CONDUCT.md). Please read it before contributing.

---

## How Can I Contribute?

- **Reporting Bugs**: Submit a bug report using our GitHub Issue template.
- **Suggesting Features**: Share new feature requests or enhancement proposals.
- **Improving Models**: Experiment with new backbone architectures (e.g., ConvNeXt, Swin Transformers) or dataset fine-tuning.
- **Enhancing UI/UX**: Improve the Flask frontend layout, visual heatmaps, or PDF report formatting.
- **Writing Documentation**: Clarify setup steps, write tutorials, or translate documentation.

---

## Development Workflow

1. **Fork the Repository**: Create your own copy of the repository on GitHub.
2. **Clone Locally**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/Indian_Deepkfake_Detection_System.git
   cd Indian_Deepkfake_Detection_System
   ```
3. **Set Up Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
4. **Create a Working Branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```
5. **Make Changes & Test**:
   ```bash
   python3 -m py_compile app.py utils/*.py
   python app.py
   ```

---

## Branching Strategy

We follow Git Flow principles:

- `main`: Production-ready code. Always stable.
- `feature/<description>`: New features or architecture modules.
- `bugfix/<description>`: Fixes for identified issues.
- `docs/<description>`: Documentation improvements.

---

## Commit Message Guidelines

We follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

- `feat:` A new feature (e.g., `feat: add ConvNeXt backbone model`)
- `fix:` A bug fix (e.g., `fix: resolve MediaPipe landmark overflow error`)
- `docs:` Documentation changes (e.g., `docs: update installation steps`)
- `style:` Formatting, missing semi-colons, etc.; no code change
- `refactor:` Code refactoring without changing functionality
- `test:` Adding or updating tests
- `chore:` Maintenance tasks, dependency updates, CI workflows

*Example:*
```bash
git commit -m "feat(gradcam): optimize feature layer target extraction for EfficientNet-B4"
```

---

## Coding Standards & Formatting

- Follow **PEP 8** guidelines for Python code.
- Keep function docstrings clear using Google or Sphinx docstring style.
- Maintain broad fallback compatibility for optional dependencies (e.g. Ollama LLM integration).
- Never commit hardcoded absolute system paths or database credentials.

---

## Pull Request Process

1. Ensure all syntax checks pass cleanly.
2. Update relevant documentation in `docs/` or `README.md` if introducing new functionality.
3. Open a Pull Request against the `main` branch using the provided [Pull Request Template](.github/pull_request_template.md).
4. Provide clear details on what changes were made, how to test them, and screenshots if UI changes were made.
5. Address review comments promptly. Once approved, a maintainer will merge your PR.

---

## Reporting Issues

Before opening a new issue, search existing issues to avoid duplicates. When opening an issue:

- Use the appropriate [Issue Template](.github/ISSUE_TEMPLATE/).
- Provide clear environment details (OS, Python version, PyTorch version, hardware specs).
- Include minimal reproducible code or sample input if reporting a model failure.
