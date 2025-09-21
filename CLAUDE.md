## Type Checking

```bash
ty check --exclude reference
```

Ensure type checking passes after every edit by running the above command.

## Dependency Management

```bash
uv run <script>
```

```bash
uv sync
```

```bash
uv add <package>
```

Use `uv` whenever possible, avoid using `pip` or `python` directly.

## Type Safety

Use strict type annotations.

Avoid using `Any` and `Dict` whenever possible.

Never use `hasattr` and `getattr` anywhere.

Use Pydantic models whenever possible.

## No mock

Mocking is strictly forbidden.

## Project Organization

### Code Organization

All code MUST be properly organized:

- **All source code** must be placed under `src/` directory
- **Each milestone/module** should have its own package under `src/`
- **Demo scripts** should be in `src/demos/`
- **Never place Python files in the root directory**

Example structure:
```
src/
├── milestone1/     # Package for milestone 1
├── milestone2/     # Package for milestone 2
├── milestone3/     # Package for milestone 3
├── demos/          # Demo and example scripts
└── dsl_model/      # Shared modules
```

### Resource Files

All non-code resources MUST be organized:

- **Training data** goes in `resources/training_data/`
- **Model files** go in `resources/models/`
- **Exported models** go in `resources/exports/`
- **Never place data files in the root directory**
- **Never place data files in src/ directories**

Example:
```
resources/
├── training_data/  # .json, .pkl, .csv files
├── models/        # .pt, .pth checkpoint files
└── exports/       # .onnx exported models
```

### File Generation Rules

When generating files:

1. **Code files**: Always place in appropriate `src/` subdirectory
2. **Data files**: Always place in appropriate `resources/` subdirectory
3. **Temporary files**: Should be cleaned up after use
4. **Test files**: Use `resources/` with clear test_ prefix
5. **Never generate files in root directory**

### CLI Output Paths

When CLIs generate output files:

- Default output should go to `resources/` subdirectories
- Allow users to override with explicit paths
- Use relative paths from project root