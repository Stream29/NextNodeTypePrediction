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