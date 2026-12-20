# Devlog

## 2026-12-08 — Módulo 0 completado

**Qué hice**
- Repositorio con licencia MIT, paquete `cosmoweb` con uv y layout `src/`.
- ruff, mypy, pytest con cobertura y pre-commit.
- CI en GitHub Actions (Python 3.12 y 3.13) y regla que protege `main`.
- Módulo `units` con tests, CLI con Typer y documentación con Zensical
  publicada en GitHub Pages.

**Qué me bloqueó**
- Crear una rama desde otra sin fusionar: tras el squash de `feat/units`,
  `feat/cli` llevaba commits duplicados. Lo resolví con
  `git rebase --onto origin/main <commit>`.
- Conflicto en `uv.lock`: no se edita a mano, se regenera con `uv lock`.
- pre-commit aborta el commit cuando corrige un fichero: hay que volver a
  hacer `git add` y repetir.
- GitHub Pages no publica hasta activar Source = GitHub Actions.

**Lecciones**
- Cada rama nueva sale de `main` actualizada, y solo después de fusionar
  la anterior.
- Antes de commitear: `git branch --show-current` y `git status`.

**Siguiente paso**
- Módulo 1: clase `Cosmology` con H(a) y Ω_m(a), y sus tests.
