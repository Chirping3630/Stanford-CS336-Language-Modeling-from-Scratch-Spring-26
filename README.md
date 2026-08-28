# CS336: Language Modeling from Scratch

My solutions to the assignments for [Stanford CS336](https://stanford-cs336.github.io/spring2026/)
(Spring 2026), worked through as self-study.

Each assignment lives in its own directory and keeps the upstream starter
repository's history, so staff fixes can still be merged in.

| # | Assignment | Status |
|---|------------|--------|
| 1 | [`assignment1-basics`](assignment1-basics) — BPE tokenizer, Transformer LM, training loop | In progress |
| 2 | `assignment2-systems` | Not started |
| 3 | `assignment3-scaling` | Not started |
| 4 | `assignment4-data` | Not started |
| 5 | `assignment5-alignment` | Not started |

## Layout

Assignments are vendored with `git subtree`. To pull upstream updates for one:

```sh
git subtree pull --prefix=assignment1-basics \
  https://github.com/stanford-cs336/assignment1-basics main --squash
```

Each assignment manages its own environment with [uv](https://docs.astral.sh/uv/):

```sh
cd assignment1-basics
uv run pytest
```

## Note on solutions

These are my own implementations, published for reference. If you are taking
the course, write your own first — that is the entire point of it.
