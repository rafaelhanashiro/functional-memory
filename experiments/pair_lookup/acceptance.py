"""Qualify each lookup model with the shared attention and training checks."""

from functools import partial

from scaffolds.transformer.acceptance import attention_spec, main as run_acceptance


def main(argv=None):
    run_acceptance(partial(attention_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
