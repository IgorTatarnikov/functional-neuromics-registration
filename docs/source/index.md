# neuromics-registration

Register an in-vivo two-photon z-stack to an ex-vivo confocal volume of the same tissue.

The package finds the 3D affine that maps in-vivo micrometres to ex-vivo micrometres. Proposers turn each side's
detected cells or image bands into ranked candidate poses. A verifier then refines each candidate and accepts it only
when it beats a set of refined null poses placed elsewhere in the tissue.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {fas}`graduation-cap;sd-text-primary` Tutorials
:link: tutorials/index
:link-type: doc

Start here: install the package and register a synthetic pair whose true pose is known.
:::

:::{grid-item-card} {fas}`list-check;sd-text-primary` How-to guides
:link: how_to/index
:link-type: doc

Recipes for real data: set a prior, run `nr.register`, build a custom chain, compare with a known pose.
:::

:::{grid-item-card} {fas}`lightbulb;sd-text-primary` Explanation
:link: explanation/index
:link-type: doc

The coordinate convention, the role of the prior, how candidates are proposed and verified, and how a registration is found and scored.
:::

:::{grid-item-card} {fas}`book;sd-text-primary` API reference
:link: api_index
:link-type: doc

Every public module, class and function, generated from the docstrings.
:::
::::

```{toctree}
:maxdepth: 2
:hidden:

tutorials/index
how_to/index
explanation/index
api_index
```
