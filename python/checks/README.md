# Checks

Standalone numerical checks of claims made in the white paper
(`tex/tkf-mixdom-whitepaper.tex`). Each runs on numpy alone, imports
nothing from `tkfmixdom`, and prints the quantities the document
quotes, so a reader can confirm a proposition without installing the
package or its JAX extra.

| Script | Checks |
|---|---|
| `linear_space_em_check.py` | The two propositions of the linear-memory Baum-Welch section: the auxiliary tangent recursion, and the checkpointed forward-backward whose block recomputation is pruned by an exact crossing bound. Also reproduces the pruning figures quoted there. |

```bash
python3 checks/linear_space_em_check.py
```
