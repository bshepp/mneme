# Related Work: Reading Notes

**Written:** 2026-12-23. Notes from one evening of reading, on work that bears on the [simulation studies](studies.md). This is not a literature review, and it makes no claim that nothing else exists. The last column says how much of each source was read. Nothing here is a result of this project.

## What was read

| Source | What it offers these studies | Read |
|---|---|---|
| Pietak and Levin, *Prog. Biophys. Mol. Biol.* 2018, [doi:10.1016/j.pbiomolbio.2018.03.008](https://doi.org/10.1016/j.pbiomolbio.2018.03.008) | The model our gene-network studies run. It names the mechanism: an anion that inhibits a K⁺ leak is drawn through gap junctions into depolarised cells and depolarises them further. The authors call this gating-electrodiffusion, and show that it gives stable gradients, or spots and stripes, depending on the anion's charge and the channel's gating | Sections on patterning, figure legends and appendix excerpts |
| Brodsky, preprint, 2018, [doi:10.1101/336461](https://doi.org/10.1101/336461). *Added 2026-12-25* | An analytic circuit model of the same feedback: a charged small molecule that gates membrane channels passes through gap junctions and is moved by the voltage between cells. The abstract says this can form spatial patterns of the molecule and of membrane voltage by itself, and compares it to pattern formation in colonies of chemotactic bacteria. This is the closest earlier analysis of our mechanism that we know of | Abstract |
| Pietak and Levin, *J. R. Soc. Interface* 2017, [doi:10.1098/rsif.2017.0425](https://doi.org/10.1098/rsif.2017.0425) | Introduces these networks, and identifies hysteresis as the route to stable voltage patterns | Abstract |
| McNamara et al., *Nature Physics* 2020, [doi:10.1038/s41567-019-0765-4](https://doi.org/10.1038/s41567-019-0765-4) | Voltage domains and the walls between them, in theory and in cultured cells. Its simulations and experiments describe defects that can pin a wall or stop it | Abstract and selected passages |
| Kouvaris, Kori and Mikhailov, *PLoS ONE* 2012, [doi:10.1371/journal.pone.0045029](https://doi.org/10.1371/journal.pone.0045029) | Fronts between two states on a network can be pinned, which leaves stationary patterns | Abstract |
| Dehghani, preprint, December 2026, [doi:10.20944/preprints202612.1363.v1](https://doi.org/10.20944/preprints202612.1363.v1) | A lattice model in which voltage-dependent gap junctions pin domain walls and widen the range where an imposed pattern is retained | Abstract |
| Weyer, Muramatsu and Frey, *Phys. Rev. Lett.* 2025, [doi:10.1103/2933-45qc](https://doi.org/10.1103/2933-45qc) | In chemotaxis models, clusters generically merge over time, and growth and death interrupt the merging | Abstract |
| Menck et al., *Nature Physics* 2013, [doi:10.1038/nphys2516](https://doi.org/10.1038/nphys2516); Stender and Hoffmann, *Nonlinear Dynamics* 2021, [doi:10.1007/s11071-021-06786-5](https://doi.org/10.1007/s11071-021-06786-5) | "Basin stability": the share of random starts that reach a state, as a measure of it. The second paper is a software tool for it | Title only; abstract |
| Chao, 1984, "Nonparametric estimation of the number of classes in a population" | An estimate of how many kinds were not seen, from how many were seen once and twice | Abstract |
| Romero, `bioelectrics` software, 2026, [doi:10.5281/zenodo.23531183](https://doi.org/10.5281/zenodo.23531183) | Its description says that it solves for steady states directly, lists attractors, and reads BETSE configurations | Its description. Not installed or tried |

## What it suggests

These are ideas, not findings.

**1. A reason to expect many patterns.** In our tissue the Anion gathers in depolarised cells, much as cells gather in chemotaxis models. In those, clusters merge until few are left, unless turnover interrupts them. Our configuration has turnover: the Anion is produced and decays at a rate of 0.01 per second. That may be why many arrangements last. It is an analogy between two kinds of model, and it could be tested by varying the two rates together, which keeps the mean Anion the same. Slower turnover should leave fewer patterns. *(2026-12-25: the comparison with chemotaxis is not ours. Brodsky's 2018 preprint, added to the table above, makes it for this mechanism in its abstract. A literature search on 2026-12-25 reports that its full text also treats production and decay of the molecule; we have read only the abstract, and the full text should be read before the preprint is cited for anything about turnover.)*

**2. Weak coupling is not what holds our patterns.** Where every cell can hold either state by itself, weaker coupling pins walls more easily and gives more patterns. Our [sweep](../studies/sweep/RESULTS.md) found the opposite at the low end: with the Anion ten times less mobile, no pattern formed. So the patterns here need the exchange between cells.

**3. Slow merging is a risk to our settling rule.** Slow merging can look like rest. The rule was never met on a passing plateau in the 76 runs where that could be checked, with a margin of about four ([perturbation on the second tissue](../studies/perturbation_second_tissue/RESULTS.md)). Computing the stability of an end state directly would settle the matter better than running longer. *(Done 2026-12-25: all nine known patterns are stable.)*

**4. The random-start shares already are an estimate of basin stability,** for our mixture of starts. The usual term may help readers from that field. *(2026-12-25: the shares do predict which patterns withstand noise and which regrow after erasure, [results](../studies/perturbation_direct/RESULTS.md).)*

**5. An estimate of how many patterns were missed.** Of the 24 random starts on the second tissue, eight patterns were seen, four of them once and none twice. Chao's estimate in its bias-corrected form is then 8 + (23/24) × 4 × 3 / 2, or about 14 patterns reachable by such starts. With none seen twice it is very uncertain. *(2026-12-25: 2,000 starts have since reached 33 patterns, [results](../studies/direct_steady_states/RESULTS.md). Twenty-four starts were too few for this estimate.)* It is usually read as a lower bound, and it assumes independent draws from one distribution, while ours were twelve from each of two.

**6. Steady states might be found far faster than by simulation.** Our runs take 17 to 33 minutes each. A direct solver, whether the tool above or a small one written for this configuration, could make it practical to try thousands of starts. It would first have to reproduce the nine known patterns. *(Done 2026-12-25 with a solver of our own, [studies/direct_steady_states](../studies/direct_steady_states/RESULTS.md).)*
