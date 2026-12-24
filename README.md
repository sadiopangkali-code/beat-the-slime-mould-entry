# Beat the slime mould — entry

Designs a railway from population cells and peaks only. One recipe for every
city, deterministic (fixed seeds, step counts), no internet, no stored networks.

## How it works

1. **Hubs**: population-weighted k-means over the 1 km people cells places
   Steiner hubs; candidate track is the Delaunay triangulation plus
   k-nearest links and peak-to-peak chords.
2. **Grow**: starting from the peak minimum spanning tree, greedily add the
   link with the best value per km, where value rewards newly covered
   population (within 1 km of track), mean peak-to-peak detour reduction,
   and bridge-km eliminated (track whose single break strands a peak).
3. **Prune + local search**: remove links that keep all safety targets,
   shortcut degree-2 hubs, swap long links for shorter ones, and relocate
   hubs toward their neighbours with exact re-evaluation.
4. **Adaptive safety targets**: coverage / detour / cut-off targets follow
   urban form (population-weighted radius): compact cities get stricter
   targets than sprawling ones. Detour is guarded on central/dense peak
   subsets as well as all peaks, since counted peaks tend to be central.
5. **Multi-start**: twelve hub-count/seed/weight configurations run and the
   shortest feasible network wins.

Run: `python entry.py city.json network.json` (numpy + scipy only).
