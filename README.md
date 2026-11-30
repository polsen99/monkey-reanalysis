
Code for 2026-27 rotation project with Dr. Soltani, working with data from Veselic *et al*, Cell (2025) (https://www.cell.com/cell/fulltext/S0092-8674(25)00388-5)
1. Replication of behavioral modeling from Veselic 
2. Fit and compare additive vs multiplicative models from Farashahi *et al*, Nature Human Behaviour (2019) (https://www.nature.com/articles/s41562-019-0714-3) 

### Data usage
Data used were downloaded from https://doi.org/10.5281/zenodo.15020705 on 11/25/2026.
Veselic, S. (2025). A cognitive map for value-guided choice in ventromedial prefrontal cortex [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.15020705

### Setup
```bash
uv sync
uv run nbstripout --install
```

### Status
2026-11-27: initialized

### Settings
**PT1 settings**: bounds = BOUNDS_PT1, start = START_AUTHORS + 10 uniform starts, seed = 0, L-BFGS-B
