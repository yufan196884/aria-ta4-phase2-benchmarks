# Integrating this standalone repository later

The main ARIA TA4 repository does not currently exist, so there is nothing to fork or target with a pull request yet.

## Recommended approach: integrate under a dedicated subdirectory

Once the main repository exists, a maintainer can import this repository under a distinct path to avoid collisions with root-level README, configuration, and package names:

```bash
# Run from a clean clone of the new MAIN repository.
git remote add yufan-phase2 https://github.com/yufan196884/aria-ta4-phase2-benchmarks.git
git fetch yufan-phase2
git subtree add --prefix=contributors/yufan/phase2 yufan-phase2 main --squash
```

This produces one combined import commit (using `--squash`) in the main repo. The main repo's maintainers can then move reusable modules into shared paths in a later PR.

For preserving the full independent history instead, discuss a non-squashed subtree import or dedicated integration branch with the main repo maintainers. If the main repo defines a different layout, adapt the prefix appropriately.

## Before integration

- Ensure dependencies and paths are portable.
- Document engine and task setup clearly.
- Keep secrets, datasets, weights, and large output files out of Git.
- Coordinate package names, config conventions and results schema with the main repository.
