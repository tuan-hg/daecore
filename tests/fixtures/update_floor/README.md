# The oldest release that updates start from

`release-custody-<version>.json.xz` is the custody manifest that release was published with. CI updates
from that release to every new build, and GitHub deletes the original after 90 days. The packages it
names stay on PyPI, where `scripts/release_run.py update-baselines` fetches them by digest.

To raise the floor, change `UPDATE_FLOOR` in `scripts/release_run.py`. Within 90 days of that release,
download `release-custody` from its rehearsal, compress `release-custody.json` with `xz -9` and replace
the file here.
