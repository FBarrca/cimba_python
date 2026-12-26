# Regional teaching data

[Continent-scale inventory routing instances](https://doi.org/10.5281/zenodo.8177237)
by Louis Bouvier, Guillaume Dalle, Axel Parmentier and Thibaut Vidal (2023),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The adapted data in [region.json](region.json) retain that license. No endorsement
by the authors is implied.

From the project root, with the tutorial environment active, download and
verify the 83,159,324-byte archive, then unpack it outside the checkout.

```sh
work=$(mktemp -d)
curl -fL https://zenodo.org/api/records/8177237/files/instances.tar.gz/content -o "$work/instances.tar.gz"
echo "5a557a2edd50bb308bf955f754b22503  $work/instances.tar.gz" | md5sum -c -
tar -xzf "$work/instances.tar.gz" -C "$work"
python -m tutorial.renault.extract "$work/instances"
```

The extract restricts snapshot 210526 to depot 90016100 and packaging type
BAC-O-6423. Of 613 supplier codes, 238 have a positive sum of planned requests
for this type. Order those 238 by directed kilometres from the depot, breaking
ties by numeric supplier code. Keep the first 35 and append the depot last.
Codes distinguish co-located points. Site data, dated quantities, limits, route
matrices and tariffs come from that snapshot. For the simulation, all releases
of this packaging type are assigned to the selected region. The dataset does
not establish dedicated supply or historical assignments.

The two earlier panels aggregate repeated rows by old quantity, previous
day's revision, new quantity and multiplicity. For each adjacent pair of
snapshot folders within a partition, match suppliers within 200 outbound
kilometres in both snapshots by code and join on calendar date. Use only
rows with a preceding common day. Training uses folders and service dates
before 1 April 2021. Validation uses both from 1 April to 25 May inclusive.
Treat six-digit folder names as YYMMDD vintages, an assumption about ordering.
No timestamp establishes when a dispatcher learned a revision. The windows
overlap within each partition, so these rows are dependent. Newer plans are
proxies for revised requirements, with no evidence of actual consumption.

The `prior` block uses snapshot 210520 for the same site codes. It contains
the older plan (including its forecast tail), the first seven days of
releases and the corresponding limits. Extraction checks that lanes,
starting quantities, tariffs and loading data agree. The simulation uses
May 20–26 as a deterministic initialization period. No May 27 or later
release is taken from this block. Only the earlier plan informs pre-positioning.
The reconstructed balances are hypothetical.

The `network` block totals the planned release (`release.csv`, every depot)
and requirement (`demand.csv`, every supplier) of the type in snapshot
210526: 10,529 and 10,587 units from 14 depots and 238 suppliers. The model
gives the region the same release-to-demand ratio (`data.SHARE`, 86.94% of
the depot's daily release). Extraction also checks that every per-day file
of a selected site uses the plan's dates, as the reference reader does.
