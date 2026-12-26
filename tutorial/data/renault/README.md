Derived from Louis Bouvier, Guillaume Dalle, Axel Parmentier and Thibaut Vidal
(2023), [Continent-scale inventory routing instances](https://doi.org/10.5281/zenodo.8177237),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The extract selects one depot, 35 suppliers, one commodity and 19 dates,
aligns three sets of releases and requirements by date and serializes them
as JSON. All other fields come from the July 12 instance. Rows are in depot
then increasing road distance order. Plan identifiers use YYMMDD.

Run `python tutorial/data/renault/extract.py /path/to/instances.tar.gz` from
the repository root. The published archive has MD5
`5a557a2edd50bb308bf955f754b22503`.
