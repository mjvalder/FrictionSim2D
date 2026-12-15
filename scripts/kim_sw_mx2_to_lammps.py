#!/usr/bin/env python
"""Convert an OpenKIM SW_MX2 model to a LAMMPS sw/angle/table potential.

The OpenKIM SW_MX2 driver (MD_242389978788_001) cuts its three-body term off
where the two neighbours are farther apart than ``cutoff_jk``; LAMMPS ``sw``
has no such term. This writes the model as an ``sw/angle/table`` file plus
its angle table (see :mod:`frictionsim2d.potentials.kim_sw_mx2`).

Usage::

    python scripts/kim_sw_mx2_to_lammps.py MODEL.params OUT.sw --r0 2.4402 \\
        --header "Stillinger-Weber potential for MoS2 (Author et al. 2017)" \\
        --header "OpenKIM MO_..._000, driver MD_242389978788_001"

``--r0`` is the model's own equilibrium M-X bond length (A), from relaxing
the monolayer with the KIM model; it places the one-sided angle cutoff.
Needs LAMMPS 19 Nov 2024 or newer to run the result.
"""
import argparse
import sys

from frictionsim2d.potentials import kim_sw_mx2


def main(argv=None) -> int:
    """Parse the arguments and write the converted files."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n', 1)[0])
    parser.add_argument('params', help='the KIM SW_MX2 .params file')
    parser.add_argument('out', help='the .sw file to write; the table goes next to it')
    parser.add_argument('--r0', type=float, required=True,
                        help="the model's equilibrium M-X bond (A)")
    parser.add_argument('--header', action='append', default=[],
                        help='a comment line for the top of the file (repeatable): '
                             'name the model, its citation and its OpenKIM ID')
    parser.add_argument('--table-name', default=None,
                        help='the angle-table file name (default <stem>.angle.table)')
    args = parser.parse_args(argv)
    if not args.header:
        parser.error('give at least one --header line naming the model and its source')
    sw, table = kim_sw_mx2.write_lammps(args.params, args.out, args.r0,
                                        '\n'.join(args.header), args.table_name)
    print(f'wrote {sw}\nwrote {table}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
