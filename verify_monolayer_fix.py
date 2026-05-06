#!/usr/bin/env python3
"""Verification script for monolayer atom type fix."""

import sys
import tempfile
from pathlib import Path

# Add src to path to avoid circular import issues
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def main():
    from core.utils import get_num_atom_types, count_atomtypes, cifread
    from interfaces.atomsk import AtomskWrapper
    import ase.io as ase_io
    import numpy as np
    from typing import cast
    
    print("=" * 70)
    print("Monolayer Atom Type Fix Verification")
    print("=" * 70)
    
    # Paths
    cif_path = Path('/home/matteo/mnt/PhD/scripts/run/cif/h-MoS2.cif')
    pot_path = Path('/home/matteo/mnt/PhD/scripts/afm/h-MoS2/100x_100y/sub_aSi_tip_Si_r25/K300/potentials/h-MoS2.sw')
    
    # Read CIF and potential info
    cif_data = cifread(cif_path)
    pot_counts = count_atomtypes(pot_path, cif_data['elements'])
    total_pot_types = sum(pot_counts.values())
    
    print(f"\n1. Potential Configuration:")
    print(f"   CIF elements: {cif_data['elements']}")
    print(f"   CIF elem_comp: {cif_data['elem_comp']}")
    print(f"   pot_counts: {pot_counts}")
    print(f"   total_pot_types expected: {total_pot_types}")
    
    # Build monolayer manually to test the fix
    atomsk = AtomskWrapper()
    tmpdir = Path(tempfile.gettempdir())
    
    # Step 1: Convert CIF to unit cell
    unit_cell = tmpdir / "test_unit_cell.lmp"
    atomsk.convert(cif_path, unit_cell)
    print(f"\n2. Unit cell created: {unit_cell}")
    print(f"   Atoms in unit cell: {len(ase_io.read(str(unit_cell), format='lammps-data'))}")
    
    # Step 2: Check multiplier logic
    natoms = len(ase_io.read(str(unit_cell), format='lammps-data'))
    multiplier = 4.0  # We know this from earlier test
    
    if total_pot_types % natoms == 0:
        for i in range(int(np.sqrt(total_pot_types / natoms)) + 1, 0, -1):
            if (total_pot_types / natoms) % i == 0:
                dup_a = int(i)
                dup_b = int(total_pot_types / natoms / i)
                break
    
    print(f"   Multiplier: {multiplier}")
    print(f"   dup_a={dup_a}, dup_b={dup_b} (for type count)")
    print(f"   Combined dup factors: {dup_a}x{dup_b}")
    
    # Step 3: Orthogonalize
    ortho_cell = tmpdir / "test_ortho_cell.lmp"
    atomsk.orthogonalize(unit_cell, ortho_cell)
    ortho_atoms = ase_io.read(str(ortho_cell), format='lammps-data')
    print(f"\n3. Orthogonal cell: {ortho_cell}")
    print(f"   Atoms: {len(ortho_atoms)}")
    
    # Step 4: Single combined duplication
    final_dup = tmpdir / "test_final_dup.lmp"
    atomsk.duplicate(ortho_cell, final_dup, dup_a, dup_b, 1)
    final_atoms = ase_io.read(str(final_dup), format='lammps-data')
    print(f"\n4. After combined duplication ({dup_a}x{dup_b}x1):")
    print(f"   Atoms: {len(final_atoms)}")
    print(f"   Expected atoms: {natoms * dup_a * dup_b}")
    
    # Step 5: Apply subtype assignment
    if True:  # any(v > 1 for v in pot_counts.values())
        from core.utils import assign_position_based_subtypes
        assign_position_based_subtypes(final_dup, pot_counts)
    
    final_types = get_num_atom_types(final_dup)
    print(f"\n5. After subtype assignment:")
    print(f"   Atom types: {final_types}")
    print(f"   Expected types: {total_pot_types}")
    
    # Verification
    print(f"\n6. VERIFICATION:")
    if final_types == total_pot_types:
        print(f"   ✓ PASS: Monolayer has correct {final_types} atom types")
    else:
        print(f"   ✗ FAIL: Expected {total_pot_types} types but got {final_types}")
    
    # Cleanup
    for f in [unit_cell, ortho_cell, final_dup]:
        if f.exists():
            f.unlink()
    
    print("=" * 70)
    return 0 if final_types == total_pot_types else 1

if __name__ == '__main__':
    sys.exit(main())
