import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import numpy as np
import numpy.typing as npt


def save_ensemble_to_pdb(
    coords: npt.ArrayLike, file_path: str, res_names: list[str] | None = None
) -> None:
    """
    Save a structural ensemble to a multi-model PDB file.

    Args:
        coords: (M, N, 3) where M is ensemble size and N is atom count. Accepts
            NumPy or JAX arrays. Atoms must be ordered N, CA, C per residue, so
            N is a multiple of 3.
        file_path: Path to the output PDB file.
        res_names: List of residue names (length n_res). Defaults to ALA.

    Raises:
        ValueError: If ``coords`` is not a 3-D (M, N, 3) array, if the atom
            count is not a multiple of 3, or if ``res_names`` has the wrong
            length.
    """
    # Annotated as a plain ndarray: np.asarray infers a precise shape type that
    # older NumPy stubs reject when assigned to Biotite's coord attribute.
    coord_array: np.ndarray = np.asarray(coords)

    if coord_array.ndim != 3 or coord_array.shape[-1] != 3:
        raise ValueError(
            f"Expected coords shape (ensemble_size, n_atoms, 3), got {coord_array.shape}"
        )

    ensemble_size, n_atoms, _ = coord_array.shape

    if n_atoms % 3 != 0:
        raise ValueError(
            f"Atom count ({n_atoms}) must be a multiple of 3 for an N-CA-C backbone; "
            "coords should have shape (M, n_residues * 3, 3)."
        )

    n_res = n_atoms // 3  # N-Ca-C backbone

    if res_names is None:
        res_names = ["ALA"] * n_res
    elif len(res_names) != n_res:
        raise ValueError(
            f"Length of res_names ({len(res_names)}) must match "
            f"the number of residues ({n_res}) derived from coords."
        )

    # Create a template structure for one model
    # Atoms: N, CA, C for each residue
    atom_names = ["N", "CA", "C"] * n_res
    res_indices = []
    for i in range(n_res):
        res_indices.extend([i + 1] * 3)

    # Build biotite AtomArrayStack
    stack: struc.AtomArrayStack = struc.AtomArrayStack(ensemble_size, n_atoms)
    stack.coord = coord_array

    # Fill in metadata for the first model (metadata is shared in the stack)
    stack.chain_id = np.array(["A"] * n_atoms)  # type: ignore[assignment]
    stack.res_id = np.array(res_indices)  # type: ignore[assignment]
    stack.res_name = np.array([res_names[i - 1] for i in res_indices])  # type: ignore[assignment]
    stack.atom_name = np.array(atom_names)  # type: ignore[assignment]
    stack.element = np.array([name[0] for name in atom_names])  # type: ignore[assignment]

    # Save to file
    pdb_file = pdb.PDBFile()
    pdb_file.set_structure(stack)
    pdb_file.write(file_path)
