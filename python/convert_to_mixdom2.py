#!/usr/bin/env python3
"""Convert MixDom1 parameter files (.npz) to MixDom2 format.

MixDom1: ext_rates has shape (D, F) — scalar extension rate per (domain, fragment)
MixDom2: ext_rates has shape (D, F, F) — per-domain F x F fragment transition matrix

For F=1 models, the 1x1 ext matrix is just [[r]].
For F>1 models with scalar ext per fragment, initialize as diag(r_1, r_2, ..., r_F).

Full MixDom2 conversion also adds:
  - class_dist (N, F, C): class_dist[n, f, n] = 1 (domain n -> class n)
  - class_Q (C, A, A): per-class rate matrices (= per-domain in MixDom1)
  - class_pi (C, A): per-class equilibrium distributions

This allows MixDom1 models to be used with the new D×F partition
reconstruction algorithm and site-class-aware root reconstruction.

Example naming: d3f1 -> d3f1c3 (3 domains, 1 fragment, 3 classes)
"""

import sys
import numpy as np


def convert_ext_rates_v1_to_v2(ext_rates_2d: np.ndarray) -> np.ndarray:
    """Convert MixDom1 ext_rates (D, F) to MixDom2 format (D, F, F).

    Each domain's F-vector of scalar extension rates becomes an F x F
    diagonal matrix, preserving the IID fragment behavior exactly.

    Args:
        ext_rates_2d: (D, F) array of per-fragment extension probabilities.

    Returns:
        ext_rates_3d: (D, F, F) array where ext_rates_3d[d] = diag(ext_rates_2d[d]).
    """
    ext_rates_2d = np.asarray(ext_rates_2d)
    if ext_rates_2d.ndim == 1:
        # Single domain with scalar: reshape to (1, 1)
        ext_rates_2d = ext_rates_2d.reshape(1, -1)
    D, F = ext_rates_2d.shape
    ext_rates_3d = np.zeros((D, F, F))
    for d in range(D):
        ext_rates_3d[d] = np.diag(ext_rates_2d[d])
    return ext_rates_3d


def is_mixdom2_format(ext_rates: np.ndarray) -> bool:
    """Check if ext_rates is already in MixDom2 (D, F, F) format."""
    return ext_rates.ndim == 3 and ext_rates.shape[1] == ext_rates.shape[2]


def ensure_mixdom2_ext_rates(ext_rates: np.ndarray) -> np.ndarray:
    """Auto-detect and convert ext_rates to MixDom2 format if needed.

    If already (D, F, F), returns unchanged. If (D, F), converts to diagonal.
    """
    ext_rates = np.asarray(ext_rates)
    if is_mixdom2_format(ext_rates):
        return ext_rates
    if ext_rates.ndim == 2:
        return convert_ext_rates_v1_to_v2(ext_rates)
    raise ValueError(f"ext_rates has unexpected shape {ext_rates.shape}; "
                     f"expected (D, F) or (D, F, F)")


def convert_npz_file(input_path: str, output_path: str,
                     add_classes: bool = True):
    """Convert a .npz parameter file from MixDom1 to MixDom2 format.

    Converts ext_rates from (D, F) to (D, F, F) diagonal format.
    If add_classes is True (default), also adds class_dist, class_Q,
    class_pi to enable per-domain substitution classes.

    Args:
        input_path: path to MixDom1 .npz checkpoint.
        output_path: path for output MixDom2 .npz.
        add_classes: if True, add classdist tying each domain's fragment
            to its own substitution class (C=N classes).
    """
    data = dict(np.load(input_path, allow_pickle=True))

    # --- ext_rates conversion ---
    # Try multiple key names
    ext_key = None
    for k in ['ext_rates', 'r_frags', 'r']:
        if k in data:
            ext_key = k
            break

    if ext_key is None:
        print(f"No ext_rates/r_frags/r found in {input_path}, copying unchanged.")
        np.savez(output_path, **data)
        return

    old_ext = data[ext_key]
    if is_mixdom2_format(old_ext):
        print(f"{ext_key} already in MixDom2 format {old_ext.shape}.")
        if not add_classes or 'class_dist' in data:
            print("Copying unchanged.")
            np.savez(output_path, **data)
            return
    else:
        if old_ext.ndim <= 2:
            if old_ext.ndim == 1:
                old_ext = old_ext[:, None]  # (D,) -> (D, 1)
            new_ext = convert_ext_rates_v1_to_v2(old_ext)
            print(f"Converted {ext_key}: {data[ext_key].shape} -> {new_ext.shape}")
            data[ext_key] = new_ext
            # Also store as ext_matrix for partition_recon
            data['ext_matrix'] = new_ext

    # Ensure frag_weights exists
    if 'frag_weights' not in data:
        F = data[ext_key].shape[1]
        N = data[ext_key].shape[0]
        data['frag_weights'] = np.ones((N, F)) / F

    # --- Class conversion ---
    if add_classes and 'class_dist' not in data:
        # Try multiple key names for pi and S_exch
        pi = data.get('pi', data.get('dom_pis', None))
        S_exch = data.get('S_exch', data.get('dom_S_exch', None))
        if pi is not None and S_exch is not None:
            pi = np.asarray(pi)
            S_exch = np.asarray(S_exch)
            if pi.ndim == 2:
                N, A = pi.shape
            elif pi.ndim == 3:
                N = pi.shape[0]
                A = pi.shape[-1]
                pi = pi[:, 0, :]  # Take first class
            else:
                N = 1
                A = pi.shape[-1]

            F = data[ext_key].shape[1]
            C = N  # One class per domain

            # class_dist: (N, F, C) — domain n uses class n
            class_dist = np.zeros((N, F, C))
            for n in range(N):
                class_dist[n, :, n] = 1.0

            # class_Q: (C, A, A) per-class rate matrices
            # class_pi: (C, A) per-class equilibrium
            class_Q = np.zeros((C, A, A))
            class_pi = np.zeros((C, A))
            for c in range(C):
                pi_c = pi[c] / pi[c].sum()
                class_pi[c] = pi_c
                S_c = S_exch[c] if S_exch.ndim == 3 else S_exch
                # Build rate matrix: Q_ij = S_ij * pi_j, Q_ii = -sum
                Q = np.asarray(S_c) * pi_c[None, :]
                np.fill_diagonal(Q, 0.0)
                Q[np.diag_indices_from(Q)] = -Q.sum(axis=1)
                class_Q[c] = Q

            data['class_dist'] = class_dist
            data['class_Q'] = class_Q
            data['class_pi'] = class_pi
            print(f"Added classes: C={C}, class_dist {class_dist.shape}, "
                  f"class_Q {class_Q.shape}")
        else:
            print("Warning: pi or S_exch not found, skipping class conversion.")

    np.savez(output_path, **data)
    print(f"Saved to {output_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description="Convert MixDom1 checkpoint to MixDom2 format")
    parser.add_argument("input", help="Input .npz checkpoint")
    parser.add_argument("output", help="Output .npz checkpoint")
    parser.add_argument("--no-classes", action="store_true",
                        help="Skip adding class_dist/class_Q/class_pi")
    args = parser.parse_args()
    convert_npz_file(args.input, args.output, add_classes=not args.no_classes)
