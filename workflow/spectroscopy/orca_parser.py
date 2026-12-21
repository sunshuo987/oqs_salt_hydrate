"""Read harmonic modes, force constants, and fundamentals from an ORCA VPT2 run."""

import re

import numpy as np

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
FREQUENCY_HEADER = re.compile(r"^\s*mode\s+frequency\b", re.IGNORECASE)
SHORT_FREQUENCY_HEADER = re.compile(r"^\s*mode\s+freq\b", re.IGNORECASE)
DISPLACEMENT_MARKER = "Computing mean and mean square displacements of normal modes"
FREQUENCY_ROW = re.compile(rf"^\s*(\d+)\s+({NUMBER})\b")
CUBIC_HEADER = "# Cubic[i][j][k] force field in 1/cm"
SEMI_QUARTIC_HEADER = "# Semi-quartic[i][j][k][k] force field in 1/cm"
FIELD_ROW = re.compile(rf"^\s*(\d+)\s+(\d+)\s+(\d+)\s+({NUMBER})\s*$")


def read_frequencies(path):
    frequencies = []
    with path.open() as output:
        in_displacement_section = False
        for line in output:
            if DISPLACEMENT_MARKER in line:
                in_displacement_section = True
            if FREQUENCY_HEADER.match(line) or (in_displacement_section and SHORT_FREQUENCY_HEADER.match(line)):
                break
        else:
            raise ValueError(f"{path}: mode frequency table is missing")
        for line in output:
            row = FREQUENCY_ROW.match(line)
            if row:
                frequencies.append(float(row[2]))
            elif frequencies:
                break
    if not frequencies or not np.isfinite(frequencies).all():
        raise ValueError(f"{path}: expected a finite mode frequency table")
    return np.asarray(frequencies)


def read_field(path, mode_count, header):
    with path.open() as output:
        for line in output:
            if header in line:
                break
        else:
            raise ValueError(f"{path}: missing {header}")
        if next(output, "").split() != [str(mode_count)] * 3:
            raise ValueError(f"{path}: {header} dimensions do not match {mode_count} frequencies")

        field = np.zeros((mode_count,) * 3)
        indices_seen = set()
        for line in output:
            row = FIELD_ROW.match(line)
            if row is None:
                break
            indices = tuple(map(int, row.groups()[:3]))
            if max(indices) >= mode_count:
                raise ValueError(f"{path}: force field index out of range: {indices}")
            if indices in indices_seen:
                raise ValueError(f"{path}: duplicate force field index: {indices}")
            field[indices] = float(row[4])
            indices_seen.add(indices)
        if not indices_seen or not np.isfinite(field).all():
            raise ValueError(f"{path}: expected a nonempty, finite {header} block")
        if header == SEMI_QUARTIC_HEADER and len(indices_seen) != field.size:
            raise ValueError(f"{path}: incomplete {header} block")
        return field


def read_cubic(path, mode_count):
    return read_field(path, mode_count, CUBIC_HEADER)


def read_vpt2_fundamentals(path, harmonic):
    """Read the mode-labelled fundamental table, checking it against the harmonic modes."""
    with path.open() as output:
        for line in output:
            if line.strip() == "Fundamental transitions [1/cm]":
                break
        else:
            raise ValueError(f"{path}: missing VPT2 fundamental transitions")
        rows = []
        for line in output:
            fields = line.split()
            if len(fields) == 4 and fields[0].isdigit():
                rows.append((int(fields[0]), float(fields[1]), float(fields[2])))
            elif rows:
                break
    if len(rows) != len(harmonic) or [row[0] for row in rows] != list(range(len(harmonic))):
        raise ValueError(f"{path}: incomplete or unordered VPT2 fundamentals")
    values = np.asarray(rows)
    if not np.isfinite(values).all() or not np.allclose(values[:, 1], harmonic, rtol=0, atol=0.001):
        raise ValueError(f"{path}: VPT2 fundamentals do not match the harmonic mode labels")
    return values[:, 2]


def get_freq_and_cubic(base):
    frequencies = read_frequencies(base.with_suffix(".out"))
    return frequencies, read_cubic(base.with_suffix(".vpt2"), len(frequencies))
