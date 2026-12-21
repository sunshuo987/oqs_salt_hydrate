"""Read the archived Hessians and ORCA reference force fields."""

import numpy as np

from ..config import native_cluster_directory
from .orca import read_xyz
from .orca_parser import get_freq_and_cubic, read_vpt2_fundamentals
from .levels import fundamental_gaps, read_system_quartic
from .geometry import tagged_water_indices, unit


def hessian_sections(path):
    return {
        part.splitlines()[0]: part.splitlines()[1:]
        for part in path.read_text().split('$') if part.strip()
    }

def read_matrix(section):
    rows = [row.split() for row in section if row.strip() and not row.lstrip().startswith('#')]
    shape = tuple(map(int, rows[0]))
    nrows = shape[0]
    ncols = shape[-1]
    matrix = np.zeros((nrows, ncols))
    for index in range(1, len(rows), nrows + 1):
        columns = list(map(int, rows[index]))
        for row in rows[index+1:index+1+nrows]:
            matrix[int(row[0]), columns] = list(map(float, row[1:]))
    return matrix

def hessian(path):
    sections = hessian_sections(path)
    frequencies = np.array([
        float(row.split()[1]) for row in sections['vibrational_frequencies'][1:]
        if row.strip() and not row.lstrip().startswith('#')
    ])
    modes = read_matrix(sections['normal_modes'])
    atoms = [row.split() for row in sections['atoms'][1:] if row.strip()]
    coords = np.array([list(map(float, row[2:5])) for row in atoms])
    masses = np.array([float(row[1]) for row in atoms])
    return frequencies, modes, coords, masses

def force_matrix(path):
    return read_matrix(hessian_sections(path)['hessian'])


def reweight_oh(path, reference_masses):
    frequencies, _, _, masses = hessian(path)
    matrix = force_matrix(path)
    def highest(atom_masses):
        scale = np.repeat(np.sqrt(atom_masses), 3)
        return np.sqrt(np.linalg.eigvalsh(matrix / scale[:,None] / scale[None,:])[-1])
    return float(frequencies[-1] * highest(reference_masses) / highest(masses))


def mode_characters(path, *, geometry):
    freq,vec,xyz,mass=hessian(path)
    o,d=tagged_water_indices(read_xyz(geometry))
    scale=np.repeat(np.sqrt(mass),3)
    weighted=vec*scale[:,None];weighted/=np.maximum(np.linalg.norm(weighted,axis=0),1e-30)
    a,b=xyz[0]-xyz[o],xyz[d]-xyz[o];ua,ub=unit(a),unit(b)
    bend=np.zeros_like(xyz);bend[0]=(ub-(ua@ub)*ua)/np.linalg.norm(a);bend[d]=(ua-(ua@ub)*ub)/np.linalg.norm(b);bend[o]=-bend[0]-bend[d]
    od=np.zeros_like(xyz);od[d]=ub;od[o]=-ub
    oh=np.zeros_like(xyz);oh[0]=ua;oh[o]=-ua
    return np.array([abs(unit(g.ravel()/scale)@weighted)**2 for g in (bend,od,oh)])

def mode_indices(path, *, geometry):
    return mode_characters(path, geometry=geometry).argmax(axis=1).tolist()

def read_field(candidate,salt,*,folder=None):
    folder=folder or native_cluster_directory(candidate,salt)/'vpt2'
    base=folder/'vpt2'
    h,c=get_freq_and_cubic(base)
    freq,vec,xyz,mass=hessian(base.with_suffix('.hess'))
    ix=mode_indices(base.with_suffix('.hess'), geometry=folder.parent/'opt.xyz')
    modes=[int(np.argmin(abs(h-freq[i]))) for i in ix]
    assert len(set(modes))==3 and all(abs(h[j]-freq[i])<.01 for i,j in zip(ix,modes))
    quartic=read_system_quartic(base,len(h),modes)
    field=(h[modes],c[np.ix_(modes,modes,modes)],quartic)
    gaps,weights=fundamental_gaps(*field[:2],8,field[2])
    result=dict(candidate=candidate,salt=salt,modes=modes,harmonic_cm=float(h[modes[-1]]),fundamental_cm=float(gaps[-1]),anharmonic_shift_cm=float(gaps[-1]-h[modes[-1]]),oh_weight=float(weights[-1]),full_negative_modes=int(sum(freq<0)))
    if not any(freq[6:]<0) and not (folder/'reduced_native_scope.json').exists():
        result['native_vpt2_cm']=float(read_vpt2_fundamentals(base.with_suffix('.out'),h)[modes[-1]])
    return result,field
