from physics_constants import m_e, alpha
import numpy as np
import astropy.units as u

def choose_screening(screening: str):
    if screening in ['TF', 'TF Si', 'MTF', 'MTF Si']:
        return ThomasFermi
    elif screening in ['TF Ge','MTF Ge']:
        return ThomasFermiGe
    elif screening in ['Lindhard', 'Si Lindhard']:
        return Lindhard
    elif screening in ['Lindhard Ge']:
        raise NotImplementedError('Lindhard screening not implemented for Ge.')
    else:
        raise KeyError(f'Invalid dielectric screening option specified: {screening}')


#Modified Thomas-Fermi model for Si and Ge
def ThomasFermi(E, q, material='Si'):
    """
    Returns the "modified Thomas-Fermi" dielectric function, i.e. the model from Cappellini et al., https://link.aps.org/doi/10.1103/PhysRevB.47.9892
    Inputs:
        E: (N_E, ) np.ndarray: energy in eV
        q: (N_q, ) np.ndarray: momentum in eV (not in ame!!)
        material: str: 'Si' or 'Ge'
    Output:
        eps_MTF: (N_q, N_E) np.ndarray: MTF dielectric function (only has real part)
    """
    E_mesh, q_mesh = np.meshgrid(E, q)

    if material == 'Si':
        eps0 = 11.3
        tau = 1.563 
        E_plasmon = 16.6 *u.eV
        q_TF = 4.13e3 * u.eV
    elif material == 'Ge':
        eps0 = 14.0
        tau = 1.563 
        E_plasmon = 15.2 * u.eV
        q_TF = 3.99e3 *u.eV
    else:
        raise KeyError('Thomas-Fermi model of the dielectric function is only implemented for Si and Ge.')

    eps = 1 + ( 1/(eps0-1) + tau*(q_mesh/q_TF)**2 + q_mesh**4/(4*m_e**2*E_plasmon**2) - (E_mesh/E_plasmon)**2 )**(-1)
    return eps

def ThomasFermiGe(E, q):
    return ThomasFermi(E, q, material='Ge')

#Lindhard model for Si
def Lindhard(E, q, fp=0.1):
    """
    Returns the Lindhard dielectric function
    Inputs:
        E: (N_E, ) np.ndarray: energy in eV
        q: (N_q, ) np.ndarray: momentum in eV (not in ame!!)
        fp: float: plasmon peak width - 0.1 is recommended for Si
    Output:
        eps_Lindhard: (N_q, N_E) np.ndarray: Lindhard dielectric function
    """
    VCell = 5.209e-9
    nValence = 8
    mElectron = m_e.value
    E, q = E.value, q.value

    E_mesh, q_mesh = np.meshgrid(E, q)

    def plog(x):
        with u.set_enabled_equivalencies(u.dimensionless_angles()):
            return np.log(np.abs(x)) + 1j*np.angle(x)
        
    ne = nValence/VCell
    kF = (3*np.pi**2*ne)**(1./3.)
    omp = np.sqrt(4*np.pi*alpha*ne/mElectron)
    vF = kF/mElectron
    Gp = fp*omp
    Qp = q_mesh/(2*kF) + (E_mesh + 1j*Gp)/(q_mesh*vF)
    Qm = q_mesh/(2*kF) - (E_mesh + 1j*Gp)/(q_mesh*vF)
    factor1 = 3*(omp**2)/(q_mesh**2)/(vF**2)
    factor2 = 0.5 + kF/(4*q_mesh)*(1-Qm**2)*plog((Qm+1)/(Qm-1)) + kF/(4*q_mesh)*(1-Qp**2)*plog((Qp+1)/(Qp-1))
    return 1 + factor1*factor2
