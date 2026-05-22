import numpy as np
from scipy.integrate import simpson
from scipy.special import erf
from typing import Optional
import astropy.units as u
from physics_constants import c, m_e
from dielectric_function import DielectricFunction
from screening_models import choose_screening


class DarkMatterModel:
    """Class containing Dark Matter parameters.
    
    Parameters
    ----------
    m_X : float
        Dark Matter particle mass in eV.
    sigma_e : float
        Reference cross section in cm^2.
    mediator : str
        Either "heavy" or "light".
    velocity_dist : str
        Either "SHM", "SRDM" or "Custom".
    
    Attributes
    ----------
    v0 : float
        The average velocity for the Dark Matter halo (in km/s).
    vEarth : float
        The Earth's velocity (in km/s).
    vEscape : float
        The escape velocity (in km/s).
    rhoX : float
        The Dark Matter density in the solar system (in GeV/cm^3).
    """

    # Standard Halo Model
    v0 = 238. * u.km / u.s
    vEarth = 250.2 * u.km / u.s
    vEscape = 544.0 * u.km / u.s
    rhoX = 0.3 * u.GeV / u.cm**3

    def __init__(self, m_X: float, sigma_e: float, mediator: str, 
                 velocity_dist: Optional[str] = None):
        
        self.m_X = m_X * u.eV
        self.sigma_e = sigma_e * u.cm**2
        self.mediator = mediator
        self.velocity_dist = velocity_dist
        
    def get_eta(self, q, E):
        
        # Truncated Maxwell-Boltzmann
        if self.velocity_dist == 'MB':
            return get_eta_MB(q, E, self)
        
        else:
            raise NotImplementedError


def get_eta_MB(q, E, dm_model: DarkMatterModel):
    """
    Calculates the integrated Maxwell-Boltzmann distribution eta(v_{min}(q,E)).
    Inputs:
        q: (N_q,) np.ndarray: momentum in eV
        E: (N_E,) np.ndarray: energy in eV
        dm_model: DarkMatterModel
    Output:
        eta: (N_q, N_E) np.ndarray: 
    """
    vEscape = dm_model.vEscape / c
    vEarth = dm_model.vEarth / c
    v0 = dm_model.v0 / c
    m_X = dm_model.m_X

    vMin = q[:, None] / 2 / m_X + E[None, :] / q[:, None]

    v1 = -4 * vEarth * np.exp(-(vEscape/v0)**2) + \
            np.sqrt(np.pi) * v0 * (erf((vMin + vEarth)/v0) - erf((vMin - vEarth)/v0))

    v2 = -2 * (vEarth + vEscape - vMin) * np.exp(-(vEscape/v0)**2) + \
            np.sqrt(np.pi) * v0 * (erf(vEscape/v0) - erf((vMin - vEarth)/v0))
    
    v = np.zeros_like(vMin)

    cond1 = vMin < vEscape - vEarth
    cond2 = vMin < vEscape + vEarth

    v[cond1] = v1[cond1]
    v[cond2] = v2[cond2]
     
    K = (v0**3) * (-2.0*np.pi*(vEscape/v0)*np.exp(-(vEscape/v0)**2) + \
                                                        (np.pi**1.5)*erf(vEscape/v0))
    eta_MB = (v0**2) * np.pi / (2.0*vEarth*K) * v

    return eta_MB.to('1') #(q,E)


def momentum_integrand(epsilon: DielectricFunction, 
                       dm_model: DarkMatterModel):
    
    q = epsilon.q
    q_eV = epsilon.q_eV 
    E = epsilon.E
    mediator = dm_model.mediator

    if mediator == 'light':
        F_DM = 1 / q**2
    elif mediator == 'heavy':
        F_DM = np.ones(shape=q.shape)
    else:
        raise(ValueError('mediator must be set to "light" or "heavy" to determine form of F_DM'))
     
    integrand = q[:,None] * F_DM[:,None]**2 * epsilon.S() * dm_model.get_eta(q_eV, E)
    
    return integrand


def get_dR_dE(epsilon: DielectricFunction,
              dm_model: DarkMatterModel, 
              screening='RPA'):
    """
    Returns differential rate with respect to energy for non-rel. DM. This can be used to calculate the total rate or the rate per ionization.
    Inputs:
        epsilon: df: dielectric function object
        m_X: float: DM mass in eV
        mediator: str: 'light' or 'heavy'
        astro_model: dict: astrophysical DM parameters
        screening: str: screening model to use. See choose_screening function for options
        velocity_dist: str: Non-rel. velocity distribution (e.g. halo DM = 'MB)
    Output:
        dR_dE: (N_E, ) np.ndarray: scattering rate in events/kg/year/eV
        E: (N_E, ) np.ndarray: energies (in eV) corresponding to dR_dE
    Notes:
        Compute eq. (2.11) of arXiv:2603.12326
    """
    rho_X = dm_model.rhoX.to('eV/cm^3')
    cross_section = dm_model.sigma_e
    m_X = dm_model.m_X

    rho_T = (epsilon.M_cell/c**2).to('kg') / epsilon.V_cell # density of target in units of kg/bohr^3
    reduced_mass = m_X * m_e /(m_X + m_e)

    prefactor = (1/rho_T) * (rho_X/m_X)  * (cross_section/reduced_mass**2) / (4*np.pi)

    integrand = momentum_integrand(epsilon, dm_model)

    if screening in [None, 'None', 'No']:
        sc_factor = np.ones((epsilon.q.shape[0], epsilon.E.shape[0]), dtype='complex')
    elif screening == 'RPA':
        sc_factor = epsilon.eps
    else:
        screening_function = choose_screening(screening)
        sc_factor = screening_function(epsilon.E, epsilon.q_eV)

    integrand = integrand * np.abs(epsilon.eps)**2 / np.abs(sc_factor)**2 # Replacing RPA screening

    q = epsilon.q_eV    # momentum in eV
    E = epsilon.E       # energy in eV

    dR_dE = np.empty(E.shape[0], dtype='float')
    for i_E in range(E.shape[0]):
        dR_dE[i_E] = simpson(integrand[:,i_E], q) 
    dR_dE = (prefactor * dR_dE * u.eV * c).to('1/ (kg yr eV)')

    return dR_dE, E 


def recoil_spectrum(dR, ionization_file='../external_files/p100K.dat', E_max=50, dE=0.1):
    r"""
    Calculates the electron recoil spectrum
    Inputs:
        dR: (N_E, ) np.ndarray: differential rate (dR_dE) in events/kg/year/eV
        ionization_file: str: location of ionization yield model
        E_max: float
        dE: float
    Output:
        R_Q: (N_Q, ) np.ndarray: \Delta R_Q - events for a given ionization yield Q in events/kg/year
    """
    dR = dR.value
    E = np.arange(0, E_max + dE, dE)

    ionization_inp = np.genfromtxt(ionization_file).transpose()
    E_ionization = ionization_inp[0]
    pair_creation_prob = ionization_inp[1:]
    E_min, E_max = E_ionization.min(), E_ionization.max()
    #print('Input file has probabilities listed for {:.2f} eV <= E <= {:.2f} eV.\nAll rates outside this range will be ignored.'.format(E_min, E_max))

    E = np.round(E, 5)
    E, dR = E[(E >= E_min) & (E <= E_max)], dR[(E >= E_min) & (E <= E_max)]
  
    N_max_pairs = pair_creation_prob.shape[0]
    R_Q = np.zeros(N_max_pairs, dtype='float')
    for n in range(N_max_pairs):
        R_Q[n] = np.sum(dR*dE*np.interp(E, E_ionization, pair_creation_prob[n]))

    return R_Q