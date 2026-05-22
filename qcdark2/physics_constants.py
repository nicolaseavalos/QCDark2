from astropy.constants import c, m_e, alpha

__all__ = ['c', 'm_e', 'alpha']

# redefine the mass of the electron to eV
m_e = (m_e * c**2).to('eV')