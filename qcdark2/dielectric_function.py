import h5py
import numpy as np
from physics_constants import alpha, m_e
import astropy.units as u

class DielectricFunction: # Dielectric function class
    
    def __init__(self, filename=None, eps=None, q=None, E=None, M_cell=None, V_cell=None, 
                 dE=None, binned_eps=None, bin_centers=None):

        if filename is None:
            # If filename is not specified, the user can build a df instance without an 
            # hdf5 file
            self.eps = eps
            self.q = q
            self.E = E 
            self.M_cell = M_cell
            self.V_cell = V_cell 
            if dE is None:
                self.dE = E[1] - E[0]
            else:
                self.dE = dE
            self.binned_eps = binned_eps
            self.bin_centers = bin_centers

        elif filename is not None:
            # If filename is specified, the object is built from the hdf5 file and no 
            # parameters besides filename need to be specified
            h5 = h5py.File(filename, 'r')
            self.h5 = h5
            self.eps = h5['epsilon'][:]
            self.q = h5['q'][:]                 # Momentum in alpha*m_e units
            self.q_eV = self.q * alpha * m_e    # Momentum in eV
            self.E = h5['E'][:] * u.eV          # Energy

            # Parameters required for DM rates calculations
            self.M_cell = h5.attrs['M_cell'] * u.eV     # Unit cell mass
            self.V_cell = h5.attrs['V_cell']       # Unit cell volume (in (alpha*m_e)^-3)
            self.dE = float(h5.attrs['dE']) * u.eV      # Size of energy bins

            # Other parameters can be accessed through self.h5.attrs.items()

            #if 'binned_eps' in h5.keys(): # for anisotropic crystal - still in development
            #    self.binned_eps = h5['binned_eps'][:]
            #    self.bin_centers = h5['bin_centers'][:]
            # h5.close() 

    def save_as_hdf5(self, savename):
        # If object was built from existing data, it can be saved as an hdf5 file for 
        # later use
        h5 = h5py.File(savename, 'w')
        h5.create_dataset('epsilon', data=self.eps)
        h5.create_dataset('q', data=self.q)
        h5.create_dataset('E', data=self.E)
        h5.attrs['M_cell'] = self.M_cell
        h5.attrs['V_cell'] = self.V_cell
        h5.attrs['dE'] = self.dE
        h5.close()

    def elf(self):
        '''Energy loss function'''
        elf = np.imag(self.eps) / ((np.imag(self.eps))**2 + np.real(self.eps)**2)
        return elf
    
    def S(self):
        '''Dynamic structure factor'''
        S = self.elf() * self.q[:,None]**2 / (2*np.pi*alpha)
        return S
    
    def elf_anisotropic(self):
        '''Energy loss function'''
        elf = np.imag(self.binned_eps) /                                \
            ((np.imag(self.binned_eps))**2 + np.real(self.binned_eps)**2)
        return elf
    
    def S_anisotropic(self):
        '''Dynamic structure factor'''
        q = self.bin_centers[:,0]
        S = self.elf_anisotropic() * q[:,None]**2 / (2*np.pi*alpha)
        return S