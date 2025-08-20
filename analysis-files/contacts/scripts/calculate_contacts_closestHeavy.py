import numpy as np
import mdtraj as md
import matplotlib.pyplot as plt
from scipy.special import kl_div

base_dir ='/export/home/WG-shahlo/projects/KPC/simulations_noTag/'
base_dirs = [f'{base_dir}', f'{base_dir}', 
             f'{base_dir}', f'{base_dir}', 
             f'{base_dir}'] 

system_names = ['KPC2_WT','KPC2_T243M',
                'KPC3_WT','KPC3_T243M',
                'KPC14_WT']
eq_probs = []
contacts = []

for i in range(len(system_names)):
    print(system_names[i])
    pdb_path = f'{base_dirs[i]}{system_names[i]}/FAST_RMSD/msm/prot_masses.pdb'
    # Load in the eq probs
    eqs = np.load(f'{base_dirs[i]}{system_names[i]}/eq_probs_msm_100.npy')
    # save the eq probs
    eq_probs.append(eqs)
    # Load in centers
    centers = md.load(f'{base_dirs[i]}{system_names[i]}/FAST_RMSD/msm/data/full_centers.xtc',top=pdb_path)
    # Calculate contacts
    contacts.append(md.compute_contacts(centers,contacts='all', scheme='ca'))

contacts_to_save = np.asarray(contacts, dtype="object")
np.save('../data/all_systems_contacts_computed_values_raw_CA_CA.npy', contacts_to_save)
